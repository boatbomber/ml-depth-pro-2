"""Depth Pro 2 adapted to greenscreen keying: frames in, RGBA (alpha + unmixed foreground) out.

The encoder (DINOv3 ViT with cross-frame attention) and the DPT decoder are reused unchanged from
``depth_pro_2``. Two things are new:

* ``DetailBranch``: a few cheap convolutions on the raw RGB at full and 1/2 resolution. The ViT's
  finest learned features are 1/16 tokens, so without a pixel-level path hair and motion-blur
  edges have nothing sharp to come from (ViTMatte uses the same trick).
* ``RGBAHead``: replaces the 1-channel ReLU inverse-depth head. Alpha is a sigmoid; the
  foreground colour is predicted as a residual on the input frame, so "no change" (the right
  answer for fully opaque pixels away from spill) is the easy default and the network only has to
  learn the unmixing and the despill.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..model import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_MULTIPLE,
    PRESETS,
    DepthPro2Config,
    load_checkpoint,
)
from ..network.decoder import DPTDecoder
from ..network.encoder import KVCache, MultiViewEncoder, autocast_for, eva_finish, eva_qkv_rope

LOGGER = logging.getLogger(__name__)

InitMode = Literal["apple", "apple_encoder", "dinov3", "apple_decoder_dinov3", "random"]


def _conv_block(dim_in: int, dim_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(dim_in, dim_out, kernel_size=3, stride=stride, padding=1),
        nn.GroupNorm(min(8, dim_out // 4), dim_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(dim_out, dim_out, kernel_size=3, padding=1),
        nn.GroupNorm(min(8, dim_out // 4), dim_out),
        nn.ReLU(inplace=True),
    )


class DetailBranch(nn.Module):
    """Full- and half-resolution features straight from the input pixels."""

    def __init__(self, dim_full: int = 32, dim_half: int = 64):
        super().__init__()
        self.full = _conv_block(3, dim_full)
        self.half_res = _conv_block(dim_full, dim_half, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        full = self.full(x)
        return full, self.half_res(full)


class RGBAHead(nn.Module):
    """Fuse 1/2-res decoder features with the detail branch and predict 4 channels at full res."""

    def __init__(self, dim_decoder: int, dim_full: int = 32, dim_half: int = 64, dim: int = 128):
        super().__init__()
        self.proj = nn.Conv2d(dim_decoder, dim, kernel_size=1)
        self.fuse_half = _conv_block(dim + dim_half, dim)
        self.reduce = nn.Conv2d(dim, 64, kernel_size=1)
        self.fuse_full = _conv_block(64 + dim_full + 3, 32)
        self.out = nn.Conv2d(32, 4, kernel_size=3, padding=1)
        # Start near "copy the input, alpha 0.5": a small residual and an unbiased alpha.
        nn.init.normal_(self.out.weight, std=1e-3)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        decoded: torch.Tensor,
        detail_full: torch.Tensor,
        detail_half: torch.Tensor,
        rgb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.fuse_half(torch.cat([self.proj(decoded), detail_half], dim=1))
        x = F.interpolate(self.reduce(x), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        x = self.out(self.fuse_full(torch.cat([x, detail_full, rgb], dim=1)))
        alpha = torch.sigmoid(x[:, :1])
        foreground = (rgb + x[:, 1:]).clamp(0.0, 1.0)
        return alpha, foreground


def _load_apple_state(uri: str | Path) -> dict[str, torch.Tensor]:
    """Load Depth Pro 2 weights from any of the places they are published.

    Accepts a ``.pt`` path or URL, a ``.safetensors`` file, a folder holding
    ``model.safetensors``, or a Hugging Face repo id such as ``apple/DepthPro2-L``.
    """
    text = str(uri)
    path = Path(text).expanduser()
    if not path.exists() and "/" in text and not text.startswith(("http://", "https://")):
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(text, allow_patterns=["*.safetensors", "*.json"]))
    if path.is_dir():
        path = path / "model.safetensors"
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    return dict(load_checkpoint(uri))


class DepthPro2Keyer(nn.Module):
    """Video keyer: normalized frames ``(T, 3, H, W)`` to alpha ``(T, 1, H, W)`` and FG RGB."""

    def __init__(self, config: DepthPro2Config, precision: torch.dtype = torch.float32):
        super().__init__()
        self.config = config
        self.encoder = MultiViewEncoder(
            backbone_preset=config.backbone_preset,
            reassembled_blocks=config.reassembled_blocks,
            cross_frame_blocks=config.cross_frame_blocks,
            dims_reassemble=config.dims_reassemble,
        )
        self.decoder = DPTDecoder(config.dims_reassemble, config.dim_decoder)
        self.detail = DetailBranch()
        self.head = RGBAHead(self.decoder.dim_out)
        self.precision = precision
        self.grad_checkpointing = False
        # None: frames in a clip all attend to each other (buffered). An int N: frame t attends
        # only to frames t-N+1..t, exactly what the live KV-cache stream computes.
        self.causal_window: int | None = None
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), False)

    # ----------------------------------------------------------------------------------------
    # Initialization.

    def load_init(self, mode: InitMode, apple_checkpoint: str | None = None) -> None:
        """Initialize the encoder (and for ``apple`` the decoder) from pretrained weights.

        ``apple``: encoder + decoder from the Depth Pro 2 checkpoint (non-commercial license).
        ``dinov3``: encoder ViT blocks from timm's DINOv3 weights; reassemble/decoder random.
        ``apple_encoder``: ViT from Apple's checkpoint; reassemble and decoder random.
        ``apple_decoder_dinov3``: ViT blocks from DINOv3, reassemble + decoder from Apple. The
        decoder starts out expecting Apple's fine-tuned features, not the original DINOv3 ones.
        ``random``: nothing loaded.
        """
        if mode == "random":
            return
        if mode == "apple":
            # Default: the preset's Hugging Face repo, e.g. apple/DepthPro2-L.
            size = self.config.subfolder.split("-")[-1].upper()
            uri = apple_checkpoint or f"apple/DepthPro2-{size}"
            state = _load_apple_state(uri)
            keep = {
                k: v for k, v in state.items() if k.startswith(("encoder.", "decoder."))
            }
            missing, unexpected = self.load_state_dict(keep, strict=False)
            missing = [k for k in missing if k.startswith(("encoder.", "decoder."))]
            if missing or unexpected:
                raise RuntimeError(f"Apple init mismatch: {missing=} {unexpected=}")
            LOGGER.info("Loaded %d encoder/decoder tensors from %s", len(keep), uri)
            return
        if mode == "apple_encoder":
            # Apple's ViT (patch embedding, tokens, blocks); reassemble and decoder stay random.
            fresh = {k: v.clone() for k, v in self.state_dict().items()
                     if k.startswith(("encoder.reassemble.", "decoder."))}
            self.load_init("apple", apple_checkpoint)
            self.load_state_dict(fresh, strict=False)
            return
        if mode == "apple_decoder_dinov3":
            self.load_init("apple", apple_checkpoint)
            self.load_init("dinov3")
            return
        if mode == "dinov3":
            import timm

            vit = timm.create_model(self.config.backbone_preset, pretrained=True, num_classes=0)
            vit_state = vit.state_dict()
            mine = self.encoder.state_dict()
            keep = {k: v for k, v in vit_state.items() if k in mine and mine[k].shape == v.shape}
            self.encoder.load_state_dict(keep, strict=False)
            LOGGER.info("Loaded %d/%d DINOv3 tensors into the encoder", len(keep), len(vit_state))
            return
        raise ValueError(f"Unknown init mode {mode!r}")

    def freeze_encoder_blocks(self, num_blocks: int) -> None:
        """Freeze the patch embedding and the first ``num_blocks`` ViT blocks."""
        if num_blocks <= 0:
            return
        for p in self.encoder.patch_embed.parameters():
            p.requires_grad_(False)
        self.encoder.cls_token.requires_grad_(False)
        self.encoder.reg_token.requires_grad_(False)
        for block in self.encoder.blocks[:num_blocks]:
            for p in block.parameters():
                p.requires_grad_(False)

    # ----------------------------------------------------------------------------------------
    # Forward.

    def _causal_cross_frame(
        self, block: nn.Module, tokens: torch.Tensor, rope: torch.Tensor, window: int
    ) -> torch.Tensor:
        """One cross-frame block where frame t attends only to frames t-window+1..t.

        Mirrors ``MultiViewEncoder.cached_cross_frame_attention`` for every frame at once: each
        frame's patches attend to the mean class/register tokens of its visible frames, then to
        those frames' patches. Earlier frames never depend on later ones, so a frame's result is
        what the live stream (``KVCache(window)``) computes when that frame arrives.
        """
        enc = self.encoder
        npt = enc.num_prefix_tokens
        num_frames = tokens.shape[0]
        prefix, patches = tokens[:, :npt], tokens[:, npt:]
        q, k, v = eva_qkv_rope(block, patches, rope, 0)  # (T, h, N, d)

        frame = torch.arange(num_frames, device=tokens.device)
        # visible[t, s]: frame t sees frame s.
        visible = (frame[None, :] <= frame[:, None]) & (frame[None, :] > frame[:, None] - window)
        weights = visible.to(prefix.dtype) / visible.sum(1, keepdim=True).to(prefix.dtype)
        pooled = torch.einsum("ts,spc->tpc", weights, prefix)  # (T, P, C)
        _, pk, pv = eva_qkv_rope(block, pooled, None, npt)  # (T, h, P, d)

        # One attention call per query frame over the contiguous run of frames it sees: no mask,
        # so fused (flash / memory-efficient) kernels apply and memory stays linear in tokens.
        attended = []
        for t in range(num_frames):
            first = max(0, t - window + 1)
            heads, dim = k.shape[1], k.shape[3]
            seen_k = k[first : t + 1].transpose(0, 1).reshape(1, heads, -1, dim)
            seen_v = v[first : t + 1].transpose(0, 1).reshape(1, heads, -1, dim)
            keys = torch.cat([pk[t : t + 1], seen_k], dim=2)
            values = torch.cat([pv[t : t + 1], seen_v], dim=2)
            attended.append(F.scaled_dot_product_attention(q[t : t + 1], keys, values))
        attended = torch.cat(attended)
        return torch.cat([prefix, eva_finish(block, patches, attended)], dim=1)

    def _encode(self, x: torch.Tensor) -> tuple[list[torch.Tensor], tuple[int, int]]:
        """``MultiViewEncoder.encode`` without a cache, optionally causal and checkpointed."""
        enc = self.encoder
        grid_size = (x.shape[-2] // enc.patch_size, x.shape[-1] // enc.patch_size)
        rope = enc.rope.get_embed(shape=grid_size)
        tokens = enc.embed(x)
        features = []
        window = self.causal_window
        for idx, block in enumerate(enc.blocks):
            if idx not in enc.cross_frame_blocks:
                fn = lambda t, b=block: b(t, rope=rope)  # noqa: E731
            elif window is None:
                fn = lambda t, b=block: enc.cross_frame_attention(b, t, rope)  # noqa: E731
            else:
                fn = lambda t, b=block: self._causal_cross_frame(b, t, rope, window)  # noqa: E731
            use_ckpt = self.grad_checkpointing and self.training and tokens.requires_grad
            tokens = checkpoint(fn, tokens, use_reentrant=False) if use_ckpt else fn(tokens)
            if idx in enc.reassembled_blocks:
                features.append(tokens[:, enc.num_prefix_tokens :])
        return features, grid_size

    def _decode(
        self, features: list[torch.Tensor], grid_size: tuple[int, int], x: torch.Tensor,
        rgb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-frame part: reassemble, DPT decoder, detail branch and RGBA head."""
        with autocast_for(rgb.device, self.precision)():
            pyramid = self.encoder.reassemble_tokens(features, grid_size)
            decoded = self.decoder(pyramid)
            detail_full, detail_half = self.detail(x)
        # The head runs in float32: alpha edges are where low precision shows first.
        return self.head(decoded.float(), detail_full.float(), detail_half.float(), rgb.float())

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Key one clip.

        Args:
            rgb: Frames ``(T, 3, H, W)`` in [0, 1] (not normalized), H and W multiples of 32.
                Frames attend to each other in the cross-frame blocks: all of them, or with
                ``causal_window`` set, each only to itself and the frames just before it.

        Returns:
            alpha ``(T, 1, H, W)`` and straight (un-premultiplied) foreground ``(T, 3, H, W)``.
        """
        height, width = rgb.shape[-2:]
        if height % INPUT_MULTIPLE or width % INPUT_MULTIPLE:
            raise ValueError(f"H and W must be multiples of {INPUT_MULTIPLE}, got {height}x{width}")
        x = (rgb - self.mean) / self.std
        with autocast_for(rgb.device, self.precision)():
            features, grid_size = self._encode(x)
        if not (self.grad_checkpointing and self.training):
            return self._decode(features, grid_size, x, rgb)
        # Decode frame by frame under checkpointing: the decoder and full-res head would
        # otherwise keep activations for every frame of a long clip at once.
        outputs = [
            checkpoint(
                self._decode, [f[t : t + 1] for f in features], grid_size, x[t : t + 1],
                rgb[t : t + 1], use_reentrant=False,
            )
            for t in range(rgb.shape[0])
        ]
        return torch.cat([o[0] for o in outputs]), torch.cat([o[1] for o in outputs])

    @torch.no_grad()
    def step(self, rgb: torch.Tensor, cache: KVCache) -> tuple[torch.Tensor, torch.Tensor]:
        """Live keying: one frame ``(1, 3, H, W)`` in, attending the frames ``cache`` holds.

        Open ``KVCache(window)`` per video; each call adds the frame to it. Matches ``forward``
        with ``causal_window = window`` on the whole sequence, frame for frame.
        """
        x = (rgb - self.mean) / self.std
        with autocast_for(rgb.device, self.precision)():
            features, grid_size = self.encoder.encode(x, cache)
        return self._decode(features, grid_size, x, rgb)

    @torch.no_grad()
    def key(self, rgb: torch.Tensor) -> torch.Tensor:
        """RGBA ``(T, 4, H, W)`` for frames ``(T, 3, H, W)`` of any size (padded internally)."""
        height, width = rgb.shape[-2:]
        pad_h, pad_w = -height % INPUT_MULTIPLE, -width % INPUT_MULTIPLE
        if pad_h or pad_w:
            rgb = F.pad(rgb, (0, pad_w, 0, pad_h), mode="replicate")
        alpha, fg = self.forward(rgb)
        return torch.cat([fg, alpha], dim=1)[..., :height, :width]


def create_keyer(
    preset: str = "depthpro2-l",
    init: InitMode = "apple",
    apple_checkpoint: str | None = None,
    precision: torch.dtype = torch.float32,
    config_overrides: dict | None = None,
) -> DepthPro2Keyer:
    """Build a keyer from a Depth Pro 2 preset and initialize it."""
    config = PRESETS[preset]
    if config_overrides:
        from dataclasses import replace

        config = replace(config, **config_overrides)
    model = DepthPro2Keyer(config, precision=precision)
    model.load_init(init, apple_checkpoint)
    return model


__all__: Sequence[str] = ["DepthPro2Keyer", "DetailBranch", "RGBAHead", "create_keyer"]
