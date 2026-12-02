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
from ..network.encoder import MultiViewEncoder, autocast_for

LOGGER = logging.getLogger(__name__)

InitMode = Literal["apple", "dinov3", "apple_decoder_dinov3", "random"]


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
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), False)

    # ----------------------------------------------------------------------------------------
    # Initialization.

    def load_init(self, mode: InitMode, apple_checkpoint: str | None = None) -> None:
        """Initialize the encoder (and for ``apple`` the decoder) from pretrained weights.

        ``apple``: encoder + decoder from the Depth Pro 2 checkpoint (non-commercial license).
        ``dinov3``: encoder ViT blocks from timm's DINOv3 weights; reassemble/decoder random.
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

    def _encode(self, x: torch.Tensor) -> tuple[list[torch.Tensor], tuple[int, int]]:
        """``MultiViewEncoder.encode`` without a cache, with optional gradient checkpointing."""
        enc = self.encoder
        grid_size = (x.shape[-2] // enc.patch_size, x.shape[-1] // enc.patch_size)
        rope = enc.rope.get_embed(shape=grid_size)
        tokens = enc.embed(x)
        features = []
        for idx, block in enumerate(enc.blocks):
            if idx in enc.cross_frame_blocks:
                fn = lambda t, b=block: enc.cross_frame_attention(b, t, rope)  # noqa: E731
            else:
                fn = lambda t, b=block: b(t, rope=rope)  # noqa: E731
            use_ckpt = self.grad_checkpointing and self.training and tokens.requires_grad
            tokens = checkpoint(fn, tokens, use_reentrant=False) if use_ckpt else fn(tokens)
            if idx in enc.reassembled_blocks:
                features.append(tokens[:, enc.num_prefix_tokens :])
        return features, grid_size

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Key one clip.

        Args:
            rgb: Frames ``(T, 3, H, W)`` in [0, 1] (not normalized), H and W multiples of 32.
                All T frames attend to each other in the cross-frame blocks.

        Returns:
            alpha ``(T, 1, H, W)`` and straight (un-premultiplied) foreground ``(T, 3, H, W)``.
        """
        height, width = rgb.shape[-2:]
        if height % INPUT_MULTIPLE or width % INPUT_MULTIPLE:
            raise ValueError(f"H and W must be multiples of {INPUT_MULTIPLE}, got {height}x{width}")
        x = (rgb - self.mean) / self.std
        autocast = autocast_for(rgb.device, self.precision)
        with autocast():
            features, grid_size = self._encode(x)
            pyramid = self.encoder.reassemble_tokens(features, grid_size)
            decoded = self.decoder(pyramid)
            detail_full, detail_half = self.detail(x)
        # The head runs in float32: alpha edges are where low precision shows first.
        return self.head(decoded.float(), detail_full.float(), detail_half.float(), rgb.float())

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
