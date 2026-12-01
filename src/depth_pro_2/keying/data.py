"""Clip datasets for keying: CorridorKey EXR sequences, and a synthetic set for smoke tests.

CorridorKey, per its README (1,079 clips, 52,480 frames)::

    <root>/manifest.json            one entry per clip: name, frames, md5, description, ...
    <root>/Clip_0000/{Alpha,BG,FG,Input}/Frame_0000.exr ...

Every EXR is 2048x2048 float32 scene-linear RGBA with A always 1. ``Alpha`` is the matte in R=G=B
(small overshoot outside [0, 1]); ``BG`` is the greenscreen plate without the subject; ``FG`` is
the subject premultiplied by alpha; ``Input`` is FG composited over BG. So in linear light
``Input = FG_premult + BG * (1 - Alpha)``, which the composite loss relies on.

The network sees sRGB-encoded values in [0, 1]: FG is un-premultiplied in linear light, then
everything is converted to sRGB. HDR values above 1.0 are clipped (GUESS: acceptable for a first
experiment; a log or soft-clip encoding would keep them).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .color import linear_to_srgb

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
LOGGER = logging.getLogger(__name__)

FOLDERS = ("Input", "Alpha", "FG", "BG")
MD5_ORDER = ("Alpha", "BG", "FG", "Input")


def clip_md5(clip_dir: str | Path) -> str:
    """The manifest's checksum: every EXR's bytes, folders in Alpha, BG, FG, Input order."""
    h = hashlib.md5()
    for sub in MD5_ORDER:
        for f in sorted(Path(clip_dir, sub).glob("Frame_*.exr")):
            with open(f, "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 24), b""):
                    h.update(chunk)
    return h.hexdigest()


def load_manifest(root: str | Path) -> list[dict] | None:
    path = Path(root) / "manifest.json"
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    return data if isinstance(data, list) else list(data.values())


def read_exr(path: str | Path) -> np.ndarray:
    """Read an EXR as float32 ``(H, W, C)`` with channels in R, G, B, A order where present."""
    try:
        import OpenEXR  # type: ignore

        with OpenEXR.File(str(path)) as f:
            channels = f.channels()
            # OpenEXR >= 3.3 merges R,G,B(,A) into one "RGB"/"RGBA" entry.
            for name in ("RGBA", "RGB"):
                if name in channels:
                    return np.asarray(channels[name].pixels, dtype=np.float32)
            order = [c for c in ("R", "G", "B", "A", "Y") if c in channels] or sorted(channels)
            return np.stack([np.asarray(channels[c].pixels, np.float32) for c in order], axis=-1)
    except ImportError:
        pass
    import cv2  # type: ignore

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
    if image is None:
        raise OSError(f"Could not read {path}")
    image = image.astype(np.float32)
    if image.ndim == 2:
        return image[..., None]
    # OpenCV is BGR(A).
    return image[..., [2, 1, 0, 3]] if image.shape[-1] == 4 else image[..., ::-1].copy()


@dataclass
class ClipAugment:
    crop: tuple[int, int] = (512, 512)  # (H, W), multiples of 32
    scale_range: tuple[float, float] = (0.25, 1.0)  # GUESS; 0.25 of 2048 = 512 = whole frame
    hflip: bool = True
    frame_strides: tuple[int, ...] = (1, 1, 2)


def _resize_and_crop(frames: dict[str, torch.Tensor], aug: ClipAugment) -> dict[str, torch.Tensor]:
    """Same random scale, crop and flip for every frame and every stream of a clip."""
    any_t = next(iter(frames.values()))
    height, width = any_t.shape[-2:]
    crop_h, crop_w = aug.crop
    min_scale = max(crop_h / height, crop_w / width)
    scale = max(min_scale, random.uniform(*aug.scale_range))
    new_h, new_w = max(crop_h, math.ceil(height * scale)), max(crop_w, math.ceil(width * scale))
    top = random.randint(0, new_h - crop_h)
    left = random.randint(0, new_w - crop_w)
    flip = aug.hflip and random.random() < 0.5
    out = {}
    for key, value in frames.items():
        if (new_h, new_w) != (height, width):
            value = F.interpolate(value, size=(new_h, new_w), mode="bilinear", antialias=True)
        value = value[..., top : top + crop_h, left : left + crop_w]
        out[key] = value.flip(-1) if flip else value
    return out


class CorridorKeyClips(Dataset):
    """Random clips of ``num_frames`` consecutive frames from CorridorKey."""

    def __init__(
        self,
        root: str | Path,
        num_frames: int = 4,
        augment: ClipAugment | None = None,
        split: str = "train",
        val_every: int = 25,
        samples_per_epoch: int = 10_000,
        linear_exr: bool = True,
        fg_premultiplied: bool = True,
    ):
        self.root = Path(root)
        present = {p.name: p for p in self.root.iterdir() if (p / "Input").is_dir()}
        if not present:
            raise FileNotFoundError(f"No clips with an Input/ folder under {self.root}")
        manifest = load_manifest(self.root)
        if manifest:
            # Skip clips not (fully) downloaded yet and duplicates (same md5), keeping the first.
            seen, clips = set(), []
            for entry in sorted(manifest, key=lambda e: e["name"]):
                if entry["name"] in present and entry.get("md5") not in seen:
                    seen.add(entry.get("md5"))
                    clips.append(present[entry["name"]])
            LOGGER.info("Manifest: %d entries, %d present, %d after dedup",
                        len(manifest), len(present), len(clips))
        else:
            clips = sorted(present.values())
        # Split by position in the sorted clip list, so it is stable as more clips download.
        is_val = [int(c.name.rsplit("_", 1)[-1]) % val_every == 0 if c.name[-1].isdigit()
                  else i % val_every == 0 for i, c in enumerate(clips)]
        self.clips = [c for c, v in zip(clips, is_val) if v == (split == "val")]
        self.frames = {c: sorted(p.name for p in (c / "Input").glob("Frame_*.exr"))
                       for c in self.clips}
        self.clips = [
            c for c in self.clips
            if len(self.frames[c]) >= num_frames
            and all(len(list((c / f).glob("Frame_*.exr"))) == len(self.frames[c])
                    for f in FOLDERS)
        ]
        if not self.clips:
            raise ValueError(f"No complete {split} clips of >= {num_frames} frames under {root} "
                             f"(val is every {val_every}th clip number).")
        self.num_frames = num_frames
        self.augment = augment or ClipAugment()
        self.samples_per_epoch = samples_per_epoch
        self.linear_exr = linear_exr
        self.fg_premultiplied = fg_premultiplied
        self.split = split

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _load(self, clip: Path, folder: str, name: str) -> torch.Tensor:
        return torch.from_numpy(read_exr(clip / folder / name)).permute(2, 0, 1)

    def load_frames(self, clip: Path, names: list[str]) -> dict[str, torch.Tensor]:
        """Full-resolution ``input``, ``fg`` (straight, sRGB), ``bg`` and ``alpha`` for frames."""
        stacks: dict[str, list[torch.Tensor]] = {k: [] for k in FOLDERS}
        for name in names:
            for folder in FOLDERS:
                stacks[folder].append(self._load(clip, folder, name))
        rgb = {k: torch.stack(v) for k, v in stacks.items()}

        # Matte is in R (=G=B); A is always 1. Clamp the filtering overshoot.
        alpha = rgb["Alpha"][:, :1].clamp(0.0, 1.0)
        fg = rgb["FG"][:, :3]
        if self.fg_premultiplied:
            # Un-premultiply in linear light. Where alpha ~ 0 the colour is undefined; the FG loss
            # is alpha-weighted, so whatever lands there barely matters.
            fg = torch.where(alpha > 1e-3, fg / alpha.clamp(min=1e-3), torch.zeros_like(fg))
        streams = {"input": rgb["Input"][:, :3], "fg": fg, "bg": rgb["BG"][:, :3]}
        if self.linear_exr:
            streams = {k: linear_to_srgb(v) for k, v in streams.items()}
        streams = {k: v.clamp(0.0, 1.0) for k, v in streams.items()}
        streams["alpha"] = alpha
        return streams

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = random.Random(index) if self.split == "val" else random
        clip = self.clips[rng.randrange(len(self.clips))]
        names = self.frames[clip]
        stride = rng.choice(self.augment.frame_strides)
        span = (self.num_frames - 1) * stride + 1
        if span > len(names):
            stride, span = 1, self.num_frames
        start = rng.randint(0, len(names) - span)
        picked = names[start : start + span : stride]

        streams = self.load_frames(clip, picked)

        if self.split == "train":
            streams = _resize_and_crop(streams, self.augment)
        else:
            state = random.getstate()
            random.seed(index)
            streams = _resize_and_crop(
                # Scale 0 means "smallest that covers the crop": the whole (square) frame.
                streams, ClipAugment(self.augment.crop, (0.0, 0.0), False, (1,))
            )
            random.setstate(state)
        return streams


class SyntheticGreenscreenClips(Dataset):
    """Moving soft blobs with fake green spill over a green plate. For smoke tests only."""

    def __init__(self, num_frames: int = 4, size: tuple[int, int] = (128, 128), length: int = 64):
        self.num_frames, self.size, self.length = num_frames, size, length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(index)
        h, w = self.size
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        center = torch.rand(2, generator=g) - 0.5
        velocity = (torch.rand(2, generator=g) - 0.5) * 0.1
        radius = 0.3 + 0.3 * torch.rand(1, generator=g)
        softness = 0.02 + 0.1 * torch.rand(1, generator=g)
        color = torch.rand(3, 1, 1, generator=g)
        texture = 0.15 * torch.rand(3, h, w, generator=g)
        plate = torch.tensor([0.1, 0.7, 0.15]).view(3, 1, 1) * (0.8 + 0.2 * (yy + 1) / 2)
        out: dict[str, list[torch.Tensor]] = {k: [] for k in ("input", "alpha", "fg", "bg")}
        for t in range(self.num_frames):
            cy, cx = center + t * velocity
            dist = torch.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
            alpha = torch.sigmoid((radius - dist) / softness)[None]
            fg = (color + texture).clamp(0, 1)
            spill = 0.4 * (1 - alpha) * torch.tensor([0.0, 1.0, 0.0]).view(3, 1, 1)
            spilled = (fg + spill).clamp(0, 1)
            out["input"].append(spilled * alpha + plate * (1 - alpha))
            out["alpha"].append(alpha)
            out["fg"].append(fg)
            out["bg"].append(plate.expand(3, h, w))
        return {k: torch.stack(v) for k, v in out.items()}
