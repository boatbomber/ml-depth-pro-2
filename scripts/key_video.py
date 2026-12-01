"""Key a video or a folder of images with a checkpoint from train_keyer.py, writing RGBA PNGs.

    python scripts/key_video.py out/l-corridorkey/last.pt clip.mp4 -o out/keyed --window 8

Frames go through in non-overlapping clips of ``--window`` frames that attend to each other.
(Depth Pro 2's overlapping, blended "buffered" mode would be the next step for smoother joins.)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

from depth_pro_2.keying.model import create_keyer
from depth_pro_2.utils import default_device, upright


def read_frames(path: Path):
    if path.is_dir():
        for p in sorted(path.iterdir()):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                yield np.asarray(Image.open(p).convert("RGB"))
        return
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            yield upright(frame)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--out", type=Path, default=Path("out/keyed"))
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--max-side", type=int, default=0, help="Downscale so the long side fits")
    args = p.parse_args()

    device = default_device()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    precision = torch.float32 if device.type == "cpu" else torch.bfloat16
    model = create_keyer(state.get("preset", "depthpro2-l"), "random", precision=precision)
    model.load_state_dict(state["model"])
    model = model.to(device).eval()
    args.out.mkdir(parents=True, exist_ok=True)

    def flush(buffer, start):
        x = torch.stack(buffer).to(device)
        rgba = model.key(x).cpu()
        for i, frame in enumerate(rgba):
            arr = (frame.permute(1, 2, 0).clamp(0, 1).numpy() * 255 + 0.5).astype(np.uint8)
            Image.fromarray(arr, "RGBA").save(args.out / f"frame_{start + i:06d}.png")

    buffer, start = [], 0
    for index, image in enumerate(read_frames(args.input)):
        t = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        if args.max_side and max(t.shape[-2:]) > args.max_side:
            s = args.max_side / max(t.shape[-2:])
            size = (round(t.shape[1] * s), round(t.shape[2] * s))
            t = torch.nn.functional.interpolate(t[None], size=size, mode="area")[0]
        buffer.append(t)
        if len(buffer) == args.window:
            flush(buffer, start)
            buffer, start = [], index + 1
    if buffer:
        flush(buffer, start)
    print(f"Wrote RGBA frames to {args.out}")


if __name__ == "__main__":
    main()
