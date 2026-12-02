"""Accuracy and temporal stability of keyer checkpoints on CorridorKey clips.

For each clip, every frame is resized whole to ``--size`` and keyed two ways:

* ``joint``: all frames in one call, so they attend to each other in the cross-frame blocks;
* ``single``: each frame on its own, as an image model would see it.

Metrics (alpha in [0, 1]; lower is better):

* ``mae``: mean |pred - GT| alpha.
* ``dt_err``: mean |(a_t - a_t-1) - (g_t - g_t-1)|, how far frame-to-frame change departs from
  the GT's change (what the temporal loss trains). Includes real motion errors.
* ``flicker``: the same, but only where the GT does not change (|g_t - g_t-1| < 0.01): pure
  flicker, change in the matte where nothing moved.
* ``dt_rms``: root mean square of the same difference over all pixels, which weights a few large
  jumps more than many small ones.

    python scripts/eval_temporal.py /data/CorridorKey out/run_a/last.pt out/run_b/last.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from depth_pro_2.keying.data import CorridorKeyClips
from depth_pro_2.keying.model import create_keyer


def temporal_metrics(pred: torch.Tensor, gt: torch.Tensor) -> dict[str, float]:
    """Metrics for alpha ``(T, 1, H, W)``."""
    dp, dg = pred[1:] - pred[:-1], gt[1:] - gt[:-1]
    diff = (dp - dg).abs()
    static = dg.abs() < 0.01
    return {
        "mae": float((pred - gt).abs().mean()),
        "dt_err": float(diff.mean()),
        "flicker": float(diff[static].mean()) if static.any() else float("nan"),
        "dt_rms": float(((dp - dg) ** 2).mean().sqrt()),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--size", type=int, default=256, help="Whole frames resized to this (x32)")
    p.add_argument("--frames", type=int, default=0, help="Frames per clip (0: all)")
    p.add_argument("--clips", type=int, default=0, help="Clips to use (0: all)")
    p.add_argument("--split", default="all", choices=["all", "val", "train"])
    p.add_argument("--causal-window", type=int, default=0,
                   help="Key causally with this window (as live keying would); 0: joint clips")
    p.add_argument("--json", type=Path)
    args = p.parse_args()

    # val_every=1 makes every clip a "val" clip, i.e. all of them.
    split = "val" if args.split == "all" else args.split
    ds = CorridorKeyClips(args.data, num_frames=2, split=split,
                          val_every=1 if args.split == "all" else 25)
    clips = ds.clips[: args.clips or None]
    data = []
    for clip in clips:
        names = ds.frames[clip][: args.frames or None]
        s = ds.load_frames(clip, names)
        size = (args.size, args.size)
        s = {k: F.interpolate(v, size=size, mode="area") for k, v in s.items()}
        data.append((clip.name, s))

    results = {}
    for ckpt in args.checkpoints:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model = create_keyer(state.get("preset", "depthpro2-l"), "random")
        model.load_state_dict(state["model"])
        model.eval()
        model.causal_window = args.causal_window or None
        per_mode: dict[str, list[dict]] = {"joint": [], "single": []}
        with torch.no_grad():
            for _, s in data:
                alpha_joint, _ = model(s["input"])
                alpha_single = torch.cat([model(f[None])[0] for f in s["input"]])
                per_mode["joint"].append(temporal_metrics(alpha_joint, s["alpha"]))
                per_mode["single"].append(temporal_metrics(alpha_single, s["alpha"]))
        name = f"{ckpt.parent.name}/{ckpt.stem}"
        results[name] = {
            mode: {k: sum(m[k] for m in ms) / len(ms) for k in ms[0]}
            for mode, ms in per_mode.items()
        }
        print(name, json.dumps(results[name]))

    print(f"\n{len(data)} clips, {data[0][1]['alpha'].shape[0]} frames, {args.size}px")
    print("| checkpoint | mode | alpha MAE | dt error | flicker (static GT) | dt RMS |")
    print("|---|---|---|---|---|---|")
    for name, modes in results.items():
        for mode, m in modes.items():
            print(f"| {name} | {mode} | {m['mae']:.4f} | {m['dt_err']:.4f} | "
                  f"{m['flicker']:.4f} | {m['dt_rms']:.4f} |")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
