"""Check the CorridorKey EXRs before training, and print which flags train_keyer.py needs.

Answers the open questions in ``depth_pro_2/keying/data.py``: channel layout, value range
(linear HDR vs. sRGB), whether FG is premultiplied, and whether Input = FG*A + BG*(1-A).

    python scripts/inspect_corridorkey.py /data/CorridorKeyDataset --clips 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from depth_pro_2.keying.data import FOLDERS, read_exr


def describe(name: str, x: np.ndarray) -> None:
    q = np.quantile(x, [0.0, 0.01, 0.5, 0.99, 1.0])
    print(f"  {name:6s} shape={x.shape} dtype={x.dtype} quantiles(0,1,50,99,100%)="
          + ", ".join(f"{v:.4f}" for v in q))


def composite_error(inp, fg, a, bg) -> float:
    return float(np.abs(fg * a + bg * (1 - a) - inp).mean())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--clips", type=int, default=3)
    args = p.parse_args()

    clips = sorted(c for c in args.root.iterdir() if (c / "Input").is_dir())
    lengths = [len(list((c / "Input").glob("*.exr"))) for c in clips]
    print(f"{len(clips)} clips, {sum(lengths)} frames, length min/median/max = "
          f"{min(lengths)}/{int(np.median(lengths))}/{max(lengths)}")

    votes = {"straight": 0, "premultiplied": 0, "linear": 0, "srgb": 0}
    for clip in clips[: args.clips]:
        name = sorted((clip / "Input").glob("*.exr"))[0].name
        print(f"{clip.name}/{name}")
        data = {f: read_exr(clip / f / name) for f in FOLDERS}
        for f, x in data.items():
            describe(f, x)
        a = data["Alpha"][..., 3:4] if data["Alpha"].shape[-1] == 4 else data["Alpha"][..., :1]
        inp, fg, bg = (data[k][..., :3] for k in ("Input", "FG", "BG"))
        if data["FG"].shape[-1] == 4:
            diff = np.abs(data["FG"][..., 3:4] - a).mean()
            print(f"  FG has an alpha channel; mean |FG.A - Alpha| = {diff:.5f}")

        # Compositing is exact only in the renderer's space, assumed linear.
        e_straight = composite_error(inp, fg, a, bg)
        e_premult = float(np.abs(fg + bg * (1 - a) - inp).mean())
        print(f"  composite error, FG straight: {e_straight:.5f}  premultiplied: {e_premult:.5f}")
        if min(e_straight, e_premult) > 0.01:
            print("  WARNING: neither matches; BG may not be the plate behind Input. "
                  "The composite loss would then be wrong: pass --loss-weight composite=0.")
        votes["straight" if e_straight < e_premult else "premultiplied"] += 1
        # Values well above 1 suggest scene-linear HDR.
        votes["linear" if inp.max() > 1.05 or np.median(inp) < 0.25 else "srgb"] += 1

    print("\nRecommendation (heuristic, check the numbers above):")
    flags = []
    if votes["premultiplied"] > votes["straight"]:
        flags.append("--fg-premultiplied")
    if votes["srgb"] > votes["linear"]:
        flags.append("--srgb-exr")
    print("  train_keyer.py flags:", " ".join(flags) or "(defaults: straight FG, linear EXR)")
    best = min(votes["straight"], votes["premultiplied"])
    if best:
        print("  Mixed composite votes across clips; inspect more clips.")


if __name__ == "__main__":
    main()
