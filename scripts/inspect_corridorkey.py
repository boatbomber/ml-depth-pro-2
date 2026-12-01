"""Sanity-check a CorridorKey download before training.

* Lists which manifest clips are present, missing, or incomplete.
* Verifies clips against the manifest's md5 (``--verify N`` clips, ``--verify -1`` for all).
* Prints value ranges for a few frames and checks the README's compositing rule in linear light,
  ``Input = FG_premult + BG * (1 - Alpha)``, which the composite loss depends on.

    python scripts/inspect_corridorkey.py D:/CorridorKey --clips 3 --verify 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from depth_pro_2.keying.data import FOLDERS, clip_md5, load_manifest, read_exr


def describe(name: str, x: np.ndarray) -> None:
    q = np.quantile(x, [0.0, 0.01, 0.5, 0.99, 1.0])
    print(f"  {name:6s} shape={x.shape} quantiles(0,1,50,99,100%)="
          + ", ".join(f"{v:.4f}" for v in q))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--clips", type=int, default=3, help="Clips to print value stats for")
    p.add_argument("--verify", type=int, default=0, help="Clips to md5-check (-1: all present)")
    args = p.parse_args()

    manifest = load_manifest(args.root) or []
    present = sorted(c for c in args.root.iterdir() if (c / "Input").is_dir())
    by_name = {e["name"]: e for e in manifest}
    incomplete = []
    for clip in present:
        expected = by_name.get(clip.name, {}).get("frames")
        counts = {f: len(list((clip / f).glob("Frame_*.exr"))) for f in FOLDERS}
        if len(set(counts.values())) > 1 or (expected and counts["Input"] != expected):
            incomplete.append((clip.name, counts, expected))
    print(f"manifest: {len(manifest)} clips; present: {len(present)}; "
          f"incomplete: {len(incomplete)}")
    for name, counts, expected in incomplete[:10]:
        print(f"  incomplete {name}: {counts}, manifest says {expected}")
    md5s = [e.get("md5") for e in manifest]
    print(f"duplicate md5s in manifest: {len(md5s) - len(set(md5s))}")

    to_verify = present if args.verify < 0 else present[: args.verify]
    bad = checked = 0
    for clip in to_verify:
        expected = by_name.get(clip.name, {}).get("md5")
        if expected is None:
            print(f"  md5 {clip.name}: not in manifest, skipped")
            continue
        checked += 1
        ok = clip_md5(clip) == expected
        bad += not ok
        print(f"  md5 {clip.name}: {'ok' if ok else 'MISMATCH (re-download this clip)'}")
    if to_verify:
        print(f"md5: {checked - bad}/{checked} ok")

    worst = 0.0
    for clip in present[: args.clips]:
        name = sorted((clip / "Input").glob("Frame_*.exr"))[0].name
        print(f"{clip.name}/{name}")
        data = {f: read_exr(clip / f / name) for f in FOLDERS}
        for f, x in data.items():
            describe(f, x)
        a = data["Alpha"][..., :1]
        inp, fg, bg = (data[k][..., :3] for k in ("Input", "FG", "BG"))
        err_premult = float(np.abs(fg + bg * (1 - a) - inp).mean())
        err_straight = float(np.abs(fg * a + bg * (1 - a) - inp).mean())
        print(f"  composite |error| as premultiplied: {err_premult:.5f}  as straight: "
              f"{err_straight:.5f}  (mean |Input| {float(np.abs(inp).mean()):.4f})")
        worst = max(worst, err_premult)

    if present[: args.clips]:
        if worst < 0.01:
            print("\nOK: FG is premultiplied and Input = FG + BG*(1-A). Default flags are right.")
        else:
            print("\nWARNING: the premultiplied composite does not match. If 'as straight' does, "
                  "train with --fg-straight; if neither does, add --loss-weight composite=0.")


if __name__ == "__main__":
    main()
