"""Fine-tune Depth Pro 2 into a greenscreen keyer (alpha + unmixed, despilled foreground).

Examples::

    # CPU smoke test, no downloads: tiny random model on synthetic clips.
    python scripts/train_keyer.py --synthetic --preset depthpro2-s --init random \
        --crop 128 --frames 3 --steps 20 --out out/smoke

    # Real run on CorridorKey, starting from Apple's L weights.
    python scripts/train_keyer.py --data /data/CorridorKeyDataset --preset depthpro2-l \
        --init apple --frames 4 --crop 512 --grad-checkpointing --out out/l-corridorkey
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from depth_pro_2.keying.data import ClipAugment, CorridorKeyClips, SyntheticGreenscreenClips
from depth_pro_2.keying.losses import LossWeights, keying_losses
from depth_pro_2.keying.model import create_keyer
from depth_pro_2.utils import default_device

LOGGER = logging.getLogger("train_keyer")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", type=Path, help="CorridorKeyDataset root (holds Clip_*/ folders)")
    p.add_argument("--synthetic", action="store_true", help="Use synthetic clips (smoke test)")
    p.add_argument("--preset", default="depthpro2-l")
    p.add_argument(
        "--init", default="apple",
        choices=["apple", "apple_encoder", "dinov3", "apple_decoder_dinov3", "random"],
    )
    p.add_argument("--apple-checkpoint",
                   help="HF repo id (default apple/DepthPro2-<size>), folder, .safetensors or .pt")
    p.add_argument("--out", type=Path, default=Path("out/keyer"))
    p.add_argument("--resume", type=Path, help="Checkpoint written by this script")
    # Data.
    p.add_argument("--frames", type=int, default=4, help="Frames per clip (attend together)")
    p.add_argument("--causal", action="store_true",
                   help="Causal attention for live keying: frame t sees only the last N frames")
    p.add_argument("--window-min", type=int, default=1,
                   help="Causal: smallest context window N sampled per clip (frames, incl. t)")
    p.add_argument("--window-max", type=int, default=0,
                   help="Causal: largest N (default --frames); validation uses this")
    p.add_argument("--crop", type=int, nargs="+", default=[512], help="H [W], multiples of 32")
    p.add_argument("--clips-per-step", type=int, default=2, help="Gradient accumulation")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--srgb-exr", action="store_true", help="EXRs are already sRGB, not linear")
    p.add_argument("--fg-straight", action="store_true",
                   help="FG EXRs are straight colour (CorridorKey's are premultiplied)")
    # Optimisation.
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--lr-new", type=float, default=3e-4, help="Detail branch and RGBA head")
    p.add_argument("--lr-decoder", type=float, default=1e-4, help="Reassemble + DPT decoder")
    p.add_argument("--lr-encoder", type=float, default=1e-5, help="ViT blocks")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--freeze-blocks", type=int, default=0, help="Freeze the first N ViT blocks")
    p.add_argument("--loss-weight", action="append", default=[], metavar="NAME=VALUE",
                   help="Override a LossWeights field, e.g. composite=0 (repeatable)")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default=None)
    p.add_argument("--device", default=None)
    # Bookkeeping.
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--val-clips", type=int, default=16)
    p.add_argument("--snapshot-steps", type=int, nargs="*", default=[],
                   help="Also save model-only weights at these steps (model_<step>.pt)")
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def param_groups(model, args) -> list[dict]:
    groups = {"new": [], "decoder": [], "encoder": []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("detail.", "head.")):
            groups["new"].append(param)
        elif name.startswith(("decoder.", "encoder.reassemble.")):
            groups["decoder"].append(param)
        else:
            groups["encoder"].append(param)
    lrs = {"new": args.lr_new, "decoder": args.lr_decoder, "encoder": args.lr_encoder}
    if args.init in ("dinov3", "apple_encoder"):
        # Reassemble and decoder start random under a DINOv3 init: train them like new layers.
        lrs["decoder"] = args.lr_new
    if args.init == "random":
        lrs = {k: args.lr_new for k in lrs}
    return [
        {"params": v, "lr": lrs[k], "name": k, "base_lr": lrs[k]} for k, v in groups.items() if v
    ]


def lr_scale(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def checker(h: int, w: int, size: int = 16) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return (0.4 + 0.2 * (((yy // size) + (xx // size)) % 2)).float().expand(3, h, w)


def save_preview(path: Path, batch: dict, alpha: torch.Tensor, fg: torch.Tensor) -> None:
    """Rows: frames. Columns: input | GT alpha | pred alpha | pred FG over checker | GT FG."""
    rows = []
    for t in range(batch["input"].shape[0]):
        h, w = alpha.shape[-2:]
        bg = checker(h, w)
        cols = [
            batch["input"][t],
            batch["alpha"][t].expand(3, h, w),
            alpha[t].expand(3, h, w),
            fg[t] * alpha[t] + bg * (1 - alpha[t]),
            batch["fg"][t] * batch["alpha"][t] + bg * (1 - batch["alpha"][t]),
        ]
        rows.append(torch.cat([c.detach().float().cpu() for c in cols], dim=-1))
    grid = torch.cat(rows, dim=-2).clamp(0, 1).permute(1, 2, 0).numpy()
    Image.fromarray((grid * 255 + 0.5).astype(np.uint8)).save(path)


@torch.no_grad()
def validate(model, loader, device, weights, step, out_dir) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    count = 0
    for i, batch in enumerate(loader):
        batch = {k: v[0].to(device) for k, v in batch.items()}
        alpha, fg = model(batch["input"])
        terms = keying_losses(alpha, fg, batch["alpha"], batch["fg"], batch["input"], batch["bg"],
                              weights)
        # Plain metrics that are comparable across loss-weight changes.
        terms["alpha_mae"] = (alpha - batch["alpha"]).abs().mean()
        terms["alpha_mse"] = ((alpha - batch["alpha"]) ** 2).mean()
        for k, v in terms.items():
            sums[k] = sums.get(k, 0.0) + float(v.detach())
        count += 1
        if i < 4:
            save_preview(out_dir / f"val_{step:07d}_{i}.png", batch, alpha, fg)
    model.train()
    return {f"val/{k}": v / max(1, count) for k, v in sums.items()}


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "previews").mkdir(exist_ok=True)

    device = torch.device(args.device) if args.device else default_device()
    precision = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}.get(
        args.precision, torch.float32 if device.type == "cpu" else torch.bfloat16
    )
    args.window_max = args.window_max or args.frames
    if args.causal and not 1 <= args.window_min <= args.window_max:
        raise SystemExit("Need 1 <= --window-min <= --window-max.")
    random.seed(args.seed)
    crop = tuple(args.crop * 2 if len(args.crop) == 1 else args.crop[:2])

    if args.synthetic:
        train_set = SyntheticGreenscreenClips(args.frames, crop, length=10_000)
        val_set = SyntheticGreenscreenClips(args.frames, crop, length=args.val_clips)
    else:
        if args.data is None:
            raise SystemExit("Pass --data <CorridorKeyDataset root> or --synthetic.")
        common = dict(
            num_frames=args.frames,
            augment=ClipAugment(crop=crop),
            linear_exr=not args.srgb_exr,
            fg_premultiplied=not args.fg_straight,
        )
        train_set = CorridorKeyClips(args.data, split="train", **common)
        try:
            val_set = CorridorKeyClips(args.data, split="val", samples_per_epoch=args.val_clips,
                                       **common)
        except ValueError:
            # Tiny subsets (e.g. a few sample clips) may have no clip number divisible by 25.
            LOGGER.warning("No validation clips; validating on training clips instead.")
            val_set = CorridorKeyClips(args.data, split="train", samples_per_epoch=args.val_clips,
                                       **common)
            val_set.split = "val"  # deterministic crops, no augmentation
        LOGGER.info("Clips: %d train, %d val", len(train_set.clips), len(val_set.clips))

    # One clip per item: the model's batch axis is the clip's time axis.
    train_loader = DataLoader(train_set, batch_size=1, shuffle=True, num_workers=args.workers,
                              pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=min(2, args.workers))

    model = create_keyer(args.preset, args.init, args.apple_checkpoint, precision).to(device)
    model.grad_checkpointing = args.grad_checkpointing
    model.freeze_encoder_blocks(args.freeze_blocks)
    model.train()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    LOGGER.info("Params: %.1fM trainable / %.1fM total, precision %s on %s",
                n_train / 1e6, n_all / 1e6, precision, device)

    optimizer = torch.optim.AdamW(param_groups(model, args), weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=precision == torch.float16)
    weights = LossWeights()
    for item in args.loss_weight:
        name, value = item.split("=")
        if not hasattr(weights, name):
            raise SystemExit(f"Unknown loss weight {name!r}")
        setattr(weights, name, float(value))
    step = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        LOGGER.info("Resumed from %s at step %d", args.resume, step)

    with open(args.out / "config.json", "w") as f:
        json.dump({**{k: str(v) for k, v in vars(args).items()}, "weights": asdict(weights)}, f,
                  indent=2)
    log_file = open(args.out / "log.jsonl", "a")

    data_iter = iter(train_loader)
    running: dict[str, float] = {}
    tic = time.time()
    while step < args.steps:
        scale = lr_scale(step, args.warmup, args.steps)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * scale
        optimizer.zero_grad(set_to_none=True)

        for _ in range(args.clips_per_step):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)
            batch = {k: v[0].to(device, non_blocking=True) for k, v in batch.items()}
            if args.causal:
                # A random window per clip, so the model sees short and long context; the first
                # frames of every clip also see little context, like the start of a live stream.
                model.causal_window = random.randint(args.window_min, args.window_max)
            alpha, fg = model(batch["input"])
            terms = keying_losses(alpha, fg, batch["alpha"], batch["fg"], batch["input"],
                                  batch["bg"], weights)
            scaler.scale(terms["total"] / args.clips_per_step).backward()
            for k, v in terms.items():
                running[k] = running.get(k, 0.0) + float(v.detach()) / args.clips_per_step

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        step += 1

        if step % args.log_every == 0 or step == 1:
            n = 1 if step == 1 else args.log_every
            record = {k: v / n for k, v in running.items()}
            record.update(step=step, grad_norm=float(grad_norm), lr_scale=scale,
                          sec_per_step=(time.time() - tic) / n)
            if device.type == "cuda":
                record["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
            LOGGER.info(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                 for k, v in record.items()))
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            running, tic = {}, time.time()
            save_preview(args.out / "previews" / f"train_{step:07d}.png", batch, alpha, fg)

        if step % args.val_every == 0 or step == args.steps:
            model.causal_window = args.window_max if args.causal else None
            record = validate(model, val_loader, device, weights, step, args.out / "previews")
            record["step"] = step
            LOGGER.info("VAL " + " ".join(f"{k}={v:.4g}" for k, v in record.items()))
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()

        if step in args.snapshot_steps:
            torch.save({"model": model.state_dict(), "step": step, "preset": args.preset},
                       args.out / f"model_{step:07d}.pt")

        if step % args.save_every == 0 or step == args.steps:
            ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "step": step, "preset": args.preset}
            torch.save(ckpt, args.out / "last.pt")
            LOGGER.info("Saved %s", args.out / "last.pt")


if __name__ == "__main__":
    main()
