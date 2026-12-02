# Keying experiment: Depth Pro 2 → RGBA greenscreen keyer

A learning experiment: fine-tune Depth Pro 2 on the
[CorridorKey dataset](https://huggingface.co/datasets/nikopueringer/CorridorKeyDataset) to output
alpha plus an unmixed, despilled foreground for video. Apple's weights and CorridorKey are both
non-commercial; this is for understanding the architecture, not for shipping.

## What changed from depth

| Part | Depth Pro 2 | Keyer |
| --- | --- | --- |
| Encoder (DINOv3 ViT + cross-frame attention) | as is | as is, optional grad checkpointing / freezing |
| Reassemble + DPT decoder (ends at 1/2 res) | as is | as is |
| Pixel path | none (finest learned features are 1/16 tokens) | `DetailBranch`: convs on raw RGB at 1 and 1/2 res |
| Head | 1 ch, ReLU inverse depth | 4 ch: sigmoid alpha + FG as residual on the input |
| Losses | (not released) | alpha L1, Laplacian, gradient; alpha-weighted FG; composite (linear light); frame-difference temporal |

Code: `src/depth_pro_2/keying/` (model, losses, data, colour), `scripts/train_keyer.py`,
`scripts/inspect_corridorkey.py`, `scripts/key_video.py`.

## Running it

```bash
uv sync --extra keying    # adds OpenEXR for reading the dataset

# 1. Smoke test, CPU, no downloads (~1 min).
uv run python scripts/train_keyer.py --synthetic --preset depthpro2-s --init random \
    --crop 128 --frames 3 --steps 20 --workers 0 --out out/smoke

# 2. Download the dataset (gated: your HF account needs access). Use a read token from
#    https://huggingface.co/settings/tokens. Start with ~10 clips; the full set is ~450 GB.
uv run hf auth login
uv run hf download nikopueringer/CorridorKeyDataset --repo-type dataset \
    --include "manifest.json" "Clip_000*/*" --local-dir /path/to/CorridorKeyDataset
#    Later, drop --include for everything (it resumes and skips files already present).

# 3. Verify downloads against the manifest md5s and check the compositing rule.
uv run python scripts/inspect_corridorkey.py /path/to/CorridorKeyDataset --clips 3 --verify 10

# 4. Train. Apple weights download on first use (or put them in ./checkpoints/).
uv run python scripts/train_keyer.py --data /path/to/CorridorKeyDataset \
    --preset depthpro2-l --init apple --frames 4 --crop 512 --grad-checkpointing \
    --out out/l-corridorkey

# 5. Key a video.
uv run python scripts/key_video.py out/l-corridorkey/last.pt shot.mp4 -o out/keyed
```

Outputs: `out/<run>/log.jsonl` (losses, grad norm, memory), `previews/*.png` (rows are frames;
columns are input, GT alpha, predicted alpha, predicted FG over a checkerboard, GT FG over a
checkerboard), `last.pt`.

Memory knobs if L does not fit: `--crop 384`, `--frames 2`, `--freeze-blocks 12`, or start with
`--preset depthpro2-b` / `-s` to iterate faster.

## Live (causal) keying

Depth Pro 2's temporal information flows only through its cross-frame blocks (8 of 24 in L),
where frames attend to each other's patch tokens with no time position. Two ways to use them:

- Clips (default): every frame in a clip attends to every other one, past and future.
- Live: frame t attends to itself and the `N - 1` frames before it. At inference, a key-value
  cache holds the past frames (`DepthPro2Keyer.step` with `KVCache(N)`, or
  `key_video.py --live --window N`), so each new frame costs the same however long the stream.

`train_keyer.py --causal` trains in exactly the live setting: a mask in the cross-frame blocks
gives each frame of a clip only its own past window, so training and live keying compute the same
thing (`tests/test_keying_causal.py` checks this frame by frame). `--window-min/--window-max`
draw a random window per clip so the model learns both short context and long context; the first
frames of every clip have little context, like the start of a stream.

```bash
uv run python scripts/train_keyer.py --data ... --preset depthpro2-l --init apple \
    --causal --frames 16 --window-min 1 --window-max 16 --crop 512 --grad-checkpointing
uv run python scripts/key_video.py out/run/last.pt camera.mp4 --live --window 16
```

Memory (estimated from CPU activation accounting, L, full fine-tune, AdamW, bf16, gradient
checkpointing; check `max_mem_gb` in `log.jsonl` on the first GPU run):
about 12 GB at 16 frames x 512 px, about 18-19 GB at 16 x 768, and over 24 GB at 16 x 1024.

## Dataset conventions (from the CorridorKey README) and remaining guesses

- 1,079 clips, 52,480 frames, 2048x2048 float32 scene-linear RGBA EXRs, A always 1.
  Alpha is in R (=G=B), clamped to [0, 1]. FG is premultiplied; the loader un-premultiplies it
  in linear light, then converts everything to sRGB for the network.
- `manifest.json` is used when present: clips not fully downloaded are skipped, duplicate md5s
  are dropped, and `inspect_corridorkey.py --verify N` checks downloads against the md5s.
- Validation is every 25th clip by clip number, so the split stays stable as more clips arrive.
- GUESS: clipping HDR values above 1.0 after the sRGB conversion is acceptable for now.
- GUESS: loss weights, learning rates (new 3e-4, decoder 1e-4, encoder 1e-5), crop scale range.
- Each training clip reads 4 EXRs of 64 MB per frame, so data loading may be the bottleneck.
  If GPU utilisation is low, pre-convert to half-res float16 `.npy`, or raise `--workers`.

## Things worth trying once the baseline trains

- `--init dinov3` vs `--init apple`: how much does depth pretraining help matting? This is the
  question that matters for our own model, which will start from DINOv3.
- Longer clips (`--frames 8+`) and whether cross-frame attention reduces alpha flicker.
- Overlapping, blended clip inference in `key_video.py`, as in Depth Pro 2's buffered mode.
