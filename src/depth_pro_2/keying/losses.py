"""Matting losses for clips. Every tensor is ``(T, C, H, W)``; colours in the network's space.

Weights are first guesses (marked GUESS) to be tuned once real runs exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from .color import srgb_to_linear


@dataclass
class LossWeights:
    alpha_l1: float = 1.0
    alpha_laplacian: float = 1.0  # GUESS
    alpha_gradient: float = 0.5  # GUESS
    foreground: float = 1.0  # GUESS
    composite: float = 1.0  # GUESS
    temporal: float = 0.5  # GUESS
    extra: dict = field(default_factory=dict)


def _gauss_kernel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device, dtype=dtype)
    k = torch.outer(k, k)
    return (k / k.sum()).view(1, 1, 5, 5)


def laplacian_pyramid(x: torch.Tensor, levels: int = 5) -> list[torch.Tensor]:
    kernel = _gauss_kernel(x.device, x.dtype).expand(x.shape[1], 1, 5, 5)
    out = []
    current = x
    for _ in range(levels):
        blurred = F.conv2d(F.pad(current, (2, 2, 2, 2), mode="reflect"), kernel, groups=x.shape[1])
        down = blurred[..., ::2, ::2]
        up = F.interpolate(down, size=current.shape[-2:], mode="bilinear", align_corners=False)
        out.append(current - up)
        current = down
    out.append(current)
    return out


def laplacian_loss(pred: torch.Tensor, target: torch.Tensor, levels: int = 5) -> torch.Tensor:
    """L1 over a Laplacian pyramid, coarser bands weighted up (2^i), normalized to sum to 1."""
    bands = list(zip(laplacian_pyramid(pred, levels), laplacian_pyramid(target, levels)))
    weights = [2.0**i for i in range(len(bands))]
    loss = sum(w * F.l1_loss(p, t) for w, (p, t) in zip(weights, bands))
    return loss / sum(weights)


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    def grads(x):
        return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]

    (pdx, pdy), (tdx, tdy) = grads(pred), grads(target)
    return F.l1_loss(pdx, tdx) + F.l1_loss(pdy, tdy)


def keying_losses(
    pred_alpha: torch.Tensor,
    pred_fg: torch.Tensor,
    gt_alpha: torch.Tensor,
    gt_fg: torch.Tensor,
    input_rgb: torch.Tensor,
    background: torch.Tensor | None,
    weights: LossWeights,
    colors_are_srgb: bool = True,
) -> dict[str, torch.Tensor]:
    """All terms, unweighted, plus ``total``.

    * ``alpha_l1``, ``alpha_laplacian``, ``alpha_gradient``: matte accuracy and edge sharpness.
    * ``foreground``: L1 on straight FG colour, weighted by GT alpha, so pixels that are mostly
      background (where FG colour is ill-defined) count less. This is what teaches despill.
    * ``composite``: re-composite prediction over the GT background and compare to the input,
      done in linear light because that is where compositing is physically correct. Needs ``bg``.
      Without a background, falls back to premultiplied-FG L1 (``alpha * fg``).
    * ``temporal``: frame-to-frame differences of prediction match those of the GT, which
      penalises flicker without forbidding real motion. Zero for single-frame clips.
    """
    terms: dict[str, torch.Tensor] = {}
    terms["alpha_l1"] = F.l1_loss(pred_alpha, gt_alpha)
    terms["alpha_laplacian"] = laplacian_loss(pred_alpha, gt_alpha)
    terms["alpha_gradient"] = gradient_loss(pred_alpha, gt_alpha)

    fg_weight = gt_alpha.clamp(min=0.0)
    terms["foreground"] = (fg_weight * (pred_fg - gt_fg).abs()).sum() / (
        3 * fg_weight.sum() + 1.0
    )

    to_lin = srgb_to_linear if colors_are_srgb else (lambda x: x)
    if background is not None:
        comp = to_lin(pred_fg) * pred_alpha + to_lin(background) * (1 - pred_alpha)
        terms["composite"] = F.l1_loss(comp, to_lin(input_rgb))
    else:
        terms["composite"] = F.l1_loss(pred_fg * pred_alpha, gt_fg * gt_alpha)

    if pred_alpha.shape[0] > 1:
        pa = torch.cat([pred_alpha, pred_alpha * pred_fg], dim=1)
        ga = torch.cat([gt_alpha, gt_alpha * gt_fg], dim=1)
        terms["temporal"] = F.l1_loss(pa[1:] - pa[:-1], ga[1:] - ga[:-1])
    else:
        terms["temporal"] = pred_alpha.new_zeros(())

    total = pred_alpha.new_zeros(())
    for name, value in terms.items():
        total = total + getattr(weights, name) * value
    terms["total"] = total
    return terms
