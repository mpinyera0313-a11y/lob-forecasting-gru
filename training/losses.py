"""Training losses. Shapes: pred/target (B, T, 2), mask (B, T) float."""
from __future__ import annotations

import torch

from utils import METRIC_CLIP


def _negative_wcorr(p: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Minus the mean over the last axis of the w-weighted Pearson of p and y, pooled over the batch and time axes."""
    total = w.sum((0, 1)).clamp_min(1e-8)
    yc = y - (w * y).sum((0, 1)) / total
    pc = p - (w * p).sum((0, 1)) / total
    cov = (w * yc * pc).sum((0, 1))
    var_y = (w * yc * yc).sum((0, 1))
    var_p = (w * pc * pc).sum((0, 1))
    return -(cov / torch.sqrt(var_y * var_p + 1e-12)).mean()


def weighted_pearson(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Negative batch Weighted Pearson, the same form as the competition metric."""
    y = target.clamp(-METRIC_CLIP, METRIC_CLIP)
    p = pred.clamp(-METRIC_CLIP, METRIC_CLIP)
    w = y.abs() * mask.unsqueeze(-1)
    return _negative_wcorr(p, y, w)


def delta_pearson(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Negative weighted Pearson of the row-to-row changes, dpred(t) = pred(t) - pred(t-1) with dy(t) = y(t) - y(t-1).

    The derivative term of Jhin, Kim & Park (KDD'24, arXiv 2407.01622). Within each window, on rows where
    the loss mask is on at t and t - 1; weights |y(t)| times mask(t), with y and pred clipped as in weighted_pearson
    (so the changes are those of the clipped series the metric sees); mean over t0 / t1.
    """
    y = target.clamp(-METRIC_CLIP, METRIC_CLIP)
    p = pred.clamp(-METRIC_CLIP, METRIC_CLIP)
    pair = mask[:, 1:] * (mask[:, :-1] > 0)
    w = y[:, 1:].abs() * pair.unsqueeze(-1)
    return _negative_wcorr(p[:, 1:] - p[:, :-1], y[:, 1:] - y[:, :-1], w)


def weighted_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE on clipped targets, weighted by |target| like the metric."""
    y = target.clamp(-METRIC_CLIP, METRIC_CLIP)
    w = y.abs() * mask.unsqueeze(-1)
    return (w * (pred - y) ** 2).sum() / w.sum().clamp_min(1e-8)


def aux_pearson(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over the aux targets of the negative Pearson on rows with mask 1. Shapes (B, T, k)."""
    total = mask.sum((0, 1)).clamp_min(1e-8)
    yc = target - (mask * target).sum((0, 1)) / total
    pc = pred - (mask * pred).sum((0, 1)) / total
    cov = (mask * yc * pc).sum((0, 1))
    var_y = (mask * yc * yc).sum((0, 1))
    var_p = (mask * pc * pc).sum((0, 1))
    return -(cov / torch.sqrt(var_y * var_p + 1e-12)).mean()


LOSSES = {"wpearson": weighted_pearson, "wmse": weighted_mse}
