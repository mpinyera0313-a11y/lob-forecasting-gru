"""Batched evaluation with the official GlobalAccumulator.

Any ``predict_batch(features: (B, 20000, 112)) -> (B, 20000, 2)`` callable
can be scored, so training (torch) and validation (ONNX) share one path.
Masks:
  "scored" - need_prediction AND is_scored (the official validation metric)
  "all"    - every required row (proxy for the hidden test mask; works on train)
"""
from __future__ import annotations

import sys
import time
from typing import Callable, Iterable

import numpy as np

from utils import METRIC_CLIP, GlobalAccumulator
from connectome.data import SequenceFile


def sequence_moments(targets: np.ndarray, predictions: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The six weighted sums (w, wy, wyy, wp, wpp, wyp) of one sequence's masked rows, per target.

    Clipped and |y|-weighted exactly like the metric. predictions (rows, 2) gives (2, 6); (rows, models, 2) gives
    (models, 2, 6). The sums add up over sequences, so pooled_wp can score any resample of sequences without
    re-reading data: that is what the bootstraps over sequences use.
    """
    y = np.clip(targets[mask].astype(np.float64), -METRIC_CLIP, METRIC_CLIP)              # (n, 2)
    p = np.clip(predictions[mask].astype(np.float64), -METRIC_CLIP, METRIC_CLIP)          # (n, [models,] 2)
    w = np.abs(y)
    out = np.empty((*p.shape[1:], 6))
    out[..., 0] = w.sum(0)
    out[..., 1] = (w * y).sum(0)
    out[..., 2] = (w * y * y).sum(0)
    out[..., 3] = np.einsum("ns,n...s->...s", w, p)
    out[..., 4] = np.einsum("ns,n...s->...s", w, p * p)
    out[..., 5] = np.einsum("ns,n...s->...s", w * y, p)
    return out


def pooled_wp(sums: np.ndarray) -> np.ndarray:
    """Pooled Weighted Pearson (mean of the two targets) from summed moments (..., 2, 6)."""
    w, sy, syy, sp, spp, syp = np.moveaxis(sums, -1, 0)
    cov = syp / w - sy * sp / w ** 2
    corr = cov / np.sqrt((syy / w - (sy / w) ** 2) * (spp / w - (sp / w) ** 2))
    return corr.mean(-1)


def score(file: SequenceFile, indices: Iterable[int], predict_batch: Callable[[np.ndarray], np.ndarray],
          batch_size: int = 16, masks: Iterable[str] | None = None, progress: bool = False,
          per_sequence: dict | None = None) -> dict[str, dict]:
    """Official scores per mask. If per_sequence is a dict, it also receives, per mask, one sequence_moments
    array per sequence in the order of indices (for bootstraps over sequences)."""
    indices = list(indices)
    started, done = time.time(), 0
    if masks is None:
        masks = ("scored", "all") if file.has_scored else ("all",)
    masks = tuple(masks)
    if "scored" in masks and not file.has_scored:
        raise ValueError(f"{file.path.name} has no is_scored column; use mask 'all'")
    accumulators = {m: GlobalAccumulator() for m in masks}
    batch = []

    def flush():
        nonlocal done
        predictions = np.asarray(predict_batch(np.stack([s.features for s in batch])), dtype=np.float32)
        for seq, pred in zip(batch, predictions):
            for mask_name, acc in accumulators.items():
                mask = seq.need & seq.scored if mask_name == "scored" else seq.need
                acc.add(seq.targets, pred, mask)
                if per_sequence is not None:
                    per_sequence.setdefault(mask_name, []).append(sequence_moments(seq.targets, pred, mask))
        done += len(batch)
        batch.clear()
        if progress:
            elapsed = time.time() - started
            eta = elapsed / done * (len(indices) - done)
            print(f"  {done}/{len(indices)} sequences  {elapsed:.0f}s elapsed  ~{eta:.0f}s left",
                  file=sys.stderr, flush=True)

    for seq in file.iter(indices):
        batch.append(seq)
        if len(batch) == batch_size:
            flush()
    if batch:
        flush()
    return {m: acc.result() for m, acc in accumulators.items()}


def summary(results: dict[str, dict]) -> str:
    return "  ".join(f"{m}: wp={r['weighted_pearson']:.6f} (t0={r['t0']:.4f}, t1={r['t1']:.4f}, "
                     f"n={r['blocks']})" for m, r in results.items())
