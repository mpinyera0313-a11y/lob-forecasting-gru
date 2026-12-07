"""Shared helpers for the EDA scripts in analysis/.

Every script streams one sequence (parquet row group) at a time through
connectome.data.SequenceFile and keeps only per-sequence summaries or
fixed-size accumulators, so memory stays flat whatever the sample size.
All scripts draw their sequences through sample_indices(), so the same
--seed and sizes give the same sequences in every script. Train samples never
include fold 0 of validation/splits/train_folds.json (the holdout).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from connectome.data import ROOT, Sequence, SequenceFile, select_indices
from utils import FEATURE_COLUMNS

OUT = ROOT / "reports" / "eda"
FIGURES = OUT / "figures"
FOLDS = ROOT / "validation" / "splits" / "train_folds.json"

# Feature blocks by column position (see the starter pack's docs/data_overview.md).
BLOCKS = {
    "i0_price": range(0, 22), "i0_volume": range(22, 44), "i0_trade_price": range(44, 48),
    "i0_trade_volume": range(48, 52), "i1_price": range(52, 74), "i1_volume": range(74, 96),
    "i1_trade_price": range(96, 100), "i1_trade_volume": range(100, 104), "extra": range(104, 112),
}
NAMES = list(FEATURE_COLUMNS)
# Lower/upper bound of a quantile-to-normal transform clipped at 1e-7: norm.ppf(1e-7) = -5.1993376.
QT_BOUND = 5.1993375

# Colours: dataviz reference palette (validated slots 1-2 for train/valid).
TRAIN, VALID, MUTED = "#2a78d6", "#eb6834", "#898781"
INK, INK2, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SPLIT_COLOR = {"train": TRAIN, "valid": VALID}


# ---------------------------------------------------------------- sampling / CLI

def base_parser(doc: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-train", type=int, default=200, help="train sequences (folds 1-4 only)")
    parser.add_argument("--n-valid", type=int, default=200, help="valid sequences")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true", help="no progress lines")
    return parser


def folds() -> list[list[int]]:
    return json.loads(FOLDS.read_text())["folds"]


def sample_indices(split: str, n: int, seed: int, only_folds: Iterable[int] | None = None) -> np.ndarray:
    """Seeded row-group indices. Train never includes fold 0 unless asked for explicitly."""
    total = len(SequenceFile(split))
    if split != "train":
        return select_indices(total, n, seed=seed)
    keep = set().union(*(folds()[k] for k in (only_folds if only_folds is not None else (1, 2, 3, 4))))
    return select_indices(total, n, exclude=set(range(total)) - keep, seed=seed)


def stream(split: str, indices: Iterable[int], quiet: bool = False, label: str = "") -> Iterator[Sequence]:
    """Yield sequences one at a time, printing progress to stderr about every 10%."""
    indices = list(indices)
    file, started = SequenceFile(split), time.time()
    step = max(1, len(indices) // 10)
    for done, seq in enumerate(file.iter(indices), 1):
        yield seq
        if not quiet and (done % step == 0 or done == len(indices)):
            elapsed = time.time() - started
            print(f"  {label or split}: {done}/{len(indices)} sequences  {elapsed:.0f}s elapsed  "
                  f"~{elapsed / done * (len(indices) - done):.0f}s left", file=sys.stderr, flush=True)


def provenance(args: argparse.Namespace, samples: dict[str, np.ndarray]) -> dict:
    def git(*cmd):
        try:
            return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    return {
        "script": Path(sys.argv[0]).stem if sys.argv[0] else "",
        "argv": sys.argv[1:],
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "seed": getattr(args, "seed", None),
        "sequences": {k: int(len(v)) for k, v in samples.items()},
        "row_groups": {k: [int(i) for i in v] for k, v in samples.items()},
        "note": "train samples come from folds 1-4 only; fold 0 (holdout) is excluded",
    }


# ---------------------------------------------------------------- output

def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else float(f"{float(obj):.6g}")
    return obj


def write_json(name: str, payload: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(_clean(payload), indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def plt():
    """matplotlib.pyplot with the report style (imported lazily: Agg backend, no display)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot
    pyplot.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "legend.frameon": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "lines.linewidth": 2, "figure.dpi": 150,
    })
    return pyplot


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blue_red", ["#0d366b", "#2a78d6", "#f0efec", "#e34948", "#8a1f1f"])


def save_figure(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    fig.clf()
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def block_separators(ax, axis: str = "x", labels: bool = True, n: int = 112) -> None:
    """Thin lines between feature blocks plus block names, for per-feature plots."""
    for name, r in BLOCKS.items():
        if r.start:
            (ax.axvline if axis == "x" else ax.axhline)(r.start - 0.5, color=AXIS, lw=0.6)
        if labels:
            mid = (r.start + r.stop - 1) / 2
            if axis == "x":
                ax.text(mid, 1.01, name.replace("_", " "), transform=ax.get_xaxis_transform(), ha="center",
                        va="bottom", fontsize=6, color=INK2, rotation=30)


# ---------------------------------------------------------------- statistics

def describe(values) -> dict:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0}
    q = np.quantile(v, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {"n": len(v), "mean": v.mean(), "std": v.std(), "min": q[0], "q05": q[1], "q25": q[2],
            "median": q[3], "q75": q[4], "q95": q[5], "max": q[6]}


def bootstrap_ratio(a, b, stat=np.median, n_boot: int = 2000, seed: int = 0) -> dict:
    """stat(a) / stat(b) with a 95% percentile CI, resampling sequences (not rows)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(a, len(a))) / stat(rng.choice(b, len(b))) for _ in range(n_boot)]
    return {"ratio": stat(a) / stat(b), "ci95": np.quantile(boots, [0.025, 0.975]), "n_a": len(a), "n_b": len(b)}


class Hist:
    """Fixed-bin streaming histogram with overflow bins and approximate quantiles."""

    def __init__(self, lo: float, hi: float, bins: int):
        self.edges = np.linspace(lo, hi, bins + 1)
        self.counts = np.zeros(bins + 2, dtype=np.float64)   # [underflow, bins..., overflow]

    def add(self, x, weights=None) -> None:
        idx = np.searchsorted(self.edges, np.asarray(x).ravel(), side="right")
        idx[np.asarray(x).ravel() == self.edges[-1]] = len(self.edges) - 1
        self.counts += np.bincount(idx, weights=None if weights is None else np.asarray(weights).ravel(),
                                   minlength=len(self.counts))

    @property
    def total(self) -> float:
        return float(self.counts.sum())

    def density(self) -> np.ndarray:
        return self.counts[1:-1] / self.total / np.diff(self.edges)

    def quantiles(self, qs) -> list[float]:
        cum = np.cumsum(self.counts) / self.total
        return [float(self.edges[np.clip(np.searchsorted(cum, q), 1, len(self.edges)) - 1]) for q in qs]


def wcorr(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted Pearson of every column of x (n, k) with y (n,). NaN for constant columns."""
    x = np.asarray(x, np.float64).reshape(len(y), -1)
    total = w.sum()
    xm, ym = w @ x / total, w @ y / total
    xc, yc = x - xm, y - ym
    cov = (w * yc) @ xc / total
    sx, sy = np.sqrt((w @ xc**2) / total), np.sqrt((w * yc) @ yc / total)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sx > 1e-12, cov / (sx * sy), np.nan)


class WCorr:
    """Pooled weighted correlation of k candidate columns with one target, streamed over sequences.

    Merges per-sequence centred moments (like utils.GlobalAccumulator), so
    between-sequence differences in level count exactly as in the metric.
    """

    def __init__(self, k: int):
        self.w = 0.0
        self.mx, self.my = np.zeros(k), 0.0
        self.sxx, self.syy, self.sxy = np.zeros(k), 0.0, np.zeros(k)

    def add(self, x: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
        weight = float(w.sum())
        if weight <= 0:
            return
        x = np.asarray(x, np.float64)
        mx, my = w @ x / weight, float(w @ y / weight)
        xc, yc = x - mx, y - my
        total = self.w + weight
        dx, dy, c = mx - self.mx, my - self.my, self.w * weight / total
        self.sxx += w @ xc**2 + dx**2 * c
        self.syy += float((w * yc) @ yc) + dy**2 * c
        self.sxy += (w * yc) @ xc + dx * dy * c
        self.mx += dx * weight / total
        self.my += dy * weight / total
        self.w = total

    def corr(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.sxx > 1e-12, self.sxy / np.sqrt(self.sxx * self.syy), np.nan)


def metric_weights(targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Clipped targets and |clipped target| weights, exactly as the metric uses them."""
    y = np.clip(np.asarray(targets, np.float64), -2.0, 2.0)
    return y, np.abs(y)


def acf_fft(y: np.ndarray, max_lag: int) -> np.ndarray:
    """Autocorrelation of y (demeaned) at lags 0..max_lag (standard biased estimator)."""
    y = np.asarray(y, np.float64) - np.mean(y)
    n = len(y)
    f = np.fft.rfft(y, 2 * n)
    ac = np.fft.irfft(f * np.conj(f), 2 * n)[:max_lag + 1]
    return ac / ac[0] if ac[0] > 0 else np.full(max_lag + 1, np.nan)


def xcorr_fft(a: np.ndarray, b: np.ndarray, max_lag: int) -> np.ndarray:
    """corr(a_t, b_{t+k}) for k = -max_lag..max_lag (both demeaned; biased estimator)."""
    a = np.asarray(a, np.float64) - np.mean(a)
    b = np.asarray(b, np.float64) - np.mean(b)
    n = len(a)
    c = np.fft.irfft(np.conj(np.fft.rfft(a, 2 * n)) * np.fft.rfft(b, 2 * n), 2 * n)
    out = np.concatenate([c[-max_lag:], c[:max_lag + 1]])
    denom = np.sqrt((a @ a) * (b @ b))
    return out / denom if denom > 0 else np.full(2 * max_lag + 1, np.nan)


def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start positions and lengths of runs of consecutive True values."""
    d = np.diff(np.concatenate([[0], np.asarray(mask, np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return starts, ends - starts


def trailing_mean(a: np.ndarray, k: int) -> np.ndarray:
    """Causal mean over rows t-k+1..t (expanding at the start), along axis 0."""
    a = np.asarray(a, np.float64)
    c = np.cumsum(a, axis=0)
    out = c.copy()
    out[k:] = c[k:] - c[:-k]
    counts = np.minimum(np.arange(1, len(a) + 1), k).reshape(-1, *([1] * (a.ndim - 1)))
    return out / counts


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the ROC curve (ties averaged): P(score of a positive > score of a negative)."""
    from scipy.stats import rankdata
    label = np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
