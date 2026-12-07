"""Auxiliary training targets: self-made future quantities for extra heads. Training only, never shipped.

A target at row t describes rows after t of the same sequence. Each is built from the features alone, so it exists for
every training sequence; test time never needs it, because the heads are dropped at export. Rows whose horizon runs past
the end of the sequence have no target and are masked. A training window may end before the horizon: the target is
computed on the whole sequence first, so such rows keep their target.

What the i0 price columns are (reports/eda/aux_targets.md): not a price level. They move on the same rows but form two
quantities, A (i0_p0, i0_p3, ...) and B (i0_p1, i0_p2, ...), each a bounded, mean-reverting distance: about 13 distinct
values per sequence and no autocorrelation at 1,000 rows. So "move" here means the change of A or B, in the units of
the transformed column; the change over several events is a difference of two rows, not a growing sum.

Names:
  a_ev<n>, b_ev<n>     change of A / B from row t to the n-th book event after t (event time, as the real targets behave)
  a_row<n>, b_row<n>   change of A / B over the next n rows
  moves_row<n>         log(1 + number of i0 book events in the next n rows)
  trades_row<n>        log(1 + number of rows with an i0 trade update in the next n rows)
  volume_row<n>        log(1 + sum of |change of i0_dv0| over the next n rows)
  flow_row<n>          sum of (i0_dv0 - its sequence median) over the next n rows, signed. Screening only: the median
                       looks at every row of the sequence, so it is not in the final set

Row t enters a change only as the baseline of its first move: a target at t never depends on rows before t, and the
moves it sums all happen after t (validation/aux_check.py). Which ones were chosen and why: analysis/aux_candidates.py.
"""
from __future__ import annotations

import re

import numpy as np
import torch
from torch import nn

A_COLUMN, B_COLUMN = 0, 1                   # i0_p0, i0_p1: one column per quantity (see the module docstring)
PRICES = slice(0, 22)                       # the i0 price columns: an event is a row where they change
TRADE_COLUMN = 48                           # i0_dv0
CLIP = 5.0                                  # standardised targets are clipped, the sums have heavy tails


def book_events(features: np.ndarray) -> np.ndarray:
    """(T,) bool: row t is an i0 book event (its prices differ from row t - 1). Row 0 is not one."""
    return np.r_[False, (features[1:, PRICES] != features[:-1, PRICES]).any(1)]


def future_count(flags: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum of flags over rows t + 1 ... t + n, and whether that window fits in the sequence."""
    total = np.r_[0.0, np.cumsum(flags.astype(np.float64))]
    t = np.arange(len(flags))
    end = np.minimum(t + n, len(flags) - 1)
    return total[end + 1] - total[t + 1], t + n <= len(flags) - 1


def row_change(series: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros(len(series), dtype=np.float64)
    out[:-n] = series[n:] - series[:-n]
    return out, np.arange(len(series)) + n <= len(series) - 1


def event_change(series: np.ndarray, events: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """series at the n-th event after row t, minus series at row t."""
    rows = np.flatnonzero(events)
    position = np.searchsorted(rows, np.arange(len(series)), side="right") + n - 1      # events are strictly after t
    valid = position < len(rows)
    out = np.zeros(len(series), dtype=np.float64)
    out[valid] = series[rows[position[valid]]] - series[valid]
    return out, valid


def one_target(name: str, features: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    match = re.fullmatch(r"(a|b|moves|trades|volume|flow)_(ev|row)(\d+)", name)
    if not match or (match[2] == "ev" and match[1] not in "ab"):
        raise SystemExit(f"unknown aux target {name!r}; see training/aux_targets.py")
    kind, unit, n = match[1], match[2], int(match[3])
    if kind in ("a", "b"):
        series = features[:, A_COLUMN if kind == "a" else B_COLUMN].astype(np.float64)
        return event_change(series, events, n) if unit == "ev" else row_change(series, n)
    if kind == "moves":
        count, valid = future_count(events, n)
        return np.log1p(count), valid
    trades = features[:, TRADE_COLUMN].astype(np.float64)
    step = np.r_[0.0, np.abs(np.diff(trades))]
    if kind == "trades":
        count, valid = future_count(step != 0, n)
        return np.log1p(count), valid
    if kind == "volume":
        count, valid = future_count(step, n)
        return np.log1p(count), valid
    return future_count(trades - np.median(trades), n)


def sequence_targets(features: np.ndarray, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(T, k) raw targets and (T, k) validity for one whole sequence."""
    events = book_events(features)
    built = [one_target(name, features, events) for name in names]
    return np.stack([b[0] for b in built], 1), np.stack([b[1] for b in built], 1)


class AuxTargets:
    """The targets of one run: names and their standardisation, fitted on training sequences."""

    def __init__(self, names: list[str], mean: np.ndarray, std: np.ndarray):
        self.names, self.mean, self.std = list(names), np.asarray(mean), np.asarray(std)

    @classmethod
    def fit(cls, names: list[str], sequences) -> "AuxTargets":
        total, first, second = np.zeros(len(names)), np.zeros(len(names)), np.zeros(len(names))
        for seq in sequences:
            values, valid = sequence_targets(seq.features, names)
            mask = valid & seq.need[:, None]
            total += mask.sum(0)
            first += (values * mask).sum(0)
            second += (values * values * mask).sum(0)
        mean = first / total
        return cls(names, mean, np.sqrt(second / total - mean * mean))

    def of(self, seq) -> tuple[np.ndarray, np.ndarray]:
        """(T, k) standardised, clipped targets and (T, k) validity of one sequence, float32."""
        values, valid = sequence_targets(seq.features, self.names)
        standard = np.clip((values - self.mean) / self.std, -CLIP, CLIP)
        return standard.astype(np.float32), valid.astype(np.float32)

    def state(self) -> dict:
        return {"names": self.names, "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, state: dict) -> "AuxTargets":
        return cls(state["names"], state["mean"], state["std"])


class AuxHeads(nn.Module):
    """One linear output per target on the GRU's output, the same input as the model's own head.

    It sits beside the model, not inside it: a hook on model.head hands over that head's input, so connectome/model.py,
    the model's state dict, best.pt and the exported graph do not know it exists.
    """

    def __init__(self, model: nn.Module, n_targets: int):
        super().__init__()
        self.linear = nn.Linear(model.hidden, n_targets)
        self.output: torch.Tensor | None = None
        self.hook = model.head.register_forward_pre_hook(self.capture)

    def capture(self, _module, inputs) -> None:
        self.output = inputs[0]

    def forward(self) -> torch.Tensor:
        return self.linear(self.output)
