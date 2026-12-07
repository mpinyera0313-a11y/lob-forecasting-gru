"""Feature transforms.

Transforms are torch modules so they are exported into the ONNX graph along
with the model; inference never re-implements them, which removes the risk
of mismatch between training and inference. Statistics are fitted here in numpy.

Optional input features (model.inputs in a config, see InputFeatures) are
computed from the raw 112 features inside the model too, so they ship in
model.onnx. With no inputs the model is exactly the plain one.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from torch import nn

from utils import N_FEATURES


def fit_feature_stats(sequences: Iterable, inputs: "InputFeatures | None" = None) -> dict[str, np.ndarray]:
    """Per-column mean/std over all rows of the given sequences (float64 sums).

    With inputs, the columns are the model's inputs (kept raw features + derived ones), each sequence computed from
    its row 0 as at inference.
    """
    count, total, total_sq = 0, 0.0, 0.0
    for seq in sequences:
        x = (seq.features if inputs is None else inputs.compute(seq.features)).astype(np.float64)
        count += len(x)
        total = total + x.sum(0)
        total_sq = total_sq + (x * x).sum(0)
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 0.0))
    return {"mean": mean.astype(np.float32), "std": np.maximum(std, 1e-6).astype(np.float32)}


class Normalizer(nn.Module):
    """Standardise then clip; statistics are buffers, so they ship inside the ONNX."""

    def __init__(self, n_features: int = N_FEATURES, clip: float = 10.0):
        super().__init__()
        self.clip = clip
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))

    def set_stats(self, stats: dict[str, np.ndarray]) -> None:
        self.mean.copy_(torch.as_tensor(stats["mean"]))
        self.std.copy_(torch.as_tensor(stats["std"]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / self.std, -self.clip, self.clip)


# ---------------------------------------------------------------- optional input features (model.inputs)
#
# Facts used below (reports/eda.md §4 and checks on 120 train + valid sequences, 2026-10-28):
# - The 22 price features of an instrument change on the same rows: on a change row either all 22 change or (rarely,
#   < 1%) one index half (0-10 or 11-21). Each feature has its own monotone quantile transform, so the sign of a change
#   is meaningful but levels are not comparable. Relative to p0, features 0, 3, 7, 8, 18, 21 move the same way on
#   75-100% of change rows in every sequence and 4, 13, 16, 19, 20 the opposite way on 69-100%; the rest are
#   close to a coin flip. The same groups hold for i1.
# - The 4 trade-volume slots dv0-dv3 of an instrument are all equal on "quiet" (no trade) rows, at one of three
#   per-sequence values shared by i0 and i1 (0.025322184 / 0.03798835 / 0.076031625, exactly these float32 values).
#   On trade rows they differ and fall on both sides of the quiet value: dv looks signed around it. The quiet value
#   partly reveals the tick unit.
#
# Speed: the server runs the model one row at a time, and onnxruntime then pays a fixed cost of roughly 0.3-0.5 us per
# graph node, whatever its size. So the module is written for few nodes: fixed matrices (one MatMul) instead of column
# slices and reshapes, sign/relu arithmetic instead of comparisons and casts, and one state tensor per kind of memory.

FAMILIES = ("drop_aux", "tick_hint", "activity", "imbalance", "trade_flow", "event_timing", "cross")
N_AUX = 8                                                    # a0-a7, the last 8 raw columns
PRICES = (range(0, 22), range(52, 74))                       # i0, i1 price features
VOLUMES = (range(22, 44), range(74, 96))                     # i0, i1 volumes: index 0-10 bid half, 11-21 ask half
TRADE_VOLUMES = (range(48, 52), range(100, 104))             # i0, i1 dv0-dv3
QUIET_VALUES = (0.025322184, 0.03798835, 0.076031625)
QUIET_TOLERANCE = 2e-3                                       # the three values are >= 0.0127 apart
MOVE_MIN_CHANGED = 11                                        # a row "moved" if at least half of the 22 prices changed
VOTE_UP, VOTE_DOWN = (0, 3, 7, 8, 18, 21), (4, 13, 16, 19, 20)   # price features that move like / against p0
ACTIVITY_SPANS = (100, 1000)
FLOW_SPANS = (10, 100)
RESET = 1e6                                                  # > any row count, so relu(count + 1 - RESET) = 0
PRIORITY = (0.3, 0.2, 0.1, 0.5)                              # tie-breaks for the quiet-value votes (see forward)


class InputFeatures(nn.Module):
    """Derived inputs computed causally inside the model; the families in `families` are switched on.

    forward(x, state) maps raw features (batch, time, 112) to model inputs (batch, time, n_out): the raw columns
    (without a0-a7 under drop_aux) followed by the derived columns of each family, in FAMILIES order (`names`).
    Row t uses rows 0..t of its sequence only, warm-up included. Everything a row needs from earlier rows is in
    `state`, a tuple of tensors (`state_names`, all zero at the start of a sequence), and the updated state is
    returned, so the module runs the same on a whole sequence, in chunks or one row at a time. In the ONNX model these
    are extra state tensors after the GRU's, under the existing contract. Families without memory (drop_aux,
    imbalance) need none.

    Families, per instrument where it says "i0, i1":
      drop_aux      remove a0-a7. A2's ridge lost nothing without them (reports/eda/history.json)
      tick_hint     which of the 3 quiet dv values the sequence has, one-hot, + "not known yet". Every row on which an
                    instrument's 4 dv are all within QUIET_TOLERANCE of a quiet value is a vote for it (i0 and i1 vote
                    separately); the hint is the value with the most votes so far (ties: the smaller value), unknown
                    before the first vote. The quiet value predicts the target tick unit in 83% of sequences (EDA), a
                    scale the model otherwise has to infer
      activity      EMAs over ~100 and ~1,000 rows of "i0 traded", "i1 traded" and "i0 moved": how busy the market
                    has been. Signal is in activity levels (EDA: past trade rate correlates 0.10-0.16 with t0)
      imbalance     mean bid-half minus mean ask-half volume feature (index 0-10 minus 11-21), i0, i1: book pressure.
                    Volume features carry most of the current-row signal (A2: the largest drop when removed)
      trade_flow    "traded this row" (i0, i1), the signed trade pressure dv - quiet value of each of the 4 dv slots
                    (i0, i1; 0 on quiet rows and while the quiet value is unknown) and its EMAs over ~10 and ~100
                    rows: the direction of recent trading. The slots are 4 different summaries of the same trades
                    (rank correlations from -0.5 to +0.6), so they are kept apart rather than averaged
      event_timing  log(1 + rows since i0's last price move), log(1 + rows since i0's last trade) and the direction
                    of i0's last move (+1 / -1, 0 before the first): where in the event cycle the market is
      cross         i0 direction x i1 direction this row (+1 same, -1 opposite, 0 if either did not move), and i0
                    imbalance minus i1 imbalance: whether the two instruments agree

    Definitions shared by the families:
      moved       at least MOVE_MIN_CHANGED of the instrument's 22 prices differ from the previous row (never on the
                  first row of a sequence): robust to a single feature changing alone
      direction   on a moved row, the sign of a vote over the 11 features with a consistent sign: +1 for each of
                  VOTE_UP that rose or VOTE_DOWN that fell, -1 for the opposite, so oriented like p0 (which way is
                  "up" in price terms is unknown); 0 on rows that did not move or on a tied vote
      traded      the instrument's 4 dv slots are not all equal (EDA: this and its "quiet" agreed on 100% of rows)
      EMA over n  e_t = (1 - 1/n) e_(t-1) + x_t / n from e = 0, divided by the same recurrence run on a constant 1,
                  which is 1 - (1 - 1/n)^(t+1) (bias correction, computed without pow so torch and onnxruntime agree):
                  the first row's value is x_0 and early rows are weighted averages of the rows so far
      rows since  0 on an event row, else the previous value + 1; before the first event it counts from row 0 as 1

    Memory (state tensors): the quiet-value votes so far (running sums, CumSum), the previous row's prices plus a
    "seen a row" flag (the first row of a sequence compares against zeros, and the flag masks it), and the recurrent
    units: one ONNX RNN op (relu, fixed diagonal weights) holds every EMA (of a non-negative signal; signed ones as
    EMA(x+) - EMA(x-)) and every "rows since" counter (reset by a large negative input). Counts are integers below
    2^24, so exact in float32.

    Training windows start from a zero state like the GRU's (train.py), so in training a window's first rows see
    features as if the sequence started there. That matters only for the slow EMAs (~1,000 rows); at inference and in
    fit_feature_stats every sequence starts at row 0.
    """

    def __init__(self, families: Iterable[str]):
        super().__init__()
        families = list(families)
        unknown = sorted(set(families) - set(FAMILIES))
        if unknown:
            raise ValueError(f"unknown model.inputs {unknown}; choose from {list(FAMILIES)}")
        self.families = tuple(f for f in FAMILIES if f in families)
        on = set(self.families)
        self.n_raw = N_FEATURES - N_AUX if "drop_aux" in on else N_FEATURES
        self.use_votes = bool(on & {"tick_hint", "trade_flow"})
        self.use_traded = bool(on & {"activity", "trade_flow", "event_timing"})
        self.use_prices = bool(on & {"activity", "event_timing", "cross"})
        self.use_direction = bool(on & {"event_timing", "cross"})
        # Signals the recurrent units read, in input order (a constant 1 follows them)
        rnn_signals = ["traded", "moved"] if on & {"activity", "event_timing"} else []
        if "event_timing" in on:
            rnn_signals += ["updown"]                        # up i0, up i1, down i0, down i1
        if "trade_flow" in on:
            rnn_signals += ["pressure"]                      # relu of [pressure, -pressure]

        # One affine map of the raw row gives every per-row linear quantity: lin = x @ lin_w + lin_b, cut into parts.
        cols, bias, self.lin_parts = [], [], []

        def part(name: str, columns: list[dict[int, float]], offsets: list[float] | None = None) -> None:
            self.lin_parts.append((name, len(columns)))
            cols.extend(columns)
            bias.extend(offsets or [0.0] * len(columns))

        if self.use_prices:                                  # 44 prices + a constant 1 (the "seen a row" flag)
            part("prices", [{j: 1.0} for r in PRICES for j in r] + [{}], [0.0] * 44 + [1.0])
        if self.use_traded:                                  # dv_j - dv_0, j = 1..3, i0 then i1
            part("dv_spread", [{r[j]: 1.0, r[0]: -1.0} for r in TRADE_VOLUMES for j in (1, 2, 3)])
        if self.use_votes:                                   # dv_ij - quiet value k, (instrument, k, slot)
            part("dv_quiet", [{j: 1.0} for r in TRADE_VOLUMES for q in QUIET_VALUES for j in r],
                 [-q for r in TRADE_VOLUMES for q in QUIET_VALUES for j in r])
        if "trade_flow" in on:                               # dv and -dv, i0 then i1
            part("dv", [{j: sign} for sign in (1.0, -1.0) for r in TRADE_VOLUMES for j in r])
        half = lambda r, sign: {j: sign / 11 for j in r[:11]} | {j: -sign / 11 for j in r[11:]}
        if "imbalance" in on:                                # direct outputs
            part("imbalance", [half(r, 1.0) for r in VOLUMES])
        if "cross" in on:
            part("imbalance_diff", [half(VOLUMES[0], 1.0) | {j: v for j, v in half(VOLUMES[1], -1.0).items()}])
        if rnn_signals:
            part("one", [{}], [1.0])                         # constant input of the EMA bias-correction units
        lin_w = torch.zeros(N_FEATURES, len(cols))
        for c, weights in enumerate(cols):
            for j, v in weights.items():
                lin_w[j, c] = v
        self.register_buffer("lin_w", lin_w)
        self.register_buffer("lin_b", torch.tensor(bias))
        self.has_bias = any(bias)

        # Small fixed matrices that replace reshapes and reductions
        block = lambda rows, groups: torch.block_diag(*[torch.ones(rows, 1)] * groups)
        if self.use_traded:
            self.register_buffer("spread_sum", block(3, 2))                            # (6, 2): per instrument
        if self.use_votes:
            self.register_buffer("quiet_sum", block(4, 6))                             # (24, 6): over the 4 slots
            votes = torch.zeros(6, 4)
            for i in range(2):
                votes[3 * i:3 * i + 3, :3] += torch.eye(3)                             # (6, 4): over instruments
            self.register_buffer("vote_sum", votes)
            self.register_buffer("priority", torch.tensor(PRIORITY))
            quiet = torch.tensor([*QUIET_VALUES, 0.0]).unsqueeze(-1).expand(4, 8)
            self.register_buffer("quiet_value", torch.cat([quiet, -quiet], 1))            # (4, 16): [q, -q]
            self.register_buffer("known", torch.tensor([1.0, 1.0, 1.0, 0.0]).unsqueeze(-1).expand(4, 16).clone())
        if self.use_prices:                                  # columns (i0, i1, i0, i1): moved twice for up/down
            count = torch.zeros(45, 4)
            for i in range(2):
                count[22 * i:22 * i + 22, [i, i + 2]] = 2.0
            count[44] = -100.0                                                         # first row: never "moved"
            self.register_buffer("change_count", count)
            vote = torch.zeros(45, 4)                                                  # (up i0, up i1, down i0, down i1)
            for i in range(2):
                vote[[22 * i + j for j in VOTE_UP], i], vote[[22 * i + j for j in VOTE_DOWN], i] = 1.0, -1.0
            vote[:, 2:] = -vote[:, :2]
            self.register_buffer("change_vote", vote)
            self.register_buffer("updown_direction", torch.cat([torch.eye(2), -torch.eye(2)]))      # (4, 2)

        # Recurrent units: EMAs (and one bias-correction unit per span), then counters. Input columns of the RNN:
        signal_width = {"traded": 2, "moved": 4, "updown": 4, "pressure": 16}
        offset, column = 0, {}
        for name in rnn_signals + ["one"] * bool(rnn_signals):
            column[name] = offset
            offset += signal_width.get(name, 1)
        ema, since = [], []                                  # (+column, -column or None, span) / (column)
        if "activity" in on:
            ema += [(column[s] + i, None, n) for n in ACTIVITY_SPANS for s, i in (("traded", 0), ("traded", 1),
                                                                                  ("moved", 0))]
        if "trade_flow" in on:
            ema += [(column["pressure"] + j, column["pressure"] + 8 + j, n) for n in FLOW_SPANS for j in range(8)]
        if "event_timing" in on:                             # up, down, moved, traded (i0)
            since = [column["updown"], column["updown"] + 2, column["moved"], column["traded"]]
        spans = sorted({n for *_, n in ema})
        units = []                                           # (input column, input weight, recurrent weight, bias)
        for plus, minus, n in ema:
            units.append((plus, 1.0 / n, 1.0 - 1.0 / n, 0.0))
            if minus is not None:
                units.append((minus, 1.0 / n, 1.0 - 1.0 / n, 0.0))
        norm_unit = {n: len(units) + i for i, n in enumerate(spans)}
        units += [(column["one"], 1.0 / n, 1.0 - 1.0 / n, 0.0) for n in spans]
        since_unit = list(range(len(units), len(units) + len(since)))
        units += [(c, -RESET, 1.0, 1.0) for c in since]
        self.rnn_signals, self.n_units = rnn_signals, len(units)
        if units:
            self.recurrence = nn.RNN(offset, len(units), nonlinearity="relu", batch_first=True)
            w_in, w_rec, b = torch.zeros(len(units), offset), torch.zeros(len(units)), torch.zeros(len(units))
            for u, (c, w, r, bias_u) in enumerate(units):
                w_in[u, c], w_rec[u], b[u] = w, r, bias_u
            with torch.no_grad():
                self.recurrence.weight_ih_l0.copy_(w_in)
                self.recurrence.weight_hh_l0.copy_(torch.diag(w_rec))
                self.recurrence.bias_ih_l0.copy_(b)
                self.recurrence.bias_hh_l0.zero_()
            self.recurrence.requires_grad_(False)
        if ema:                                              # EMA = numerator units / bias-correction unit
            numerator, denominator, u = torch.zeros(len(units), len(ema)), torch.zeros(len(units), len(ema)), 0
            for e, (plus, minus, n) in enumerate(ema):
                numerator[u, e] = 1.0
                if minus is not None:
                    numerator[u + 1, e] = -1.0
                u += 1 if minus is None else 2
                denominator[norm_unit[n], e] = 1.0
            self.register_buffer("ema_numerator", numerator)
            self.register_buffer("ema_denominator", denominator)
        if since:
            pick, last = torch.zeros(len(units), 2), torch.zeros(len(units), 1)
            pick[since_unit[2], 0] = pick[since_unit[3], 1] = 1.0                      # since move, since trade
            last[since_unit[1], 0], last[since_unit[0], 0] = 1.0, -1.0                 # since down - since up
            self.register_buffer("since_pick", pick)
            self.register_buffer("since_last", last)
        self.n_activity = 6 if "activity" in on else 0

        # State tensors (zero at the start of a sequence), with their batch dimension
        self.state_names, self.state_shapes, self.state_batch_dims = [], [], []
        for name, shape, batch_dim, used in (("inputs_votes", (4,), 0, self.use_votes),
                                             ("inputs_prices", (45,), 0, self.use_prices),
                                             ("inputs_units", (1, self.n_units), 1, bool(units))):
            if used:
                self.state_names.append(name)
                self.state_shapes.append(shape)
                self.state_batch_dims.append(batch_dim)

        names = [f"raw{j}" for j in range(self.n_raw)]
        derived = {
            "tick_hint": [f"tick_quiet_{q}" for q in QUIET_VALUES] + ["tick_unknown"],
            "activity": [f"{s}_ema{n}" for n in ACTIVITY_SPANS for s in ("traded_i0", "traded_i1", "moved_i0")],
            "imbalance": ["imbalance_i0", "imbalance_i1"],
            "trade_flow": ["traded_i0", "traded_i1"] + [f"pressure_i{i}_dv{j}{suffix}" for suffix in
                                                        ("", *(f"_ema{n}" for n in FLOW_SPANS))
                                                        for i in range(2) for j in range(4)],
            "event_timing": ["log_rows_since_move_i0", "log_rows_since_trade_i0", "last_direction_i0"],
            "cross": ["direction_i0_x_i1", "imbalance_i0_minus_i1"],
        }
        for family in self.families:
            names += derived.get(family, [])
        self.names = names
        self.n_out = len(names)

    def initial_state(self, batch: int, device=None) -> tuple[torch.Tensor, ...]:
        """Zero state tensors, one per state_names entry ((batch, k), or (1, batch, units) for the RNN)."""
        def zeros(shape, batch_dim):
            shape = list(shape)
            shape.insert(batch_dim, batch)
            return torch.zeros(shape, device=device)
        return tuple(zeros(s, d) for s, d in zip(self.state_shapes, self.state_batch_dims))

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, ...] = ()):
        on = set(self.families)
        state = dict(zip(self.state_names, state))
        new_state, out = {}, {}
        if self.lin_parts:
            lin = torch.matmul(x, self.lin_w)
            if self.has_bias:
                lin = lin + self.lin_b
            names, sizes = zip(*self.lin_parts)
            part = dict(zip(names, torch.split(lin, sizes, -1) if len(sizes) > 1 else (lin,)))
        if self.use_traded:                                  # 1 if the 4 dv are not all equal, per instrument
            traded = torch.sign(torch.matmul(part["dv_spread"].abs(), self.spread_sum))
        if self.use_votes:
            # near[i, k] = all 4 dv of instrument i within tolerance of quiet value k; votes over rows and instruments.
            # score = votes + PRIORITY over (3 values, unknown): the integer votes decide, the fractions break ties
            # toward the smaller value, and "unknown" (always 0 votes) wins only while no value has a vote.
            near = (torch.matmul(part["dv_quiet"].abs(), self.quiet_sum) < QUIET_TOLERANCE).float()
            votes = torch.cumsum(torch.matmul(near, self.vote_sum), 1) + state["inputs_votes"].unsqueeze(1)
            new_state["inputs_votes"] = votes[:, -1]
            score = votes + self.priority
            hint = (score == score.amax(-1, keepdim=True)).float()                    # one-hot over 3 values + unknown
            out["tick_hint"] = hint
        if self.use_prices:
            prices = part["prices"]                                                    # (B, T, 45), last column 1
            previous = torch.cat([state["inputs_prices"].unsqueeze(1), prices[:, :-1]], 1)
            new_state["inputs_prices"] = prices[:, -1]
            change = torch.sign(prices - previous)                                     # last column: 1 on row 0 only
            # 2 x (prices changed) - (2 x 11 - 1) is >= 1 exactly when >= 11 changed: clipped to [0, 1], 1 = moved
            moved = torch.clamp(torch.matmul(change.abs(), self.change_count) - (2 * MOVE_MIN_CHANGED - 1), 0, 1)
            if self.use_direction:                                                     # (up i0, up i1, down i0, down i1)
                updown = torch.relu(torch.sign(torch.matmul(change, self.change_vote))) * moved
        if "trade_flow" in on:          # [dv, -dv] - [q, -q], 0 while unknown (and on quiet rows, where dv == q)
            pressure = part["dv"] * torch.matmul(hint, self.known) - torch.matmul(hint, self.quiet_value)
        if self.n_units:
            signals = {"traded": lambda: traded, "moved": lambda: moved, "updown": lambda: updown,   # only those used
                       "pressure": lambda: torch.relu(pressure), "one": lambda: part["one"]}
            units, h = self.recurrence(torch.cat([signals[s]() for s in self.rnn_signals + ["one"]], -1),
                                       state["inputs_units"])
            new_state["inputs_units"] = h
            if self.n_activity or "trade_flow" in on:
                emas = torch.matmul(units, self.ema_numerator) / torch.matmul(units, self.ema_denominator)
            if "event_timing" in on:
                out["event_timing"] = torch.cat([torch.log1p(torch.matmul(units, self.since_pick)),
                                                 torch.sign(torch.matmul(units, self.since_last))], -1)
        if "activity" in on:
            out["activity"] = emas[..., :6] if "trade_flow" in on else emas
        if "imbalance" in on:
            out["imbalance"] = part["imbalance"]
        if "trade_flow" in on:
            out["trade_flow"] = torch.cat([traded, pressure[..., :8], emas[..., self.n_activity:]], -1)
        if "cross" in on:
            direction = torch.matmul(updown, self.updown_direction)                     # (B, T, 2): +1 / -1 / 0
            out["cross"] = torch.cat([direction.prod(-1, keepdim=True), part["imbalance_diff"]], -1)
        raw = x if self.n_raw == N_FEATURES else x[..., :self.n_raw]
        pieces = [raw] + [out[f] for f in self.families if f in out]
        return (torch.cat(pieces, -1) if len(pieces) > 1 else raw), tuple(new_state[n] for n in self.state_names)

    @torch.no_grad()
    def compute(self, features: np.ndarray) -> np.ndarray:
        """Model inputs (rows, n_out) for one whole sequence (rows, 112), from a zero state, on the module's device."""
        device = self.lin_w.device
        x = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))[None].to(device)
        return self(x, self.initial_state(1, device))[0][0].cpu().numpy()
