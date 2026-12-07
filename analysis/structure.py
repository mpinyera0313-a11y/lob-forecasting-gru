"""Structural questions about the targets and the metric, read-only, on samples.

    python -m analysis.structure                     # 300 sequences per view, about 10 min, < 1.5 GB
    python -m analysis.structure --n 100 --n-boot 500   # quick look

Two held-out views (a model is never scored on sequences it trained on):
- valid: gru_h128_ep6 (train folds 1-4 only, 6 epochs) on valid, masks all and scored;
- fold0: gru_h128_plusvalid_ep6 (the best single model; trained on folds 1-4 + valid) on fold 0 minus its check-ups.
plusvalid_ep6 on valid would be in-sample, so it is not used there.

a) Where the loss is. With weights w = |y| and y, p clipped to ±2, standardise y and p with the pooled weighted mean and
   std (ỹ, p̃): then 1 − r = Σ w (ỹ − p̃)² / (2 Σ w) exactly, so the loss (1 − WP) splits into per-row contributions
   that add up over any grouping of rows: |target| bucket, tick count, sequence volatility, activity, tick unit, book-
   move rows. It also splits exactly into a within-sequence part and a sequence-level part (each sequence's weighted
   mean of ỹ − p̃).
b) Pooling. Pooled WP vs the mean of per-sequence WPs; oracle per-sequence recalibrations (use the targets: ceilings,
   not tricks); causal per-sequence rescalings (past rows only), each family's parameter chosen on one half of the
   sequences and tested on the other half with a paired bootstrap over sequences (as A2 / validation.compare).
c) t0/t1. In ticks (unit = smallest nonzero |t| of the sequence, as analysis.targets): s = t0 + t1 and d = t0 − t1,
   on which rows they change (vs the rows where the i0 book prices move), the values s takes, d against the future
   change of the i0 price level (rank of the price features) at several horizons in rows and in book events, how well
   the models get s and d, and whether the tick unit can be read from the features of the first rows.
Writes reports/eda/structure.json.
"""
from __future__ import annotations

import json

import numpy as np

from analysis import common as C
from connectome.data import SequenceFile, select_indices
from connectome.evaluate import pooled_wp, sequence_moments
from utils import METRIC_CLIP
from validation.common import batched_predictor, onnx_session
from validation.compare import fold0_rest_indices, paired_bootstrap

RUNS = C.ROOT / "training" / "runs"
VIEWS = {"valid": ("valid", RUNS / "gru_h128_ep6_20261027_175359"),
         "fold0": ("train", RUNS / "gru_h128_plusvalid_ep6_20261028_224205")}
PRICE, DV0 = slice(0, 22), 48                       # i0 book prices; i0 dv slot 0 (the "quiet" value, analysis.trades)
QUIET_UNIT = {0.038: 0.4685, 0.076: 0.1254, 0.0253: None}   # analysis.trades: 0.0253 is 0.6569 or 0.2413
ABS_EDGES = [0, 1e-9, 0.5, 1.0, 1.5, 2.0 - 1e-9, np.inf]
ABS_LABELS = ["0 (no weight)", "(0, 0.5]", "(0.5, 1]", "(1, 1.5]", "(1.5, 2)", ">= 2 (clipped)"]
UNITS = np.array([0.1254, 0.2413, 0.4685, 0.6569])
ROW_H, EVENT_K = [1, 10, 50, 100, 300, 1000], [1, 2, 5, 10, 20, 50, 100]
FAMILIES = {                                        # causal rescalings: name -> parameter grid
    "rms_power": [-1.0, -0.5, -0.25, 0.25, 0.5],    # p * rms_t(p)^a, rms over the sequence's rows so far
    "demean": [-0.5, 0.5, 1.0],                     # p - l * mean_t(p): l > 0 removes, l < 0 amplifies the level
    "activity_power": [-0.5, -0.25, 0.25, 0.5],     # p * act_t^b, act_t = share of rows so far with an i0 book move
    "quiet_unit_power": [0.5, 1.0],                 # p * unit_guess^g, unit guessed from the warm-up's quiet dv value
    # the targets only change on i0 book-move rows (part c), so between moves they are constant: within each stretch
    # since the last move, hold the prediction made at the move, or average the stretch's predictions so far (mix: half)
    "segment": ["hold", "mean", "mix"],
}
ORACLES = ["affine", "scale", "level", "unit_power_0.5", "unit_power_1"]


def cum_mean(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x, 0) / np.arange(1, len(x) + 1).reshape(-1, *[1] * (x.ndim - 1))


def unit_guess(quiet: float) -> float:
    key = min(QUIET_UNIT, key=lambda q: abs(q - quiet))
    return QUIET_UNIT[key] or (0.6569 * 155 + 0.2413 * 67) / 222    # the ambiguous value: its average unit


def variants(p: np.ndarray, y: np.ndarray, need: np.ndarray, moves: np.ndarray, unit: float, quiet: float) -> dict:
    """Every rescaled prediction of one sequence (rows, 2); oracles use the sequence's own targets."""
    out = {"base": p}
    rms = np.sqrt(cum_mean(p.astype(np.float64) ** 2)) + 1e-6
    mean = cum_mean(p.astype(np.float64))
    act = ((np.cumsum(moves) + 1) / (np.arange(len(moves)) + 2))[:, None]
    for a in FAMILIES["rms_power"]:
        out[f"rms_power_{a}"] = p * rms ** a
    for lam in FAMILIES["demean"]:
        out[f"demean_{lam}"] = p - lam * mean
    for b in FAMILIES["activity_power"]:
        out[f"activity_power_{b}"] = p * act ** b
    for g in FAMILIES["quiet_unit_power"]:
        out[f"quiet_unit_power_{g}"] = p * unit_guess(quiet) ** g
    start = np.maximum.accumulate(np.where(moves, np.arange(len(moves)), 0))     # first row of each stretch
    cs = np.vstack([np.zeros((1, p.shape[1])), np.cumsum(p, 0)])
    seg_mean = (cs[1:] - cs[start]) / (np.arange(len(p)) - start + 1)[:, None]
    out["segment_hold"], out["segment_mean"] = p[start], seg_mean
    out["segment_mix"] = (p + seg_mean) / 2
    # oracles: weighted LS of y on p within the sequence (clipped, w = |y|), as the metric weighs rows
    yc, pc = np.clip(y[need], -METRIC_CLIP, METRIC_CLIP), np.clip(p[need], -METRIC_CLIP, METRIC_CLIP)
    w = np.abs(yc) + 1e-12
    pm, ym = (w * pc).sum(0) / w.sum(0), (w * yc).sum(0) / w.sum(0)
    slope = (w * (pc - pm) * (yc - ym)).sum(0) / np.maximum((w * (pc - pm) ** 2).sum(0), 1e-12)
    out["oracle_affine"] = ym + slope * (p - pm)
    out["oracle_scale"] = p * (w * pc * yc).sum(0) / np.maximum((w * pc * pc).sum(0), 1e-12)
    out["oracle_level"] = p + (ym - pm)
    out["oracle_unit_power_0.5"] = p * unit ** 0.5
    out["oracle_unit_power_1"] = p * unit
    return out


def level_series(prices: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """A price-level proxy: each price feature's rank among its distinct values in the sequence, oriented to move with
    feature 0 on book-move rows, averaged over the 22 features."""
    ranks = np.stack([np.unique(prices[:, j], return_inverse=True)[1] for j in range(prices.shape[1])], 1).astype(float)
    d = np.diff(prices, axis=0)[moves[1:]]
    sign = np.sign((d * d[:, [0]]).sum(0)) if len(d) else np.ones(prices.shape[1])
    return (ranks * np.where(sign == 0, 1, sign)).mean(1)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def sequence_t0t1(seq, p: np.ndarray, moves: np.ndarray) -> dict:
    """Part c) for one sequence."""
    y, need = seq.targets.astype(np.float64), seq.need
    unit = float(np.abs(y[y != 0]).min())
    s, d = np.round((y[:, 0] + y[:, 1]) / unit), np.round((y[:, 0] - y[:, 1]) / unit)
    ch = {k: np.r_[False, np.diff(v) != 0] for k, v in {"t0": y[:, 0], "t1": y[:, 1], "s": s, "d": d}.items()}
    level = level_series(seq.features[:, PRICE].astype(np.float64), moves)
    ev = np.flatnonzero(moves)
    out = {"unit": unit, "move_rate": float(moves.mean()),
           "changes_at_move_rows": {k: float(moves[c].mean()) if c.any() else np.nan for k, c in ch.items()},
           "move_rows_with_target_change": float((ch["t0"] | ch["t1"])[moves].mean()) if moves.any() else np.nan,
           "s_values": np.unique(s, return_counts=True),
           "d_vs_future_level_rows": {h: corr(d[:-h], level[h:] - level[:-h]) for h in ROW_H},
           "d_vs_future_level_events": {k: corr(d[ev][:-k], level[ev][k:] - level[ev][:-k]) if len(ev) > k else np.nan
                                        for k in EVENT_K},
           "model_s": corr((p[need, 0] + p[need, 1]), (y[need, 0] + y[need, 1])),
           "model_d": corr((p[need, 0] - p[need, 1]), (y[need, 0] - y[need, 1])),
           "quiet": float(np.round(np.median(seq.features[:99, DV0]), 4)),
           "pred_rms": float(np.sqrt((p[need] ** 2).mean()))}
    for k in (99, 1000, 20000):                     # tick-unit candidates from the first k rows (causal at row k)
        f = seq.features[:k]
        out[f"cand_{k}"] = {"distinct_price0": len(np.unique(f[:, 0])), "move_rate": float(moves[:k].mean()),
                            "distinct_dp0": len(np.unique(f[:, 44])), "distinct_dv0": len(np.unique(f[:, DV0]))}
    return out


def collect(view: str, n: int, seed: int, quiet: bool) -> dict:
    split, run = VIEWS[view]
    file = SequenceFile(split)
    if view == "fold0":
        pool = fold0_rest_indices([run], None)["train"]
        indices = np.sort(np.random.default_rng(seed).choice(pool, size=min(n, len(pool)), replace=False))
    else:
        indices = select_indices(len(file), n, seed=seed)
    predict = batched_predictor(onnx_session(run / "model.onnx"))
    masks = ["all", "scored"] if file.has_scored else ["all"]
    rows = {k: [] for k in ("y", "p", "seq", "scored", "move")}
    per_seq, sums = [], {m: {} for m in masks}
    for i, seq in enumerate(C.stream(split, indices, quiet, label=f"{view} ({run.name})")):
        p = predict(seq.features[None])[0].astype(np.float64)
        moves = np.r_[False, (np.diff(seq.features[:, PRICE], axis=0) != 0).any(1)]
        info = sequence_t0t1(seq, p, moves)
        y = seq.targets.astype(np.float64)
        info["std"] = float(y[seq.need].std(0).mean())
        per_seq.append(info)
        for name, v in variants(p, y, seq.need, moves, info["unit"], info["quiet"]).items():
            for m in masks:
                mask = seq.need & seq.scored if m == "scored" else seq.need
                sums[m].setdefault(name, []).append(sequence_moments(seq.targets, v, mask))
        rows["y"].append(seq.targets[seq.need]); rows["p"].append(p[seq.need].astype(np.float32))
        rows["seq"].append(np.full(seq.need.sum(), i, np.int32)); rows["move"].append(moves[seq.need])
        rows["scored"].append(seq.scored[seq.need] if file.has_scored else np.zeros(seq.need.sum(), bool))
    return {"indices": indices, "run": run.name, "rows": {k: np.concatenate(v) for k, v in rows.items()},
            "per_seq": per_seq, "sums": {m: {k: np.array(v) for k, v in s.items()} for m, s in sums.items()}}


# ---------------------------------------------------------------- a) where the loss is

def loss_parts(y: np.ndarray, p: np.ndarray, seq: np.ndarray, groups: dict[str, np.ndarray]) -> dict:
    """1 − WP split into row contributions, summed per group (labels per row); mean over the two targets."""
    yc, pc = np.clip(y.astype(np.float64), -METRIC_CLIP, METRIC_CLIP), np.clip(p.astype(np.float64), -METRIC_CLIP, METRIC_CLIP)
    w = np.abs(yc)
    contrib, wp = np.zeros(len(y)), []
    within, level = 0.0, 0.0
    for k in range(2):
        W = w[:, k].sum()
        my, mp = (w[:, k] * yc[:, k]).sum() / W, (w[:, k] * pc[:, k]).sum() / W
        sy = np.sqrt((w[:, k] * (yc[:, k] - my) ** 2).sum() / W)
        sp = np.sqrt((w[:, k] * (pc[:, k] - mp) ** 2).sum() / W)
        e = (yc[:, k] - my) / sy - (pc[:, k] - mp) / sp
        c = w[:, k] * e ** 2 / (2 * W)
        contrib += c / 2
        wp.append(1 - c.sum())
        ws = np.bincount(seq, w[:, k]); es = np.bincount(seq, w[:, k] * e) / np.maximum(ws, 1e-12)
        lv = (ws * es ** 2).sum() / (2 * W)
        level += lv / 2
        within += (c.sum() - lv) / 2
    total = contrib.sum()
    out = {"wp": float(np.mean(wp)), "loss": float(total), "check_loss_equals_1_minus_wp": float(total - (1 - np.mean(wp))),
           "within_sequence": float(within), "sequence_level": float(level), "groups": {}}
    wt = w.mean(1)
    for name, labels in groups.items():
        table = []
        for g in [g for g in dict.fromkeys(labels.tolist())]:
            m = labels == g
            r = [C.wcorr(pc[m, k], yc[m, k], w[m, k]) for k in range(2)] if wt[m].sum() > 0 else [np.nan, np.nan]
            table.append({"group": g, "rows": float(m.mean()), "weight": float(wt[m].sum() / wt.sum()),
                          "loss": float(contrib[m].sum()), "loss_share": float(contrib[m].sum() / total),
                          "wp_inside": float(np.nanmean(r))})
        out["groups"][name] = sorted(table, key=lambda r: str(r["group"]))
    return out


def quintile_labels(values: np.ndarray, seq: np.ndarray, name: str) -> np.ndarray:
    edges = np.quantile(values, [0.2, 0.4, 0.6, 0.8])
    q = np.searchsorted(edges, values)
    return np.array([f"{name} Q{i + 1}" for i in range(5)])[q][seq]


def part_a(data: dict) -> dict:
    r, ps = data["rows"], data["per_seq"]
    y, p, seq = r["y"], r["p"], r["seq"]
    absy = np.abs(np.clip(y, -METRIC_CLIP, METRIC_CLIP)).mean(1)
    ticks = np.round(np.abs(y).max(1) / np.array([s["unit"] for s in ps])[seq]).astype(int)
    groups = {
        "abs_target": np.array(ABS_LABELS)[np.searchsorted(ABS_EDGES, absy, side="left").clip(1, len(ABS_LABELS)) - 1],
        "ticks_max_abs": np.where(ticks >= 6, "6+", ticks.astype(str)),
        "volatility_target_std": quintile_labels(np.array([s["std"] for s in ps]), seq, "std"),
        "activity_move_rate": quintile_labels(np.array([s["move_rate"] for s in ps]), seq, "act"),
        "tick_unit": np.array([f"unit {UNITS[np.abs(UNITS - s['unit']).argmin()]:.4f}" for s in ps])[seq],
        "book_move_row": np.where(r["move"], "i0 book moves", "no move"),
    }
    out = {"all": loss_parts(y, p, seq, groups)}
    if r["scored"].any():
        m = r["scored"]
        out["scored"] = loss_parts(y[m], p[m], seq[m], {k: v[m] for k, v in groups.items()})
    return out


# ---------------------------------------------------------------- b) pooling

def per_sequence_wp(sums: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return pooled_wp(sums)                      # (sequences,) one WP per sequence


def part_b(data: dict, n_boot: int, seed: int) -> dict:
    out = {}
    for m, sums in data["sums"].items():
        base = sums["base"]
        per = per_sequence_wp(base)
        res = {"pooled_wp": float(pooled_wp(base.sum(0))),
               "mean_per_sequence_wp": float(np.nanmean(per)),
               "weight_weighted_per_sequence_wp": float(np.nansum(per * base[:, :, 0].sum(1)) /
                                                        base[:, :, 0].sum(1)[np.isfinite(per)].sum()),
               "oracles": {}, "grid": {}, "half_tests": {}}
        for o in ORACLES:
            res["oracles"][o] = paired_bootstrap(sums[f"oracle_{o}"], base, n_boot, seed)
        for name in sums:
            if name != "base" and not name.startswith("oracle"):
                res["grid"][name] = float(pooled_wp(sums[name].sum(0)) - res["pooled_wp"])
        halves = np.random.default_rng(seed).permutation(len(base)) % 2 == 0
        for family, grid in FAMILIES.items():
            tests = []
            for pick, test in ((halves, ~halves), (~halves, halves)):
                gains = {g: pooled_wp(sums[f"{family}_{g}"][pick].sum(0)) - pooled_wp(base[pick].sum(0)) for g in grid}
                best = max(gains, key=gains.get)
                tests.append({"chosen": best, "gain_on_choice_half": float(gains[best]),
                              **paired_bootstrap(sums[f"{family}_{best}"][test], base[test], n_boot, seed)})
            res["half_tests"][family] = tests
        out[m] = res
    return out


# ---------------------------------------------------------------- c) t0 / t1

def median_of(per: list[dict], key: str) -> dict:
    keys = per[0][key].keys()
    return {str(k): float(np.nanmedian([p[key][k] for p in per])) for k in keys}


def tick_recovery(per: list[dict], seed: int) -> dict:
    """Unit from the quiet value; for the ambiguous quiet value, one threshold on one candidate (chosen on half the
    sequences, tested on the other half), per number of rows seen."""
    unit = np.array([UNITS[np.abs(UNITS - p["unit"]).argmin()] for p in per])
    quiet = np.array([min(QUIET_UNIT, key=lambda q: abs(q - p["quiet"])) for p in per])
    out = {"quiet_value_counts": {str(q): int((quiet == q).sum()) for q in QUIET_UNIT},
           "quiet_rule_correct_where_unambiguous": float(np.mean([QUIET_UNIT[q] is None or np.isclose(QUIET_UNIT[q], u)
                                                                  for q, u in zip(quiet, unit)])),
           "units_in_ambiguous_group": {f"{u:.4f}": int(((quiet == 0.0253) & (unit == u)).sum()) for u in UNITS},
           "by_rows_seen": {}}
    amb = quiet == 0.0253
    halves = np.random.default_rng(seed).permutation(len(per)) % 2 == 0
    for k in (99, 1000, 20000):
        best = None
        for cand in per[0][f"cand_{k}"]:
            x = np.array([p[f"cand_{k}"][cand] for p in per], float)
            acc_test = []
            for fit, test in ((halves & amb, ~halves & amb), (~halves & amb, halves & amb)):
                big = unit[fit] > 0.4                   # 0.6569 vs 0.2413
                thresholds = np.unique(x[fit])
                scores = [max(((x[fit] > t) == big).mean(), ((x[fit] <= t) == big).mean()) for t in thresholds]
                t = thresholds[int(np.argmax(scores))]
                above_big = ((x[fit] > t) == big).mean() >= ((x[fit] <= t) == big).mean()
                acc_test.append((((x[test] > t) == above_big) == (unit[test] > 0.4)).mean())
            acc = float(np.mean(acc_test))
            if best is None or acc > best["accuracy_in_ambiguous_group"]:
                best = {"candidate": cand, "accuracy_in_ambiguous_group": acc}
        overall = (np.sum(~amb) * out["quiet_rule_correct_where_unambiguous"] + amb.sum() * best["accuracy_in_ambiguous_group"]) / len(per)
        out["by_rows_seen"][str(k)] = {**best, "overall_unit_accuracy": float(overall)}
    rms = np.array([p["pred_rms"] for p in per])
    out["model_prediction_rms_vs_unit_corr"] = corr(rms, unit)
    out["target_std_vs_unit_corr"] = corr(np.array([p["std"] for p in per]), unit)
    return out


def part_c(views: dict, seed: int) -> dict:
    per = [p for v in views.values() for p in v["per_seq"]]
    total = {}
    for p in per:
        for v, c in zip(*p["s_values"]):
            total[int(v)] = total.get(int(v), 0) + int(c)
    n = sum(total.values())
    return {
        "sequences": len(per),
        "move_rate_median": float(np.median([p["move_rate"] for p in per])),
        "share_of_changes_on_book_move_rows_median": median_of(per, "changes_at_move_rows"),
        "share_of_changes_on_book_move_rows_min": {k: float(np.nanmin([p["changes_at_move_rows"][k] for p in per]))
                                                   for k in per[0]["changes_at_move_rows"]},
        "book_move_rows_where_a_target_changes_median": float(np.nanmedian([p["move_rows_with_target_change"] for p in per])),
        "s_ticks_share": {str(v): c / n for v, c in sorted(total.items()) if c / n >= 1e-4},
        "d_vs_future_level_rows_median_corr": median_of(per, "d_vs_future_level_rows"),
        "d_vs_future_level_events_median_corr": median_of(per, "d_vs_future_level_events"),
        "d_vs_future_level_abs_corr_median": {
            "rows": {str(h): float(np.nanmedian([abs(p["d_vs_future_level_rows"][h]) for p in per])) for h in ROW_H},
            "events": {str(k): float(np.nanmedian([abs(p["d_vs_future_level_events"][k]) for p in per])) for k in EVENT_K}},
        "model_corr_s_median": {v: float(np.nanmedian([p["model_s"] for p in views[v]["per_seq"]])) for v in views},
        "model_corr_d_median": {v: float(np.nanmedian([p["model_d"] for p in views[v]["per_seq"]])) for v in views},
        "tick_unit": tick_recovery(per, seed),
    }


def main() -> None:
    parser = C.base_parser(__doc__)
    parser.add_argument("--n", type=int, default=300, help="sequences per view")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    views = {v: collect(v, args.n, args.seed, args.quiet) for v in VIEWS}
    result = {"provenance": C.provenance(args, {v: d["indices"] for v, d in views.items()}),
              "models": {v: d["run"] for v, d in views.items()},
              "a_loss": {v: part_a(d) for v, d in views.items()},
              "b_pooling": {v: part_b(d, args.n_boot, args.seed) for v, d in views.items()},
              "c_t0_t1": part_c(views, args.seed)}
    result["provenance"]["note"] = ("valid view: gru_h128_ep6 (never saw valid); fold0 view: plusvalid_ep6 on fold 0 "
                                    "minus its check-ups (never seen)")
    C.write_json("structure", result)
    print(json.dumps({v: {"wp": result["a_loss"][v]["all"]["wp"],
                          "within": result["a_loss"][v]["all"]["within_sequence"],
                          "level": result["a_loss"][v]["all"]["sequence_level"]} for v in views}, indent=1))


if __name__ == "__main__":
    main()
