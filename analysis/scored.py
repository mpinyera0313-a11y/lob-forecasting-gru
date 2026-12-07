"""Scored rows (is_scored, valid only): how many, how clumped, where, and what distinguishes them.

    python -m analysis.scored                        # 200 valid sequences (+ scored share on all valid)
    python -m analysis.scored --n-valid 1000

The scored share per sequence is also computed on every valid sequence from valid_mask.parquet (mask column
only, one row group at a time). Candidates that use targets are not observable at prediction time; they are
listed to understand the selection, not as features.
Writes reports/eda/scored.json and reports/eda/figures/scored_*.png.
"""
from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq

from analysis import common as C
from connectome.data import DATA_DIR
from utils import WARMUP

EVENT = 100             # rows before/after the start of a scored run
MAX_TICKS = 6
POS_BIN = 500


def candidates(seq) -> dict[str, np.ndarray]:
    """Per-row candidate explanations of is_scored (all rows; the caller restricts to required rows)."""
    x, t = seq.features.astype(np.float64), seq.targets.astype(np.float64)
    dx = np.vstack([np.zeros((1, x.shape[1])), np.diff(x, axis=0)])
    changed = dx != 0
    unit = np.abs(t[seq.need][t[seq.need] != 0]).min()
    ticks = np.abs(np.round(t / unit))
    dt0 = np.r_[0, np.abs(np.diff(t[:, 0]))]
    i0_price_move = np.abs(dx[:, 0:22]).mean(1)
    i0_book = changed[:, 0:44].any(1).astype(float)
    i0_trade = changed[:, 44:52].any(1).astype(float)
    i1_trade = changed[:, 96:104].any(1).astype(float)
    return {
        # uses targets (not observable)
        "abs_t0_ticks": ticks[:, 0], "abs_t1_ticks": ticks[:, 1], "max_abs_t_ticks": ticks.max(1),
        "t0": t[:, 0], "t1": t[:, 1], "t0_plus_t1": t.sum(1),
        "t0_changed_now": (dt0 > 0).astype(float),
        "t0_changes_within_next_20": C.trailing_mean((dt0 > 0).astype(float)[::-1], 20)[::-1],
        "t0_changed_within_last_20": C.trailing_mean((dt0 > 0).astype(float), 20),
        # observable from features (causal)
        "i0_price_moved_now": (i0_price_move > 0).astype(float),
        "i0_price_move_past100": C.trailing_mean(i0_price_move, 100),
        "i0_price_move_past10": C.trailing_mean(i0_price_move, 10),
        "i0_book_changed_now": i0_book, "i0_book_activity_past100": C.trailing_mean(i0_book, 100),
        "i0_trade_now": i0_trade, "i0_trade_past10": C.trailing_mean(i0_trade, 10),
        "i0_trade_past100": C.trailing_mean(i0_trade, 100),
        "i1_trade_past100": C.trailing_mean(i1_trade, 100),
        "n_features_changed_now": changed.sum(1).astype(float),
        "step": np.arange(len(x), dtype=float),
    }


def full_valid_shares() -> np.ndarray:
    """Scored share of required rows for every valid sequence, from the small standalone mask file."""
    pf = pq.ParquetFile(DATA_DIR / "valid_mask.parquet")
    has_step = "step_in_seq" in pf.schema_arrow.names
    shares = []
    for g in range(pf.num_row_groups):
        tab = pf.read_row_group(g, columns=["is_scored", "step_in_seq"] if has_step else ["is_scored"],
                                use_threads=False)
        step = tab["step_in_seq"].to_numpy() if has_step else np.arange(tab.num_rows)
        shares.append(tab["is_scored"].to_numpy().astype(bool)[step >= WARMUP].mean())
    return np.array(shares)


def main() -> None:
    parser = C.base_parser(__doc__)
    parser.set_defaults(n_train=0)
    args = parser.parse_args()
    idx = C.sample_indices("valid", args.n_valid, args.seed)
    n_pos = int(np.ceil(20000 / POS_BIN))
    acc = {
        "run_len": np.zeros(201), "gap_len": [], "pos_scored": np.zeros(n_pos), "pos_rows": np.zeros(n_pos),
        "tick_scored": np.zeros((2, MAX_TICKS + 1)), "tick_rows": np.zeros((2, MAX_TICKS + 1)),
        "event_sum": {}, "event_n": 0,
    }
    per = {k: [] for k in ("share", "n_runs", "mean_run", "outside_need", "weight_share_t0", "weight_share_t1")}
    auc, means_s, means_u = {}, {}, {}
    for seq in C.stream("valid", idx, args.quiet, label="scored/valid"):
        need, sc = seq.need, seq.scored & seq.need
        per["outside_need"].append(int((seq.scored & ~seq.need).sum()))
        per["share"].append(sc[need].mean())
        starts, lengths = C.runs(sc)
        per["n_runs"].append(len(starts))
        per["mean_run"].append(lengths.mean() if len(lengths) else np.nan)
        acc["run_len"] += np.bincount(np.minimum(lengths, 200), minlength=201)
        acc["gap_len"].extend((starts[1:] - (starts[:-1] + lengths[:-1])).tolist())
        rows = np.flatnonzero(need)
        acc["pos_rows"] += np.bincount(rows // POS_BIN, minlength=n_pos)
        acc["pos_scored"] += np.bincount(np.flatnonzero(sc) // POS_BIN, minlength=n_pos)
        _, w = C.metric_weights(seq.targets[need])
        per["weight_share_t0"].append(w[sc[need], 0].sum() / w[:, 0].sum())
        per["weight_share_t1"].append(w[sc[need], 1].sum() / w[:, 1].sum())
        cand = candidates(seq)
        for s, name in enumerate(("abs_t0_ticks", "abs_t1_ticks")):
            k = np.minimum(cand[name][need], MAX_TICKS).astype(int)
            acc["tick_rows"][s] += np.bincount(k, minlength=MAX_TICKS + 1)
            acc["tick_scored"][s] += np.bincount(k[sc[need]], minlength=MAX_TICKS + 1)
        for name, v in cand.items():
            vn, sn = v[need], sc[need]
            auc.setdefault(name, []).append(C.auc(vn, sn))
            means_s.setdefault(name, []).append(vn[sn].mean() if sn.any() else np.nan)
            means_u.setdefault(name, []).append(vn[~sn].mean())
        # event study around starts of scored runs (only starts with a full window inside required rows)
        ok = starts[(starts - EVENT >= WARMUP) & (starts + EVENT < len(sc))]
        if len(ok):
            win = ok[:, None] + np.arange(-EVENT, EVENT + 1)
            series = {"is_scored": sc.astype(float), **{k: cand[k] for k in (
                "abs_t0_ticks", "abs_t1_ticks", "t0_changed_now", "i0_price_moved_now", "i0_trade_now",
                "i0_book_changed_now", "n_features_changed_now")}}
            for k, v in series.items():
                acc["event_sum"][k] = acc["event_sum"].get(k, 0) + v[win].sum(0)
            acc["event_n"] += len(ok)
    per = {k: np.array(v) for k, v in per.items()}

    # simple rules: flag rows by a threshold on one candidate, chosen so the flagged share matches the scored share
    full = full_valid_shares()
    auc_med = {k: float(np.nanmedian(v)) for k, v in auc.items()}
    ranking = sorted(auc_med.items(), key=lambda kv: -abs(kv[1] - 0.5))
    rules = rule_checks(idx, args.quiet)
    gaps = np.array(acc["gap_len"])
    run_counts = acc["run_len"]
    out = {
        "provenance": C.provenance(args, {"valid": idx}),
        "scored_share": {
            "sample": C.describe(per["share"]),
            "all_valid_sequences_from_valid_mask": C.describe(full),
            "all_valid_pooled": float(full.mean()),
            "share_sequences_with_no_scored_rows_all_valid": float((full == 0).mean()),
            "scored_rows_outside_required_rows": int(per["outside_need"].sum()),
        },
        "runs": {
            "runs_per_sequence": C.describe(per["n_runs"]),
            "run_length_share_of_runs": {str(k): run_counts[k] / run_counts.sum() for k in (1, 2, 3, 5, 10, 20, 50)},
            "run_length_mean": float((np.arange(201) * run_counts).sum() / run_counts.sum()),
            "run_length_share_ge_50": float(run_counts[50:].sum() / run_counts.sum()),
            "share_scored_rows_in_runs_ge_10": float((np.arange(201) * run_counts)[10:].sum()
                                                     / (np.arange(201) * run_counts).sum()),
            "gap_length": C.describe(gaps),
        },
        "position": {"bin_rows": POS_BIN, "scored_rate_by_bin": acc["pos_scored"] / np.maximum(acc["pos_rows"], 1)},
        "metric_weight_share_on_scored_rows": {"t0": C.describe(per["weight_share_t0"]),
                                               "t1": C.describe(per["weight_share_t1"])},
        "scored_rate_by_abs_target_ticks": {
            name: {f"{k}{'+' if k == MAX_TICKS else ''}": acc["tick_scored"][s, k] / max(acc["tick_rows"][s, k], 1)
                   for k in range(MAX_TICKS + 1)} for s, name in enumerate(("t0", "t1"))},
        "rows_by_abs_target_ticks": {name: acc["tick_rows"][s] for s, name in enumerate(("t0", "t1"))},
        "candidates_auc_median_over_sequences": dict(ranking),
        "candidates_mean_scored_vs_unscored_median": {
            k: {"scored": float(np.nanmedian(means_s[k])), "unscored": float(np.nanmedian(means_u[k]))} for k in auc},
        "event_study_around_run_starts": {"runs": acc["event_n"], "offsets": [-EVENT, EVENT],
                                          "mean": {k: v / max(acc["event_n"], 1) for k, v in acc["event_sum"].items()}},
        "rules": rules,
    }
    figures(out, per, full, acc)
    C.write_json("scored", out)


def rule_checks(idx, quiet: bool) -> dict:
    """Precision/recall of simple rules against is_scored, pooled over the sample (a second streamed pass)."""
    names = ["abs_t0_ticks", "max_abs_t_ticks", "t0_changes_within_next_20", "t0_changed_within_last_20",
             "i0_trade_past10", "i0_price_move_past10", "n_features_changed_now"]
    tp, fp, fn = ({k: 0 for k in names} for _ in range(3))
    thresholds = {k: [] for k in names}
    for seq in C.stream("valid", idx, quiet, label="scored/rules"):
        need, sc = seq.need, (seq.scored & seq.need)[seq.need]
        cand = candidates(seq)
        share = sc.mean()
        for k in names:
            v = cand[k][need]
            thr = np.quantile(v, 1 - share) if share > 0 else np.inf
            flag = v >= thr if thr > v.min() else v > thr
            thresholds[k].append(thr)
            tp[k] += int((flag & sc).sum())
            fp[k] += int((flag & ~sc).sum())
            fn[k] += int((~flag & sc).sum())
    out = {"definition": "per sequence, flag rows with candidate >= its (1 - scored share) quantile; "
                         "pooled precision/recall/F1 against is_scored on required rows"}
    for k in names:
        p = tp[k] / max(tp[k] + fp[k], 1)
        r = tp[k] / max(tp[k] + fn[k], 1)
        out[k] = {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-12),
                  "threshold_median": float(np.median(thresholds[k]))}
    return out


def figures(out, per, full, acc) -> None:
    plt = C.plt()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    ax = axes[0]
    ax.hist(full * 100, bins=40, color=C.VALID, alpha=0.9, edgecolor=C.SURFACE, linewidth=0.5)
    ax.set_title(f"scored share per sequence (all valid, n={len(full)})")
    ax.set_xlabel("% of required rows scored")
    ax.set_ylabel("sequences")
    ax = axes[1]
    rc = acc["run_len"][1:]
    ax.plot(np.arange(1, 201)[rc > 0], (rc / rc.sum())[rc > 0], "o", ms=3, color=C.VALID)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(f"length of scored runs (n={len(per['share'])} seq)")
    ax.set_xlabel("run length (rows, log; 200 = 200+)")
    ax.set_ylabel("share of runs (log)")
    ax = axes[2]
    rate = out["position"]["scored_rate_by_bin"]
    ax.step(np.arange(len(rate)) * POS_BIN, np.asarray(rate) * 100, where="post", color=C.VALID, lw=1.5)
    ax.set_ylim(bottom=0)
    ax.set_title("scored rate by position in sequence")
    ax.set_xlabel("step in sequence")
    ax.set_ylabel("% of rows scored")
    C.save_figure(fig, "scored_share_runs_position")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    ax = axes[0]
    ks = np.arange(MAX_TICKS + 1)
    for s, (name, marker) in enumerate((("t0", "o"), ("t1", "s"))):
        rates = [out["scored_rate_by_abs_target_ticks"][name][k] * 100 for k in out["scored_rate_by_abs_target_ticks"][name]]
        ax.plot(ks, rates, marker=marker, ms=5, lw=1.5, color=C.VALID if s == 0 else C.MUTED, label=f"|{name}|")
    ax.set_xticks(ks, [str(k) for k in ks[:-1]] + [f"{MAX_TICKS}+"])
    ax.set_xlabel("|target| in ticks")
    ax.set_ylabel("% of rows scored")
    ax.set_title("scored rate by target size")
    ax.legend(fontsize=7)
    ax = axes[1]
    auc = out["candidates_auc_median_over_sequences"]
    names = list(auc)[:12][::-1]
    ax.barh(range(len(names)), [auc[k] - 0.5 for k in names], left=0.5, color=C.VALID, height=0.7)
    ax.axvline(0.5, color=C.AXIS, lw=0.8)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("AUC for is_scored (median over seq)")
    ax.set_title("which row properties separate scored rows")
    ax = axes[2]
    ev = out["event_study_around_run_starts"]["mean"]
    offs = np.arange(-EVENT, EVENT + 1)
    ax.plot(offs, ev["is_scored"], color=C.VALID, lw=1.5, label="is_scored")
    ax.plot(offs, ev["t0_changed_now"], color="#1baf7a", lw=1.5, label="t0 changes")
    ax.plot(offs, ev["i0_price_moved_now"], color=C.MUTED, lw=1.5, label="i0 price moves")
    ax.axvline(0, color=C.AXIS, lw=0.8)
    ax.set_xlabel("rows relative to start of a scored run")
    ax.set_ylabel("share of runs")
    ax.set_title(f"around run starts (n={out['event_study_around_run_starts']['runs']} runs)")
    ax.legend(fontsize=7)
    C.save_figure(fig, "scored_what_is_selected")


if __name__ == "__main__":
    main()
