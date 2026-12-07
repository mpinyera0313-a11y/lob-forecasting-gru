"""Trade features dp0-dp3 / dv0-dv3 of i0 and i1: co-changes, the "quiet" value, bursts, slot structure, signal.

    python -m analysis.trades                        # 200 train (folds 1-4) + 200 valid
    python -m analysis.trades --n-train 50 --n-valid 50

Reads only the trade, book-price and target columns of each row group. Each feature has its own quantile
transform, so a raw value copied between slots would not show up as an equal transformed value: slot
relationships are tested with rank (Spearman) correlation, not equality.
"quiet" = all 4 dv columns at their own modal value in that sequence; "active" = not quiet.
Writes reports/eda/trades.json and reports/eda/figures/trades_slot_rank_corr.png.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from analysis import common as C
from connectome.data import SequenceFile
from utils import TARGET_COLUMNS, WARMUP

INSTRUMENTS = ("i0", "i1")
SLOTS = [f"dp{j}" for j in range(4)] + [f"dv{j}" for j in range(4)]
SIGNAL = ["traded_now", "trade_rate_past100", "trade_rate_past1000"]


def read(file: SequenceFile, index: int) -> dict[str, np.ndarray]:
    cols = [f"{i}_{g}{j}" for i in INSTRUMENTS for g, n in (("p", 22), ("dp", 4), ("dv", 4)) for j in range(n)]
    table = file.parquet.read_row_group(index, columns=cols + list(TARGET_COLUMNS), use_threads=False)
    out = {"targets": np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float64)}
    for i in INSTRUMENTS:
        for g, n in (("p", 22), ("dp", 4), ("dv", 4)):
            out[f"{i}_{g}"] = np.column_stack([table[f"{i}_{g}{j}"].to_numpy() for j in range(n)]).astype(np.float64)
    if "is_scored" in file.parquet.schema_arrow.names:
        out["scored"] = file.parquet.read_row_group(index, columns=["is_scored"])["is_scored"].to_numpy().astype(bool)
    return out


def modes(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Modal value and its share, per column."""
    vals, shares = [], []
    for j in range(x.shape[1]):
        v, c = np.unique(x[:, j], return_counts=True)
        vals.append(v[np.argmax(c)])
        shares.append(c.max() / len(x))
    return np.array(vals), np.array(shares)


def spearman(x: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.corrcoef(np.apply_along_axis(rankdata, 0, x).T)


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 30 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def instrument_stats(d: dict, i: str) -> dict:
    P, DP, DV = d[f"{i}_p"], d[f"{i}_dp"], d[f"{i}_dv"]
    price_chg = (np.diff(P, axis=0) != 0).any(1)
    dpc, dvc = np.diff(DP, axis=0) != 0, np.diff(DV, axis=0) != 0
    dp_any, dv_any = dpc.any(1), dvc.any(1)
    q, q_share = modes(DV)
    at_q = DV == q
    quiet = at_q.all(1)
    active = ~quiet
    starts, lengths = C.runs(active)
    dq, _ = modes(DP)
    o = {
        "dv_all4_change_given_any": dvc.all(1).sum() / max(dv_any.sum(), 1),
        "dp_all4_change_given_any": dpc.all(1).sum() / max(dp_any.sum(), 1),
        "dv_change_rate": dv_any.mean(), "dp_change_rate": dp_any.mean(), "price_change_rate": price_chg.mean(),
        "quiet_value": q[0], "quiet_value_spread_across_4_dv": np.ptp(q), "quiet_share_rows": quiet.mean(),
        "rows_where_dv_columns_disagree_on_quiet": (at_q.any(1) & ~quiet).mean(),
        # signed flow? share of active dv values below / above the quiet value (all 4 columns)
        "active_dv_share_below_quiet": (DV[active] < q).mean() if active.any() else np.nan,
        "active_dv_share_at_quiet": (DV[active] == q).mean() if active.any() else np.nan,
        "dp_modal_value": dq[0], "dp_modal_spread_across_4": np.ptp(dq),
        "dp_at_mode_share_when_quiet": (DP[quiet] == dq).all(1).mean() if quiet.any() else np.nan,
        "dp_change_with_dv_change": (dp_any & dv_any).sum() / max(dp_any.sum(), 1),
        "dp_change_with_price_change": (dp_any & price_chg).sum() / max(dp_any.sum(), 1),
        "dp_change_with_dv_or_price": (dp_any & (dv_any | price_chg)).sum() / max(dp_any.sum(), 1),
        "dp_change_with_neither": (dp_any & ~dv_any & ~price_chg).sum() / max(dp_any.sum(), 1),
        "dp_change_price_only": (dp_any & ~dv_any & price_chg).sum() / max(dp_any.sum(), 1),
        "dv_change_with_dp_change": (dp_any & dv_any).sum() / max(dv_any.sum(), 1),
        "burst_mean_length": lengths.mean() if len(lengths) else np.nan,
        "burst_min_length": lengths.min() if len(lengths) else np.nan,
        "burst_share_length_1": (lengths == 1).mean() if len(lengths) else np.nan,
        "burst_count": len(lengths),
        "active_rows": int(active.sum()),
    }
    X = np.hstack([DP, DV])[active]
    o["_rank_corr"] = spearman(X) if len(X) >= 30 else np.full((8, 8), np.nan)
    # "last 4 trades" test on consecutive active rows: slot j+1 at t vs slot j at t-1 (a shift register would give ~1),
    # compared with the same slot one row earlier and with the neighbouring slot on the same row.
    both = active[1:] & active[:-1]
    for g, M in (("dv", DV), ("dp", DP)):
        now, prev = M[1:][both], M[:-1][both]
        o[f"{g}_lag1_shift_rank_corr"] = np.nanmean([rank_corr(now[:, j + 1], prev[:, j]) for j in range(3)])
        o[f"{g}_lag1_own_rank_corr"] = np.nanmean([rank_corr(now[:, j], prev[:, j]) for j in range(4)])
        o[f"{g}_same_row_neighbour_rank_corr"] = np.nanmean([rank_corr(now[:, j + 1], now[:, j]) for j in range(3)])
    o["_signal"] = np.column_stack([active, C.trailing_mean(active.astype(float), 100),
                                    C.trailing_mean(active.astype(float), 1000)])
    return o


def mr(values) -> dict:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0}
    return {"n": len(v), "median": np.median(v), "q05": np.quantile(v, 0.05), "q95": np.quantile(v, 0.95)}


def main() -> None:
    args = C.base_parser(__doc__).parse_args()
    samples = {"train": C.sample_indices("train", args.n_train, args.seed),
               "valid": C.sample_indices("valid", args.n_valid, args.seed)}
    samples = {k: v for k, v in samples.items() if len(v)}
    views = [v for v in ("train_all", "valid_all", "valid_scored") if v.split("_")[0] in samples]
    acc = {v: [C.WCorr(2 * len(SIGNAL)), C.WCorr(2 * len(SIGNAL))] for v in views}
    per_seq_corr = {v: [] for v in views if v.endswith("_all")}
    res, units, quiet_values, rank_mats = {}, [], {i: [] for i in INSTRUMENTS}, {i: [] for i in INSTRUMENTS}
    for split, idx in samples.items():
        file = SequenceFile(split)
        per = {i: [] for i in INSTRUMENTS}
        for n, index in enumerate(idx, 1):
            d = read(file, int(index))
            if not args.quiet and n % max(1, len(idx) // 5) == 0:
                print(f"  trades/{split}: {n}/{len(idx)}", flush=True)
            t = d["targets"][WARMUP:]
            units.append(np.abs(t[t != 0]).min())
            stats = {i: instrument_stats(d, i) for i in INSTRUMENTS}
            for i in INSTRUMENTS:
                rank_mats[i].append(stats[i].pop("_rank_corr"))
                quiet_values[i].append(stats[i]["quiet_value"])
                per[i].append(stats[i])
            X = np.hstack([stats[i].pop("_signal")[WARMUP:] for i in INSTRUMENTS])     # required rows only
            y, w = C.metric_weights(t)
            masks = {f"{split}_all": np.ones(len(t), bool)}
            if split == "valid":
                masks["valid_scored"] = d["scored"][WARMUP:]
            for view, m in masks.items():
                for s in range(2):
                    acc[view][s].add(X[m], y[m, s], w[m, s])
            per_seq_corr[f"{split}_all"].append([C.wcorr(X, y[:, s], w[:, s]) for s in range(2)])
        res[split] = {"sequences": len(idx)}
        for i in INSTRUMENTS:
            keys = per[i][0].keys()
            res[split][i] = {k: mr([p[k] for p in per[i]]) for k in keys if k != "quiet_value" and k != "dp_modal_value"}

    # quiet values vs the per-sequence target tick unit (open question 2 in reports/eda.md)
    unit_r = np.round(units, 4)
    quiet = {}
    for i in INSTRUMENTS:
        qv = np.round(quiet_values[i], 4)
        vals, counts = np.unique(qv, return_counts=True)
        table = {str(v): {str(u): int(((qv == v) & (unit_r == u)).sum()) for u in np.unique(unit_r)
                          if ((qv == v) & (unit_r == u)).any()} for v in vals[np.argsort(-counts)]}
        purity = sum(max(row.values()) for row in table.values()) / len(qv)
        quiet[i] = {"distinct_quiet_values": len(vals),
                    "top_quiet_values": {str(v): int(c) for v, c in sorted(zip(vals, counts), key=lambda x: -x[1])[:10]},
                    "quiet_value_by_tick_unit": table,
                    "share_sequences_whose_unit_is_the_majority_unit_of_their_quiet_value": purity,
                    "baseline_share_of_most_common_unit": np.unique(unit_r, return_counts=True)[1].max() / len(unit_r)}

    same = np.isclose(quiet_values["i0"], quiet_values["i1"], atol=1e-6)
    quiet["share_sequences_same_quiet_value_i0_i1"] = float(same.mean())
    names = [f"{i}_{s}" for i in INSTRUMENTS for s in SIGNAL]
    corr = {v: np.array([a.corr() for a in acc[v]]) for v in views}
    signal = {"definition": "|y|-weighted corr (targets clipped to +-2, weights |y|; same helper as analysis.signal), "
                            "pooled over sequences; sign_consistency = share of sequences whose own corr has the "
                            "pooled sign"}
    for j, name in enumerate(names):
        signal[name] = {v: {"t0": corr[v][0, j], "t1": corr[v][1, j]} for v in views}
        for v, rows in per_seq_corr.items():
            r = np.array(rows)
            for s, tn in enumerate(("t0", "t1")):
                signal[name][v][f"sign_consistency_{tn}"] = np.nanmean(np.sign(r[:, s, j]) == np.sign(corr[v][s, j]))

    rank = {}
    for i in INSTRUMENTS:
        m = np.nanmedian(np.stack(rank_mats[i]), axis=0)
        off = lambda a, b: m[np.ix_(a, b)][~np.eye(len(a), dtype=bool)] if a == b else m[np.ix_(a, b)].ravel()
        dp, dv = list(range(4)), list(range(4, 8))
        rank[i] = {"median_matrix": {"order": SLOTS, "values": m},
                   "within_dv_abs_range": [np.nanmin(np.abs(off(dv, dv))), np.nanmax(np.abs(off(dv, dv)))],
                   "within_dp_abs_range": [np.nanmin(np.abs(off(dp, dp))), np.nanmax(np.abs(off(dp, dp)))],
                   "dp_vs_dv_abs_range": [np.nanmin(np.abs(off(dp, dv))), np.nanmax(np.abs(off(dp, dv)))],
                   "negative_offdiag_entries": int((m[~np.eye(8, dtype=bool)] < 0).sum() // 2)}
    figure(rank, sum(len(v) for v in samples.values()))
    C.write_json("trades", {"provenance": C.provenance(args, samples),
                            "definitions": {"quiet": "all 4 dv columns at their own modal value in the sequence",
                                            "active": "not quiet", "burst": "run of consecutive active rows",
                                            "stats": "median and 5-95% range across sequences"},
                            **res, "quiet_value_vs_tick_unit": quiet, "rank_corr_on_active_rows": rank,
                            "signal": signal})


def figure(rank: dict, n_seq: int) -> None:
    plt = C.plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, i in zip(axes, INSTRUMENTS):
        m = np.asarray(rank[i]["median_matrix"]["values"], float)
        im = ax.imshow(m, cmap=C.diverging_cmap(), vmin=-1, vmax=1)
        for a in range(8):
            for b in range(8):
                ax.text(b, a, f"{m[a, b]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(m[a, b]) > 0.6 else C.INK)
        ax.set_xticks(range(8), SLOTS, rotation=45, fontsize=7)
        ax.set_yticks(range(8), SLOTS, fontsize=7)
        ax.grid(False)
        ax.set_title(f"{i}: rank corr on active rows")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Spearman (median over sequences)")
    fig.suptitle(f"trade slots, n={n_seq} seq", fontsize=10)
    C.save_figure(fig, "trades_slot_rank_corr")


if __name__ == "__main__":
    main()
