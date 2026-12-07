"""Features: per-feature statistics, change frequency, sentinel values, structure of row-to-row changes,
i0/i1 lead-lag, train vs valid.

    python -m analysis.features                      # 200 train (folds 1-4) + 200 valid
    python -m analysis.features --n-train 1000 --n-valid 1000

Structure is studied on sign(change) as well as raw changes: sign(x_t - x_{t-1}) is unchanged by any
increasing per-feature transform, so it survives the anonymisation (a per-feature quantile transform, see
QT_BOUND in analysis/common.py).
Writes reports/eda/features.json and reports/eda/figures/features_*.png.
"""
from __future__ import annotations

import numpy as np

from analysis import common as C

N = 112
XLAGS = [-50, -20, -10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 20, 50]
I0, I1 = np.arange(0, 52), np.arange(52, 104)


def per_sequence(seq, acc: dict) -> dict:
    x = seq.features.astype(np.float64)
    dx = np.diff(x, axis=0)
    sx = np.sign(dx)
    changed = dx != 0
    out = {"mean": x.mean(0), "std": x.std(0), "change_share": changed.mean(0)}
    distinct, top_share = np.empty(N), np.empty(N)
    for j in range(N):
        vals, counts = np.unique(x[:, j], return_counts=True)
        distinct[j], top_share[j] = len(vals), counts.max() / len(x)
    out.update(distinct=distinct, top_share=top_share,
               at_lower=(np.abs(x + C.QT_BOUND) < 1e-4).mean(0), at_upper=(np.abs(x - C.QT_BOUND) < 1e-4).mean(0))
    # correlation of levels, of changes and of sign(changes), per sequence (NaN where a feature is constant)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["corr_level"] = np.corrcoef(x.T)
        out["corr_change"] = np.corrcoef(dx.T)
        out["corr_sign"] = np.corrcoef(sx.T)
    # pooled moments for min/max and pooled change correlation
    acc["min"] = np.minimum(acc["min"], x.min(0))
    acc["max"] = np.maximum(acc["max"], x.max(0))
    acc["n"] += len(x)
    acc["sum"] += x.sum(0)
    acc["sumsq"] += (x ** 2).sum(0)
    # a7 values (column 111) pooled across sequences
    vals, counts = np.unique(np.round(x[:, 111], 5), return_counts=True)
    for v, c in zip(vals, counts):
        acc["a7"][float(v)] = acc["a7"].get(float(v), 0) + int(c)
    out["a7_values"] = set(np.round(x[:, 111], 5).tolist())
    # lead-lag between i0 and i1: corr(d i0_j at t, d i1_k at t+lag) for all 52 x 52 pairs, sign changes
    z = sx - sx.mean(0)
    norm = np.sqrt((z ** 2).sum(0))
    norm[norm == 0] = np.nan
    a, b = z[:, I0] / norm[I0], z[:, I1] / norm[I1]
    ll = np.empty((len(XLAGS), 52, 52))
    for i, lag in enumerate(XLAGS):
        ll[i] = a[:len(a) - lag].T @ b[lag:] if lag >= 0 else a[-lag:].T @ b[:len(b) + lag]
    out["leadlag"] = ll.astype(np.float32)
    return out


def main() -> None:
    args = C.base_parser(__doc__).parse_args()
    samples = {"train": C.sample_indices("train", args.n_train, args.seed),
               "valid": C.sample_indices("valid", args.n_valid, args.seed)}
    samples = {k: v for k, v in samples.items() if len(v)}
    res, keep = {}, {}
    corr_sum = {k: [] for k in ("corr_level", "corr_change", "corr_sign")}
    leadlag = []
    for split, idx in samples.items():
        acc = {"min": np.full(N, np.inf), "max": np.full(N, -np.inf), "n": 0, "sum": np.zeros(N),
               "sumsq": np.zeros(N), "a7": {}}
        per = {k: [] for k in ("mean", "std", "change_share", "distinct", "top_share", "at_lower", "at_upper")}
        a7_sets = []
        for seq in C.stream(split, idx, args.quiet, label=f"features/{split}"):
            o = per_sequence(seq, acc)
            for k in per:
                per[k].append(o[k])
            for k in corr_sum:
                corr_sum[k].append(o[k].astype(np.float32))
            leadlag.append(o["leadlag"])
            a7_sets.append(o["a7_values"])
        per = {k: np.array(v) for k, v in per.items()}
        keep[split] = per
        mean = acc["sum"] / acc["n"]
        std = np.sqrt(acc["sumsq"] / acc["n"] - mean ** 2)
        a7_total = sum(acc["a7"].values())
        a7_top = sorted(acc["a7"].items(), key=lambda kv: -kv[1])[:15]
        seq_count = {}
        for s in a7_sets:
            for v in s:
                seq_count[v] = seq_count.get(v, 0) + 1
        res[split] = {
            "sequences": len(idx),
            "per_feature": {name: {
                "mean": mean[j], "std": std[j], "min": acc["min"][j], "max": acc["max"][j],
                "change_share": per["change_share"][:, j].mean(),
                "distinct_per_seq_median": np.median(per["distinct"][:, j]),
                "top_value_share_median": np.median(per["top_share"][:, j]),
                "share_at_lower_bound": per["at_lower"][:, j].mean(),
                "share_at_upper_bound": per["at_upper"][:, j].mean(),
            } for j, name in enumerate(C.NAMES)},
            "a7": {
                "distinct_per_sequence": C.describe(per["distinct"][:, 111]),
                "distinct_values_pooled": len(acc["a7"]),
                "top_values_pooled_share": {str(v): c / a7_total for v, c in a7_top},
                "share_rows_at_lower_bound": per["at_lower"][:, 111].mean(),
                "share_sequences_containing_lower_bound": float((per["at_lower"][:, 111] > 0).mean()),
                "values_present_in_over_half_of_sequences": sum(c > len(idx) / 2 for c in seq_count.values()),
            },
            "sentinels": {
                "features_with_lower_bound_share_over_1pct": {C.NAMES[j]: per["at_lower"][:, j].mean()
                                                              for j in range(N) if per["at_lower"][:, j].mean() > 0.01},
                "features_with_upper_bound_share_over_1pct": {C.NAMES[j]: per["at_upper"][:, j].mean()
                                                              for j in range(N) if per["at_upper"][:, j].mean() > 0.01},
                "features_top_value_share_over_50pct": {C.NAMES[j]: np.median(per["top_share"][:, j])
                                                        for j in range(N) if np.median(per["top_share"][:, j]) > 0.5},
                "pooled_abs_max": float(np.max(np.abs([acc["min"], acc["max"]]))),
            },
            "block_change_share": {b: per["change_share"][:, list(r)].mean() for b, r in C.BLOCKS.items()},
        }

    # ---- structure of changes (all sampled sequences together)
    from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
    from scipy.spatial.distance import squareform
    med = {k: np.nanmedian(np.stack(v), axis=0) for k, v in corr_sum.items()}
    n_seq = len(corr_sum["corr_sign"])
    structure = {"sequences": n_seq, "within_block_mean_offdiag_corr": {}}
    for k, m in med.items():
        structure["within_block_mean_offdiag_corr"][k] = {}
        for b, r in C.BLOCKS.items():
            sub = m[np.ix_(list(r), list(r))]
            off = sub[~np.eye(len(r), dtype=bool)]
            structure["within_block_mean_offdiag_corr"][k][b] = {"mean": np.nanmean(off),
                                                                 "mean_abs": np.nanmean(np.abs(off))}
    sign = np.nan_to_num(med["corr_sign"], nan=0.0)
    np.fill_diagonal(sign, 1.0)
    dist = np.clip(1 - np.abs(sign), 0, None)
    np.fill_diagonal(dist, 0)
    link = linkage(squareform(dist, checks=False), method="average")
    order = leaves_list(link)
    labels = fcluster(link, t=0.8, criterion="distance")     # clusters whose members have |corr| > ~0.2
    clusters = {}
    for j, lab in enumerate(labels):
        clusters.setdefault(int(lab), []).append(C.NAMES[j])
    structure["clusters_sign_change_abs_corr_over_0.2"] = sorted(
        [v for v in clusters.values() if len(v) > 1], key=len, reverse=True)
    # strongest pairs
    iu = np.triu_indices(N, 1)
    top = np.argsort(-np.abs(sign[iu]))[:25]
    structure["top_pairs_sign_change_corr"] = [[C.NAMES[iu[0][i]], C.NAMES[iu[1][i]], sign[iu][i]] for i in top]
    # bid (0-10) vs ask (11-21) indices: sign-change correlation between each bid and each ask index, per instrument
    for inst, off in (("i0", 0), ("i1", 52)):
        for kind, base in (("price", 0), ("volume", 22)):
            blk = sign[np.ix_(range(off + base, off + base + 11), range(off + base + 11, off + base + 22))]
            same = sign[np.ix_(range(off + base, off + base + 11), range(off + base, off + base + 11))]
            structure[f"{inst}_{kind}_bid_vs_ask_sign_corr_mean"] = np.nanmean(blk)
            structure[f"{inst}_{kind}_bid_vs_bid_sign_corr_mean_offdiag"] = np.nanmean(same[~np.eye(11, dtype=bool)])
    structure["i0_i1_counterpart_sign_corr_lag0"] = {C.NAMES[j]: sign[j, j + 52] for j in range(52)}

    # ---- lead-lag i0 vs i1 (sign changes; median over sequences)
    ll = np.nanmedian(np.stack(leadlag), axis=0).astype(np.float64)   # (lags, 52, 52)
    diag = np.array([np.diag(ll[i]) for i in range(len(XLAGS))])
    leadlag_out = {
        "sequences": len(leadlag),
        "definition": "corr(sign d i0_j at t, sign d i1_k at t+lag); lag>0 means i0 moves first",
        "counterpart_pairs_median_corr_by_lag": {str(l): np.nanmedian(diag[i]) for i, l in enumerate(XLAGS)},
        "counterpart_pairs_max_abs_corr_by_lag": {str(l): np.nanmax(np.abs(diag[i])) for i, l in enumerate(XLAGS)},
        "all_pairs_sum_sq_corr_by_lag": {str(l): np.nansum(ll[i] ** 2) for i, l in enumerate(XLAGS)},
        "all_pairs_max_abs_corr_by_lag": {str(l): np.nanmax(np.abs(ll[i])) for i, l in enumerate(XLAGS)},
    }
    strongest = []
    for i, l in enumerate(XLAGS):
        j, k = np.unravel_index(np.nanargmax(np.abs(ll[i])), ll[i].shape)
        strongest.append([l, C.NAMES[I0[j]], C.NAMES[I1[k]], ll[i][j, k]])
    leadlag_out["strongest_pair_by_lag"] = strongest

    # ---- train vs valid
    comparison = {}
    if len(keep) == 2:
        t, v = keep["train"], keep["valid"]
        between = np.sqrt((t["mean"].var(0) + v["mean"].var(0)) / 2)
        smd = (v["mean"].mean(0) - t["mean"].mean(0)) / np.where(between > 0, between, np.nan)
        std_ratio = np.median(v["std"], 0) / np.median(t["std"], 0)
        chg_ratio = v["change_share"].mean(0) / np.where(t["change_share"].mean(0) > 0, t["change_share"].mean(0), np.nan)

        def rank(values, by):
            return [[C.NAMES[j], values[j]] for j in np.argsort(-np.nan_to_num(by))[:12]]
        comparison = {
            "definition": "smd = (mean over valid seqs of per-seq mean - same for train) / between-sequence std; "
                          "ratios are valid/train of per-sequence medians (std) or means (change share)",
            "per_block_median_std_ratio": {b: np.median(std_ratio[list(r)]) for b, r in C.BLOCKS.items()},
            "per_block_change_share_ratio": {b: np.nanmedian(chg_ratio[list(r)]) for b, r in C.BLOCKS.items()},
            "per_block_median_abs_smd": {b: np.nanmedian(np.abs(smd[list(r)])) for b, r in C.BLOCKS.items()},
            "largest_abs_smd": rank(smd, np.abs(smd)),
            "largest_std_ratio": rank(std_ratio, np.abs(np.log(std_ratio))),
            "largest_change_share_ratio": rank(chg_ratio, np.abs(np.log(chg_ratio))),
            "sequence_activity_i0_change_share": {
                "train": C.describe(t["change_share"][:, I0].mean(1)),
                "valid": C.describe(v["change_share"][:, I0].mean(1)),
                "median_ratio_valid_over_train": C.bootstrap_ratio(v["change_share"][:, I0].mean(1),
                                                                   t["change_share"][:, I0].mean(1), seed=args.seed)},
        }
    figures(res, keep, n_seq, order, sign, ll, comparison)
    C.write_json("features", {"provenance": C.provenance(args, samples), **res, "change_structure": structure,
                              "leadlag_i0_i1": leadlag_out, "train_vs_valid": comparison})


def figures(res, keep, n_seq, order, sign, ll, comparison) -> None:
    plt = C.plt()
    splits = list(keep)
    idx = np.arange(N)

    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for split in splits:
        per = keep[split]
        axes[0].plot(idx, per["change_share"].mean(0), "o", ms=2.5, color=C.SPLIT_COLOR[split],
                     label=f"{split} (n={res[split]['sequences']} seq)")
        axes[1].plot(idx, np.median(per["top_share"], 0), "o", ms=2.5, color=C.SPLIT_COLOR[split])
        axes[2].plot(idx, per["at_lower"].mean(0) + per["at_upper"].mean(0), "o", ms=2.5, color=C.SPLIT_COLOR[split])
    axes[0].set_ylabel("share of rows\nthat change")
    axes[1].set_ylabel("share of rows at\nmost common value")
    axes[2].set_ylabel("share of rows at\n±5.1993 (bound)")
    axes[0].legend(fontsize=7, loc="upper left")
    for ax in axes:
        C.block_separators(ax, labels=ax is axes[0])
        ax.set_ylim(-0.02, 1.02)
    axes[2].set_xlabel("feature position (0-111)")
    C.save_figure(fig, "features_per_feature")

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(sign[np.ix_(order, order)], cmap=C.diverging_cmap(), vmin=-1, vmax=1)
    ax.set_xticks(range(N), [C.NAMES[j] for j in order], rotation=90, fontsize=3.5)
    ax.set_yticks(range(N), [C.NAMES[j] for j in order], fontsize=3.5)
    ax.grid(False)
    ax.set_title(f"correlation of sign(row-to-row change), clustered (median over {n_seq} seq)")
    fig.colorbar(im, ax=ax, shrink=0.7, label="correlation")
    C.save_figure(fig, "features_change_structure")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    lags = np.array(XLAGS)
    ax = axes[0]
    ax.plot(lags, [np.nanmax(np.abs(ll[i])) for i in range(len(lags))], "o-", color=C.TRAIN, ms=4, lw=1.5)
    ax.set_title("strongest |corr| over all i0 x i1 pairs")
    ax.set_xscale("symlog", linthresh=3)
    ax.set_xlabel("lag (rows); >0: i0 moves first")
    ax.set_ylabel("|correlation| of sign changes")
    ax = axes[1]
    ax.plot(lags, [np.nansum(ll[i] ** 2) for i in range(len(lags))], "o-", color=C.TRAIN, ms=4, lw=1.5)
    ax.set_title("total squared corr over all pairs")
    ax.set_xscale("symlog", linthresh=3)
    ax.set_xlabel("lag (rows); >0: i0 moves first")
    C.save_figure(fig, "features_leadlag_i0_i1")

    a7_splits = [s for s in splits if "a7" in res[s]]
    fig, ax = plt.subplots(figsize=(8, 3))
    width = 0.4
    top_vals = list(res[a7_splits[0]]["a7"]["top_values_pooled_share"])[:12]
    for i, split in enumerate(a7_splits):
        shares = [res[split]["a7"]["top_values_pooled_share"].get(v, 0) for v in top_vals]
        ax.bar(np.arange(len(top_vals)) + (i - 0.5) * width, shares, width * 0.9, color=C.SPLIT_COLOR[split],
               label=split)
    ax.set_xticks(range(len(top_vals)), [f"{float(v):.3f}" for v in top_vals], rotation=45, fontsize=7)
    ax.set_ylabel("share of rows")
    ax.set_title("a7: most common values (pooled)")
    ax.legend(fontsize=7)
    C.save_figure(fig, "features_a7_values")

    if comparison:
        t, v = keep["train"], keep["valid"]
        fig, axes = plt.subplots(2, 1, figsize=(11, 4.5), sharex=True)
        axes[0].plot(idx, np.median(v["std"], 0) / np.median(t["std"], 0), "o", ms=2.5, color=C.VALID)
        axes[0].axhline(1, color=C.AXIS, lw=0.8)
        axes[0].set_ylabel("per-seq std\nvalid / train")
        axes[1].plot(idx, v["change_share"].mean(0) / t["change_share"].mean(0), "o", ms=2.5, color=C.VALID)
        axes[1].axhline(1, color=C.AXIS, lw=0.8)
        axes[1].set_ylabel("change share\nvalid / train")
        axes[1].set_xlabel("feature position (0-111)")
        for ax in axes:
            C.block_separators(ax, labels=ax is axes[0])
        C.save_figure(fig, "features_train_vs_valid")


if __name__ == "__main__":
    main()
