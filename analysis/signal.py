"""Where the signal is: metric-style weighted correlation of each feature's level and recent change with t0/t1.

    python -m analysis.signal                        # 200 train (folds 1-4) + 200 valid
    python -m analysis.signal --n-train 1000 --n-valid 1000

Candidates per feature (all causal): level x_t and changes x_t - x_{t-k} for k = 1, 10, 100.
Weights = |clipped target| and targets clipped to [-2, 2] as in the metric; candidates are not clipped.
Correlations are pooled over all sequences with centred-moment merging (like utils.GlobalAccumulator).
Views: train all required rows, valid all required rows, valid scored rows.
Writes reports/eda/signal.json and reports/eda/figures/signal_*.png.
"""
from __future__ import annotations

import numpy as np

from analysis import common as C
from utils import weighted_pearson

KINDS = ["level", "d1", "d10", "d100"]
FIRST_ROW = 100                    # every candidate is defined from here on (d100 needs row t-100)


def candidate_matrix(x: np.ndarray) -> np.ndarray:
    """(rows from FIRST_ROW, 4 * 112): level, d1, d10, d100."""
    x = x.astype(np.float64)
    parts = [x[FIRST_ROW:]] + [x[FIRST_ROW:] - x[FIRST_ROW - k:len(x) - k] for k in (1, 10, 100)]
    return np.hstack(parts)


def check_against_metric(seq) -> float:
    """Our wcorr on a clipped feature must equal utils.weighted_pearson (sanity check of the helper)."""
    t = seq.targets[seq.need, 0]
    p = np.clip(seq.features[seq.need, 0], -2, 2)
    y, w = C.metric_weights(t)
    return abs(float(C.wcorr(p[:, None], y, w)[0]) - weighted_pearson(t, p))


def main() -> None:
    args = C.base_parser(__doc__).parse_args()
    samples = {"train": C.sample_indices("train", args.n_train, args.seed),
               "valid": C.sample_indices("valid", args.n_valid, args.seed)}
    samples = {k: v for k, v in samples.items() if len(v)}
    k = 4 * 112
    views = {"train_all": "train", "valid_all": "valid", "valid_scored": "valid"}
    views = {v: s for v, s in views.items() if s in samples}
    acc = {v: [C.WCorr(k), C.WCorr(k)] for v in views}
    per_seq = {v: [] for v in views if v.endswith("_all")}
    check = None
    for split, idx in samples.items():
        for seq in C.stream(split, idx, args.quiet, label=f"signal/{split}"):
            if check is None:
                check = check_against_metric(seq)
                assert check < 1e-6, f"wcorr disagrees with utils.weighted_pearson by {check}"
            X = candidate_matrix(seq.features)
            y, w = C.metric_weights(seq.targets[FIRST_ROW:])
            masks = {f"{split}_all": np.ones(len(X), bool)}
            if split == "valid":
                masks["valid_scored"] = seq.scored[FIRST_ROW:]
            for view, m in masks.items():
                if not m.any():
                    continue
                for s in range(2):
                    acc[view][s].add(X[m], y[m, s], w[m, s])
            per_seq[f"{split}_all"].append([C.wcorr(X, y[:, s], w[:, s]) for s in range(2)])

    names = [f"{n}:{kind}" for kind in KINDS for n in C.NAMES]
    corr = {v: np.array([a.corr() for a in acc[v]]) for v in views}          # (2, 448)
    consistency = {}
    for v, rows in per_seq.items():
        r = np.array(rows)                                                  # (seq, 2, 448)
        consistency[v] = np.nanmean(np.sign(r) == np.sign(corr[v])[None], axis=0)
    out = {"provenance": C.provenance(args, samples), "check_vs_utils_weighted_pearson_abs_diff": check,
           "candidates": {}, "top": {}, "summary": {}}
    for j, name in enumerate(names):
        out["candidates"][name] = {v: {"t0": corr[v][0, j], "t1": corr[v][1, j]} for v in views}
        for v in consistency:
            out["candidates"][name][v]["sign_consistency_t0"] = consistency[v][0, j]
            out["candidates"][name][v]["sign_consistency_t1"] = consistency[v][1, j]
    for v in views:
        out["top"][v] = {}
        for s, t in enumerate(("t0", "t1")):
            order = np.argsort(-np.nan_to_num(np.abs(corr[v][s])))[:20]
            out["top"][v][t] = [[names[j], corr[v][s, j]] for j in order]
    for s, t in enumerate(("t0", "t1")):
        out["summary"][t] = {
            "max_abs_corr_by_kind": {v: {kind: np.nanmax(np.abs(corr[v][s, i * 112:(i + 1) * 112]))
                                         for i, kind in enumerate(KINDS)} for v in views},
            "max_abs_corr_by_block_train_all": {b: np.nanmax(np.abs(np.concatenate(
                [corr["train_all"][s, i * 112 + np.array(list(r))] for i in range(4)]))) for b, r in C.BLOCKS.items()}
            if "train_all" in corr else {},
        }
        if "train_all" in corr and "valid_all" in corr:
            from scipy.stats import spearmanr
            a, b = corr["train_all"][s], corr["valid_all"][s]
            ok = np.isfinite(a) & np.isfinite(b)
            out["summary"][t]["train_vs_valid_rank_corr_of_correlations"] = spearmanr(a[ok], b[ok]).statistic
            c = corr["valid_scored"][s]
            ok = np.isfinite(b) & np.isfinite(c)
            out["summary"][t]["valid_all_vs_scored_rank_corr_of_correlations"] = spearmanr(b[ok], c[ok]).statistic
    out["summary"]["t0_vs_t1_candidate_corr_relation"] = {
        v: float(np.corrcoef(*(np.nan_to_num(corr[v][s]) for s in range(2)))[0, 1]) for v in views}
    figures(corr, views, samples, names)
    C.write_json("signal", out)


def figures(corr, views, samples, names) -> None:
    plt = C.plt()
    view = "train_all" if "train_all" in corr else next(iter(corr))
    fig, axes = plt.subplots(2, 1, figsize=(12, 3.8), sharex=True)
    lim = np.nanmax(np.abs(corr[view]))
    for s, ax in enumerate(axes):
        m = corr[view][s].reshape(4, 112)
        im = ax.imshow(m, aspect="auto", cmap=C.diverging_cmap(), vmin=-lim, vmax=lim, interpolation="nearest")
        ax.set_yticks(range(4), KINDS)
        ax.set_ylabel(f"t{s}")
        ax.grid(False)
        C.block_separators(ax, labels=s == 0)
    axes[-1].set_xlabel("feature position (0-111)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="weighted corr")
    fig.suptitle(f"weighted corr with target, {view.replace('_', ' ')} rows "
                 f"(n={len(samples[view.split('_')[0]])} seq)", y=1.06, fontsize=10)
    C.save_figure(fig, "signal_heatmap")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for s, ax in enumerate(axes):
        order = np.argsort(-np.nan_to_num(np.abs(corr[view][s])))[:20][::-1]
        ys = np.arange(len(order))
        split_views = [(v, sp) for v, sp in (("train_all", "train"), ("valid_all", "valid")) if v in corr]
        h = 0.8 / len(split_views)
        for i, (v, sp) in enumerate(split_views):
            ax.barh(ys + (i - (len(split_views) - 1) / 2) * h, corr[v][s, order], h * 0.9, color=C.SPLIT_COLOR[sp],
                    label=f"{sp} all rows (n={len(samples[sp])} seq)")
        if "valid_scored" in corr:
            ax.plot(corr["valid_scored"][s, order], ys, "D", ms=3.5, color=C.INK, label="valid scored rows")
        ax.set_yticks(ys, [names[j] for j in order], fontsize=7)
        ax.axvline(0, color=C.AXIS, lw=0.8)
        ax.set_title(f"top 20 candidates for t{s} (by |corr| on {view.replace('_', ' ')})")
        ax.set_xlabel("weighted corr")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    C.save_figure(fig, "signal_top_candidates")


if __name__ == "__main__":
    main()
