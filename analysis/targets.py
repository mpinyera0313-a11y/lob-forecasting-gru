"""Targets t0/t1: distributions, t0-t1 relationship, autocorrelation, spread across sequences, train vs valid.

    python -m analysis.targets                       # 200 train (folds 1-4) + 200 valid
    python -m analysis.targets --n-train 1000 --n-valid 1000

Only required rows (step >= 99) are used, as in the metric.
Writes reports/eda/targets.json and reports/eda/figures/targets_*.png.
"""
from __future__ import annotations

import numpy as np

from analysis import common as C

LAGS = [1, 5, 10, 20, 50, 100, 200, 500, 1000]
MAX_LAG = 2000          # autocorrelation curve stored for the figure
MAX_XLAG = 1000         # cross-correlation t0(t) vs t1(t+k)
NEAR_ZERO = [0.01, 0.05, 0.1]
TOP_ROW_SHARES = [0.01, 0.05, 0.10, 0.25]


def analyse_split(split: str, indices, quiet: bool) -> dict:
    hist = [C.Hist(-6, 6, 600) for _ in range(2)]
    abs_hist = [C.Hist(0, 2, 2000) for _ in range(2)]            # |clipped t|, counts
    abs_whist = [C.Hist(0, 2, 2000) for _ in range(2)]           # |clipped t|, weighted by itself
    joint = np.zeros((120, 120))
    moments = np.zeros((2, 5))                                    # n, sum y, y^2, y^3, y^4 (unclipped)
    per = {k: [] for k in ("mean", "std", "mean_abs", "weight", "clip_share", "corr", "slope", "r2",
                           "acf0", "acf1", "xcorr", "resid_acf", "resid_share", "zero_share", "change_share",
                           "unit", "on_grid", "sum_ticks_mode", "sum_ticks_in_m1_m2", "neg_share", "pos_share",
                           *(f"near0_{z}" for z in NEAR_ZERO))}
    for seq in C.stream(split, indices, quiet, label=f"targets/{split}"):
        t = seq.targets[seq.need].astype(np.float64)
        y, w = C.metric_weights(t)
        for s in range(2):
            hist[s].add(t[:, s])
            abs_hist[s].add(w[:, s])
            abs_whist[s].add(w[:, s], weights=w[:, s])
            moments[s] += [len(t), t[:, s].sum(), (t[:, s] ** 2).sum(), (t[:, s] ** 3).sum(), (t[:, s] ** 4).sum()]
        joint += np.histogram2d(t[:, 0], t[:, 1], bins=120, range=[[-3, 3], [-3, 3]])[0]
        per["mean"].append(t.mean(0))
        per["std"].append(t.std(0))
        per["mean_abs"].append(np.abs(t).mean(0))
        per["weight"].append(w.sum(0))
        per["clip_share"].append((np.abs(t) > 2).mean(0))
        for z in NEAR_ZERO:
            per[f"near0_{z}"].append((np.abs(t) < z).mean(0))
        # Tick grid: targets are integer multiples of a per-sequence unit (smallest nonzero |t|).
        unit = np.abs(t[t != 0]).min() if (t != 0).any() else np.nan
        k = t / unit
        per["unit"].append(unit)
        per["on_grid"].append(np.abs(k - np.round(k)).max() < 1e-3)
        ksum = np.round(k).sum(1).astype(int)
        vals, counts = np.unique(ksum, return_counts=True)
        per["sum_ticks_mode"].append(vals[np.argmax(counts)])
        per["sum_ticks_in_m1_m2"].append(np.isin(ksum, (-1, -2)).mean())
        per["zero_share"].append((t == 0).mean(0))
        per["neg_share"].append((t < 0).mean(0))
        per["pos_share"].append((t > 0).mean(0))
        per["change_share"].append((np.diff(t, axis=0) != 0).mean(0))
        c = np.corrcoef(t.T)[0, 1]
        slope = np.cov(t.T)[0, 1] / t[:, 0].var(ddof=1)
        resid = t[:, 1] - slope * t[:, 0]
        per["corr"].append(c)
        per["slope"].append(slope)
        per["r2"].append(c ** 2)
        per["acf0"].append(C.acf_fft(t[:, 0], MAX_LAG))
        per["acf1"].append(C.acf_fft(t[:, 1], MAX_LAG))
        per["xcorr"].append(C.xcorr_fft(t[:, 0], t[:, 1], MAX_XLAG))
        per["resid_acf"].append(C.acf_fft(resid, max(LAGS))[LAGS])
        per["resid_share"].append(resid.var() / t[:, 1].var())
    per = {k: np.array(v) for k, v in per.items()}

    out = {"sequences": len(indices), "rows": int(moments[0, 0]), "pooled": {}, "per_sequence": {}}
    for s, name in enumerate(("t0", "t1")):
        n, s1, s2, s3, s4 = moments[s]
        mean, var = s1 / n, s2 / n - (s1 / n) ** 2
        m3 = s3 / n - 3 * mean * s2 / n + 2 * mean ** 3
        m4 = s4 / n - 4 * mean * s3 / n + 6 * mean ** 2 * s2 / n - 3 * mean ** 4
        # metric-weight concentration: share of total |clipped t| carried by the top p% of rows by |t|
        counts, wts = abs_hist[s].counts[::-1], abs_whist[s].counts[::-1]
        cum_rows, cum_w = np.cumsum(counts) / counts.sum(), np.cumsum(wts) / wts.sum()
        conc = {f"top_{int(p * 100)}pct_rows": float(np.interp(p, cum_rows, cum_w)) for p in TOP_ROW_SHARES}
        qs = [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]
        out["pooled"][name] = {
            "mean": mean, "std": np.sqrt(var), "skew": m3 / var ** 1.5, "excess_kurtosis": m4 / var ** 2 - 3,
            "quantiles": dict(zip(map(str, qs), hist[s].quantiles(qs))),
            "share_clipped_abs_gt_2": float(per["clip_share"][:, s].mean()),
            **{f"share_abs_lt_{z}": float(per[f"near0_{z}"][:, s].mean()) for z in NEAR_ZERO},
            "share_exactly_zero": float(per["zero_share"][:, s].mean()),
            "share_negative": float(per["neg_share"][:, s].mean()),
            "share_positive": float(per["pos_share"][:, s].mean()),
            "share_rows_where_target_changes": float(per["change_share"][:, s].mean()),
            "metric_weight_concentration": conc,
        }
        acf = per[f"acf{s}"]
        med = np.nanmedian(acf, axis=0)
        # Shape diagnostics: a fixed-horizon sum of i.i.d. returns gives acf(l) = 1 - l/H (constant implied H);
        # an exponentially smoothed signal gives acf(l) = exp(-l/tau) (constant implied tau).
        out["per_sequence"][name] = {
            "std": C.describe(per["std"][:, s]), "mean": C.describe(per["mean"][:, s]),
            "mean_abs": C.describe(per["mean_abs"][:, s]),
            "std_max_over_median": float(per["std"][:, s].max() / np.median(per["std"][:, s])),
            "clip_share": C.describe(per["clip_share"][:, s]),
            "acf_median": {str(l): med[l] for l in LAGS},
            "acf_q25": {str(l): np.nanquantile(acf[:, l], 0.25) for l in LAGS},
            "acf_q75": {str(l): np.nanquantile(acf[:, l], 0.75) for l in LAGS},
            "acf_implied_triangle_H": {str(l): l / (1 - med[l]) if med[l] < 1 else None for l in LAGS},
            "acf_implied_exp_tau": {str(l): -l / np.log(med[l]) if 0 < med[l] < 1 else None for l in LAGS},
            "first_lag_acf_below": {str(v): int(np.argmax(med < v)) if (med < v).any() else None
                                    for v in (0.5, 0.2, 0.1, 0.05)},
        }
        # share of pooled metric weight from the 10% most volatile sequences
        order = np.argsort(per["std"][:, s])[::-1]
        top = max(1, len(order) // 10)
        out["per_sequence"][name]["weight_share_top10pct_volatile_sequences"] = \
            float(per["weight"][order[:top], s].sum() / per["weight"][:, s].sum())
    units = np.round(per["unit"], 4)
    vals, counts = np.unique(units[np.isfinite(units)], return_counts=True)
    order = np.argsort(counts)[::-1][:10]
    out["tick_grid"] = {
        "share_sequences_on_grid": float(per["on_grid"].mean()),
        "unit_per_sequence": C.describe(per["unit"]),
        "most_common_units": {str(v): int(c) for v, c in zip(vals[order], counts[order])},
        "share_sequences_unit_0.6569": float(np.isclose(per["unit"], 0.656868, atol=1e-4).mean()),
        "t0_plus_t1_in_units_mode": {str(v): int(c) for v, c in zip(*np.unique(per["sum_ticks_mode"], return_counts=True))},
        "share_rows_t0_plus_t1_in_minus1_minus2_units": C.describe(per["sum_ticks_in_m1_m2"]),
        "change_share_t0": C.describe(per["change_share"][:, 0]),
        "zero_share_t0": C.describe(per["zero_share"][:, 0]),
        "std_t0_by_unit": {"unit_0.6569": C.describe(per["std"][np.isclose(per["unit"], 0.656868, atol=1e-4), 0]),
                           "other_units": C.describe(per["std"][~np.isclose(per["unit"], 0.656868, atol=1e-4), 0])},
    }
    xc = np.nanmedian(per["xcorr"], axis=0)
    ks = np.arange(-MAX_XLAG, MAX_XLAG + 1)
    out["t0_t1"] = {
        "corr_per_sequence": C.describe(per["corr"]),
        "share_sequences_corr_below": {str(v): float((per["corr"] < v).mean()) for v in (-0.5, -0.65, -0.8, -0.9)},
        "slope_t1_on_t0": C.describe(per["slope"]),
        "r2": C.describe(per["r2"]),
        "residual_var_share_of_t1": C.describe(per["resid_share"]),
        "residual_acf_median": {str(l): v for l, v in zip(LAGS, np.nanmedian(per["resid_acf"], axis=0))},
        "xcorr_t0_t_vs_t1_t_plus_k_median": {str(k): xc[MAX_XLAG + k] for k in [-l for l in LAGS[::-1]] + [0] + LAGS},
        "xcorr_most_negative_lag": int(ks[np.nanargmin(xc)]), "xcorr_most_negative_value": float(np.nanmin(xc)),
    }
    out["_curves"] = {"density": [h.density() for h in hist], "edges": hist[0].edges, "joint": joint,
                      "acf_median": [np.nanmedian(per[f"acf{s}"], 0) for s in range(2)],
                      "acf_q25": [np.nanquantile(per[f"acf{s}"], 0.25, 0) for s in range(2)],
                      "acf_q75": [np.nanquantile(per[f"acf{s}"], 0.75, 0) for s in range(2)],
                      "xcorr_median": xc, "xcorr_q25": np.nanquantile(per["xcorr"], 0.25, 0),
                      "xcorr_q75": np.nanquantile(per["xcorr"], 0.75, 0),
                      "std": per["std"], "corr": per["corr"], "unit": per["unit"]}
    return out


def figures(res: dict) -> None:
    plt = C.plt()
    splits = [s for s in ("train", "valid") if s in res]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for s, ax in enumerate(axes):
        for split in splits:
            cur = res[split]["_curves"]
            centres = (cur["edges"][1:] + cur["edges"][:-1]) / 2
            ax.plot(centres, cur["density"][s], color=C.SPLIT_COLOR[split], lw=1.5,
                    label=f"{split} (n={res[split]['sequences']} seq)")
        for x in (-2, 2):
            ax.axvline(x, color=C.MUTED, lw=0.8)
        ax.text(2.1, 0.5, "metric clip ±2", color=C.INK2, fontsize=7, transform=ax.get_xaxis_transform())
        ax.set_yscale("log")
        ax.set_title(f"t{s}")
        ax.set_xlabel("target value")
    axes[0].set_ylabel("density (log)")
    axes[0].legend(loc="upper left", fontsize=7)
    C.save_figure(fig, "targets_distribution")

    from matplotlib.colors import LogNorm
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
    fig, axes = plt.subplots(1, len(splits) + 1, figsize=(4 * (len(splits) + 1), 3.4))
    for ax, split in zip(axes, splits):
        j = res[split]["_curves"]["joint"]
        ax.imshow(np.where(j > 0, j, np.nan).T, origin="lower", extent=[-3, 3, -3, 3], cmap=blues,
                  norm=LogNorm(), aspect="equal")
        ax.set_title(f"{split}: rows (log count), n={res[split]['sequences']} seq")
        ax.set_xlabel("t0")
        ax.set_ylabel("t1")
        ax.grid(False)
    ax = axes[-1]
    bins = np.linspace(-1, 0.2, 49)
    for split in splits:
        ax.hist(res[split]["_curves"]["corr"], bins=bins, histtype="step", lw=1.5, color=C.SPLIT_COLOR[split],
                label=split)
    ax.set_title("corr(t0, t1) per sequence")
    ax.set_xlabel("Pearson correlation")
    ax.set_ylabel("sequences")
    ax.legend(fontsize=7)
    C.save_figure(fig, "targets_t0_t1")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    lags = np.arange(1, MAX_LAG + 1)
    for s in range(2):
        ax = axes[s]
        for split in splits:
            cur = res[split]["_curves"]
            ax.fill_between(lags, cur["acf_q25"][s][1:], cur["acf_q75"][s][1:], color=C.SPLIT_COLOR[split],
                            alpha=0.15, lw=0)
            ax.plot(lags, cur["acf_median"][s][1:], color=C.SPLIT_COLOR[split], lw=1.5, label=f"{split} median")
        ax.axhline(0, color=C.AXIS, lw=0.8)
        ax.set_xscale("log")
        ax.set_title(f"t{s} autocorrelation (band: IQR over seq)")
        ax.set_xlabel("lag (rows, log)")
    axes[0].set_ylabel("autocorrelation")
    axes[0].legend(fontsize=7)
    ax = axes[2]
    ks = np.arange(-MAX_XLAG, MAX_XLAG + 1)
    sel = np.abs(ks) <= 300
    for split in splits:
        cur = res[split]["_curves"]
        ax.fill_between(ks[sel], cur["xcorr_q25"][sel], cur["xcorr_q75"][sel], color=C.SPLIT_COLOR[split],
                        alpha=0.15, lw=0)
        ax.plot(ks[sel], cur["xcorr_median"][sel], color=C.SPLIT_COLOR[split], lw=1.5, label=split)
    ax.axvline(0, color=C.AXIS, lw=0.8)
    ax.set_title("corr(t0 at t, t1 at t+k)")
    ax.set_xlabel("k (rows); k>0: t1 later")
    C.save_figure(fig, "targets_autocorrelation")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for s, ax in enumerate(axes):
        for split in splits:
            v = np.sort(res[split]["_curves"]["std"][:, s])
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=C.SPLIT_COLOR[split], lw=1.5,
                    label=f"{split} (n={len(v)} seq)")
        ax.set_xscale("log")
        ax.set_title(f"std of t{s} within each sequence")
        ax.set_xlabel("per-sequence std (log)")
    axes[0].set_ylabel("share of sequences (ECDF)")
    axes[0].legend(fontsize=7)
    C.save_figure(fig, "targets_std_by_sequence")


def main() -> None:
    args = C.base_parser(__doc__).parse_args()
    samples = {"train": C.sample_indices("train", args.n_train, args.seed),
               "valid": C.sample_indices("valid", args.n_valid, args.seed)}
    samples = {k: v for k, v in samples.items() if len(v)}
    res = {split: analyse_split(split, idx, args.quiet) for split, idx in samples.items()}
    figures(res)
    comparison = {}
    if len(res) == 2:
        for s, name in enumerate(("t0", "t1")):
            comparison[name] = {
                "median_std_valid_over_train": C.bootstrap_ratio(res["valid"]["_curves"]["std"][:, s],
                                                                 res["train"]["_curves"]["std"][:, s], seed=args.seed),
                "mean_std_valid_over_train": C.bootstrap_ratio(res["valid"]["_curves"]["std"][:, s],
                                                               res["train"]["_curves"]["std"][:, s], stat=np.mean,
                                                               seed=args.seed),
                "std_quantiles": {split: [np.quantile(res[split]["_curves"]["std"][:, s], q)
                                          for q in (0.1, 0.25, 0.5, 0.75, 0.9)] for split in res},
            }
    for r in res.values():
        r.pop("_curves")
    C.write_json("targets", {"provenance": C.provenance(args, samples), **res, "train_vs_valid": comparison})


if __name__ == "__main__":
    main()
