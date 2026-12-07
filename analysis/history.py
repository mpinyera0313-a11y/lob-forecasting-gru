"""Ridge on the current row plus causal history summaries (A2), with a group-removal sensitivity analysis.

    python -m analysis.history                       # fit 1000 seq (folds 2-4), select on 200 (fold 1), score all
    python -m analysis.history --n-fit 100 --n-select 50 --valid-limit 100 --holdout-limit 100 --n-boot 200  # quick

Same setup as analysis.linear, so the "current_row" variant reproduces its weighted ridge:
- Fit on all required rows of the same 1000 train sequences (folds 2-4, seed 0); closed form, X'WX accumulated one
  sequence at a time; columns standardised with the fit sample's mean/std; intercept not penalised.
- |y|-weighted least squares only (it beat the unweighted variant in analysis.linear), targets clipped to [-2, 2].
- Lambda chosen per model from analysis.linear.LAMBDAS on the same 200 fold-1 sequences (mask "all"). The valid mask
  and fold 0 are never used for a choice.
- Scored with the official GlobalAccumulator on full valid (scored and all required rows) and full train fold 0.

History columns (HISTORY, built by history_columns): strictly causal (row t uses rows 0..t, warm-up included), reset
at every sequence, O(1) state per row, so each could move into connectome/features.py as a recurrent module.

Sensitivity: every model in VARIANTS is the full model with one group of columns removed and refitted (its own lambda).
The drop versus the full model gets a paired bootstrap over sequences: resample sequences with replacement, recompute
both pooled scores on the same resample, take the 2.5/97.5% quantiles of the difference.
Writes reports/eda/history.json.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.signal import lfilter

from analysis import common as C
from analysis.linear import BASELINE, LAMBDAS
from connectome.data import SequenceFile, select_indices
from connectome.evaluate import pooled_wp, sequence_moments
from utils import GlobalAccumulator

I0_PRICE, I0_VOLUME, I0_DV = slice(0, 22), slice(22, 44), slice(48, 52)
I0_VOL_BID, I0_VOL_ASK = slice(22, 33), slice(33, 44)        # i0_v0-v10 / i0_v11-v21 (the EDA's volume clusters)
SPANS = (10, 100, 1000)
BASE = ("price_pc1", "price_pc2", "vol_bid", "vol_ask", "move")
HISTORY = [f"{b}_ema{n}" for n in SPANS for b in BASE] + ["rows_since_move", "quiet"]
NAMES = ["intercept"] + C.NAMES + HISTORY                    # columns of the augmented design matrix
CURRENT_ROW_RIDGE = {"valid_scored": 0.588488, "valid_all": 0.424857, "holdout_fold0_all": 0.340613,
                     "source": "analysis.linear weighted ridge, reports/eda/linear.json"}

FEATURE_GROUPS = {"i0_prices": range(0, 22), "i0_volumes": range(22, 44), "i0_trades": range(44, 52),
                  "i1_all": range(52, 104), "a0_a7": range(104, 112)}
HISTORY_GROUPS = {f"ema{n}": [h for h in HISTORY if h.endswith(f"_ema{n}")] for n in SPANS}
HISTORY_GROUPS["counters_flags"] = ["rows_since_move", "quiet"]


def variant_columns() -> dict[str, np.ndarray]:
    """Column indices (into NAMES) of every model: the full one, current row only, and full minus one group."""
    everything = np.arange(len(NAMES))
    drop = {"current_row": [NAMES.index(h) for h in HISTORY]}
    drop |= {f"no_{g}": [1 + j for j in cols] for g, cols in FEATURE_GROUPS.items()}
    drop |= {f"no_{g}": [NAMES.index(h) for h in cols] for g, cols in HISTORY_GROUPS.items()}
    return {"full": everything, **{k: np.setdiff1d(everything, v) for k, v in drop.items()}}


VARIANTS = variant_columns()


# ---------------------------------------------------------------- history columns

def fit_price_pca(indices, quiet: bool) -> dict:
    """Top two principal components of the 22 i0 price levels (pooled rows of the given train sequences).

    The 22 i0 prices move together but not with fixed signs in every sequence, so a plain or sign-aligned mean is a
    poor summary; PC1 and PC2 are fixed weighted sums. Signs are set so the loading on i0_p0 is positive.
    """
    G, s, n = np.zeros((22, 22)), np.zeros(22), 0
    for seq in C.stream("train", indices, quiet, label="history/pca"):
        p = seq.features[:, I0_PRICE].astype(np.float64)
        G += p.T @ p
        s += p.sum(0)
        n += len(p)
    mean = s / n
    values, vectors = np.linalg.eigh(G / n - np.outer(mean, mean))
    top = vectors[:, ::-1][:, :2]
    top *= np.sign(top[0])
    return {"mean": mean, "components": top, "variance_share": values[::-1][:2] / values.sum()}


def ema(x: np.ndarray, n: int) -> np.ndarray:
    """Causal exponential moving average with time constant n rows, along axis 0.

    e[0] = x[0];  e[t] = e[t-1] + (x[t] - e[t-1]) / n.  A row's weight shrinks by a factor e every n rows, so about
    63% of the weight is on the last n rows. State: one number per column.
    """
    a = 1.0 / n
    return lfilter([a], [1.0, a - 1.0], x, axis=0, zi=(1 - a) * x[:1])[0]


def history_columns(features: np.ndarray, pca: dict) -> np.ndarray:
    """The HISTORY columns for one sequence, (rows, 17), row t computed from rows 0..t only.

    Base series (per row):
      price_pc1, price_pc2  (p - pca mean) @ PC1 / PC2, with p the 22 i0 price features of the row
      vol_bid, vol_ask      mean of i0_v0-v10 / mean of i0_v11-v21
      move                  1 if any i0 price feature differs from the previous row, else 0 (0 on row 0)
    <base>_ema<n>           ema(base, n) for n in 10, 100, 1000 rows (see ema)
    rows_since_move         log(1 + rows since the last row with move = 1), or log(1 + t) before the first move
    quiet                   1 if the four i0 trade-volume features i0_dv0-dv3 are all equal on this row. The EDA's
                            "quiet" (all four at the sequence's modal value) needs the whole sequence; this causal
                            version agreed with it on 100% of rows of 40 fit sequences (checked 2026-10-26)
    """
    x = features.astype(np.float64)
    p = x[:, I0_PRICE]
    move = np.zeros(len(x))
    move[1:] = (p[1:] != p[:-1]).any(1)
    base = np.column_stack([(p - pca["mean"]) @ pca["components"], x[:, I0_VOL_BID].mean(1),
                            x[:, I0_VOL_ASK].mean(1), move])
    t = np.arange(len(x))
    last_move = np.maximum.accumulate(np.where(move > 0, t, 0))
    quiet = (x[:, I0_DV] == x[:, I0_DV][:, :1]).all(1)
    return np.column_stack([ema(base, n) for n in SPANS] + [np.log1p(t - last_move), quiet])


def check_causal(seq, pca: dict, cut: int = 5000) -> float:
    """Max |difference| at rows 0..cut-1 between history computed on the whole sequence and on rows 0..cut-1 only."""
    return float(np.abs(history_columns(seq.features, pca)[:cut] - history_columns(seq.features[:cut], pca)).max())


def design(seq, pca: dict) -> np.ndarray:
    """[1, 112 current-row features, 17 history columns] for every row of the sequence (float64)."""
    return np.hstack([np.ones((len(seq.features), 1)), seq.features.astype(np.float64),
                      history_columns(seq.features, pca)])


# ---------------------------------------------------------------- fit, select, score

def fit(indices, design_fn, d: int, variants: dict[str, np.ndarray], quiet: bool,
        label: str = "history") -> tuple[dict, np.ndarray]:
    """Weighted ridge for every (variant, lambda), plus the column std; standardisation and solve as in analysis.linear.

    design_fn(seq) gives the full design matrix [1, columns...] with d columns; each variant is a set of its column
    indices (including 0, the intercept).
    """
    G, Gw, bw, wsum, n = np.zeros((d, d)), np.zeros((2, d, d)), np.zeros((2, d)), np.zeros(2), 0
    for seq in C.stream("train", indices, quiet, label=f"{label}/fit"):
        X = design_fn(seq)[seq.need]
        y, w = C.metric_weights(seq.targets[seq.need])
        G += X.T @ X
        n += len(X)
        for s in range(2):
            Gw[s] += X.T @ (X * w[:, s:s + 1])
            bw[s] += X.T @ (w[:, s] * y[:, s])
            wsum[s] += w[:, s].sum()
    mu = G[0, 1:] / n
    sd = np.sqrt(np.maximum(np.diag(G)[1:] / n - mu ** 2, 0))
    sd[sd < 1e-8] = 1.0
    T = np.eye(d)                                       # [1, z] = [1, x] @ T with z = (x - mu) / sd
    T[0, 1:] = -mu / sd
    T[1:, 1:] = np.diag(1 / sd)
    models = {}
    for name, cols in variants.items():
        Tc = T[np.ix_(cols, cols)]
        penalty = np.eye(len(cols))
        penalty[0, 0] = 0                               # the intercept is not penalised
        for lam in LAMBDAS:
            W = np.zeros((d, 2))                        # raw-feature coefficients, zero outside the variant
            for s in range(2):
                A = Tc.T @ Gw[s][np.ix_(cols, cols)] @ Tc / wsum[s] + lam * penalty
                W[cols, s] = Tc @ np.linalg.solve(A, Tc.T @ bw[s][cols] / wsum[s])
            models[(name, lam)] = W
    return models, sd


def select(models: dict, indices, design_fn, quiet: bool, label: str = "history") -> dict:
    keys = list(models)
    Wall = np.hstack([models[k] for k in keys])
    accs = {k: GlobalAccumulator() for k in keys}
    for seq in C.stream("train", indices, quiet, label=f"{label}/select"):
        P = (design_fn(seq) @ Wall).astype(np.float32)
        for i, k in enumerate(keys):
            accs[k].add(seq.targets, P[:, 2 * i:2 * i + 2], seq.need)
    return {k: a.result() for k, a in accs.items()}


def score(split: str, indices, W: np.ndarray, masks: tuple[str, ...], design_fn, names: list[str], quiet: bool,
          label: str = "history"):
    """Official accumulator results per (variant, mask), and per-sequence moment sums per mask for the bootstrap.

    W holds the variants' coefficients side by side (2 columns each, in the order of names)."""
    accs = {(v, m): GlobalAccumulator() for v in names for m in masks}
    sums = {m: [] for m in masks}
    for seq in C.stream(split, indices, quiet, label=f"{label}/{split}"):
        P = (design_fn(seq) @ W).astype(np.float32).reshape(len(seq.features), len(names), 2)
        for m in masks:
            mask = seq.need & seq.scored if m == "scored" else seq.need
            for i, v in enumerate(names):
                accs[(v, m)].add(seq.targets, P[:, i], mask)
            sums[m].append(sequence_moments(seq.targets, P, mask))
    return {k: a.result() for k, a in accs.items()}, {m: np.array(s) for m, s in sums.items()}


def bootstrap(sums: np.ndarray, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """WP of every variant on the full sample (variants,) and on n_boot resamples of sequences (n_boot, variants).

    sums is (sequences, variants, 2, 6); every variant is scored on the same resamples, so differences are paired."""
    n = len(sums)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(np.float64)
    boot = pooled_wp(np.einsum("bn,nk->bk", counts, sums.reshape(n, -1)).reshape(n_boot, *sums.shape[1:]))
    return pooled_wp(sums.sum(0)), boot


def bootstrap_drops(sums: np.ndarray, n_boot: int, seed: int) -> dict:
    """Paired bootstrap over sequences of WP(full) - WP(variant); sums is (sequences, variants, 2, 6)."""
    point, boot = bootstrap(sums, n_boot, seed)
    full = list(VARIANTS).index("full")
    out = {}
    for i, v in enumerate(VARIANTS):
        diff = boot[:, full] - boot[:, i]
        out[v] = {"drop": point[full] - point[i], "ci95": np.quantile(diff, [0.025, 0.975]),
                  "share_resamples_drop_le_0": float((diff <= 0).mean())}
    return out


def main() -> None:
    parser = C.base_parser(__doc__)
    parser.add_argument("--n-fit", type=int, default=1000, help="fit sequences from folds 2-4")
    parser.add_argument("--n-select", type=int, default=200, help="lambda-selection sequences from fold 1")
    parser.add_argument("--n-pca", type=int, default=100, help="first n fit sequences used for the i0 price PCA")
    parser.add_argument("--valid-limit", type=int, help="score on a seeded subset of valid (default: all)")
    parser.add_argument("--holdout-limit", type=int, help="score on a seeded subset of fold 0 (default: all)")
    parser.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples of sequences")
    args = parser.parse_args()
    started = time.time()
    fit_idx = C.sample_indices("train", args.n_fit, args.seed, only_folds=(2, 3, 4))
    sel_idx = C.sample_indices("train", args.n_select, args.seed, only_folds=(1,))
    train, valid = SequenceFile("train"), SequenceFile("valid")
    holdout = set(C.folds()[0])
    hold_idx = select_indices(len(train), args.holdout_limit, exclude=set(range(len(train))) - holdout, seed=args.seed)
    valid_idx = select_indices(len(valid), args.valid_limit, seed=args.seed)

    pca = fit_price_pca(fit_idx[:args.n_pca], args.quiet)
    causal = max(check_causal(train.read(int(i)), pca) for i in fit_idx[:3])
    design_fn = lambda seq: design(seq, pca)
    models, sd = fit(fit_idx, design_fn, len(NAMES), VARIANTS, args.quiet)
    selection = select(models, sel_idx, design_fn, args.quiet)
    lam = {v: max(LAMBDAS, key=lambda l: selection[(v, l)]["weighted_pearson"]) for v in VARIANTS}
    W = np.hstack([models[(v, lam[v])] for v in VARIANTS])

    res_valid, sums_valid = score("valid", valid_idx, W, ("scored", "all"), design_fn, list(VARIANTS), args.quiet)
    res_hold, sums_hold = score("train", hold_idx, W, ("all",), design_fn, list(VARIANTS), args.quiet)
    boot = {"valid_all": bootstrap_drops(sums_valid["all"], args.n_boot, args.seed),
            "holdout_fold0_all": bootstrap_drops(sums_hold["all"], args.n_boot, args.seed)}
    check = max(abs(pooled_wp(sums_valid["all"].sum(0))[i] - res_valid[(v, "all")]["weighted_pearson"])
                for i, v in enumerate(VARIANTS))

    def brief(r: dict) -> dict:
        return {k: r[k] for k in ("weighted_pearson", "t0", "t1")}

    results = {v: {"lambda": lam[v], "n_columns": len(VARIANTS[v]) - 1,
                   "valid_all": brief(res_valid[(v, "all")]), "holdout_fold0_all": brief(res_hold[(v, "all")]),
                   "valid_scored": brief(res_valid[(v, "scored")]),
                   "drop_vs_full": {k: b[v] for k, b in boot.items()}} for v in VARIANTS}
    full = models[("full", lam["full"])]
    if not args.quiet:
        print(f"{'model':22s} {'lambda':>7s} {'valid all':>10s} {'holdout':>9s} {'scored':>8s}   "
              f"drop vs full: valid all [95% CI] | holdout [95% CI]")
        for v, r in results.items():
            d = r["drop_vs_full"]
            print(f"{v:22s} {r['lambda']:7.0e} {r['valid_all']['weighted_pearson']:10.4f} "
                  f"{r['holdout_fold0_all']['weighted_pearson']:9.4f} {r['valid_scored']['weighted_pearson']:8.4f}   "
                  + " | ".join(f"{d[k]['drop']:+.4f} [{d[k]['ci95'][0]:+.4f}, {d[k]['ci95'][1]:+.4f}]"
                               for k in ("valid_all", "holdout_fold0_all")))
    out = {
        "provenance": C.provenance(args, {"fit_folds_2_4": fit_idx, "select_fold_1": sel_idx,
                                          "pca_first_fit_sequences": fit_idx[:args.n_pca]}),
        "scored_on": {"valid_sequences": len(valid_idx), "holdout_fold0_sequences": len(hold_idx)},
        "references": {"current_row_ridge": CURRENT_ROW_RIDGE, "baseline_gru": BASELINE},
        "history_columns": HISTORY, "spans_rows": SPANS,
        "groups": {"features": {g: [C.NAMES[j] for j in r] for g, r in FEATURE_GROUPS.items()},
                   "history": HISTORY_GROUPS},
        "price_pca": {"variance_share_pc1_pc2": pca["variance_share"],
                      "loadings": {f"pc{k + 1}": dict(zip(C.NAMES[I0_PRICE], pca["components"][:, k]))
                                   for k in range(2)}},
        "checks": {"causality_max_abs_diff": causal, "bootstrap_sums_vs_official_accumulator_max_abs_diff": check},
        "lambda_selection_fold1_all": {f"{v}/lambda={l}": selection[(v, l)]["weighted_pearson"]
                                       for v in VARIANTS for l in LAMBDAS},
        "results": results,
        "full_model_history_coefficients_per_std": {h: full[NAMES.index(h)] * sd[NAMES.index(h) - 1] for h in HISTORY},
        "bootstrap": {"resamples": args.n_boot, "unit": "sequence", "paired": True,
                      "drop": "WP(full) - WP(variant); for current_row it is the gain from history"},
        "seconds": time.time() - started,
    }
    C.write_json("history", out)


if __name__ == "__main__":
    main()
