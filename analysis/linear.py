"""Ridge baseline on the current row only, scored with the official metric.

    python -m analysis.linear                                    # fit 1000 seq (folds 2-4), select on 200 (fold 1)
    python -m analysis.linear --n-fit 300 --valid-limit 200 --holdout-limit 200   # quick run

- Inputs: the 112 features of the current row, standardised (mean/std of the fit sample), plus an intercept.
- One model per target; targets clipped to [-2, 2] as in the metric. Two variants: unweighted least squares
  and |y|-weighted least squares (mirrors the metric's weights).
- Closed form: X'WX and X'Wy are accumulated one sequence at a time over all required rows of the fit
  sequences, so no rows are subsampled and memory stays flat.
- Lambda is chosen per variant on fold-1 sequences (mask "all"); the valid mask and fold 0 are not used for
  any choice.
- Scoring uses connectome.evaluate.score (official GlobalAccumulator) with batch_size=1: full valid (scored and
  all required rows) and full train fold 0 (holdout), one sequence in memory at a time.
- Mask diagnostic (see mask_diagnostic): the weighted model on placebo masks with the same per-sequence
  scored counts, to tell whether scored rows are easier because of which rows or which sequences.
Writes reports/eda/linear.json.
"""
from __future__ import annotations

import time

import numpy as np

from analysis import common as C
from connectome import evaluate
from connectome.data import SequenceFile, select_indices
from utils import GlobalAccumulator

LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
VARIANTS = ("unweighted", "weighted")
BASELINE = {"valid_scored": 0.617052, "valid_all": 0.440156, "source": "organiser GRU, reports/experiment_log.md"}


def augmented(features: np.ndarray) -> np.ndarray:
    return np.hstack([np.ones((len(features), 1)), features.astype(np.float64)])


def fit(indices, quiet: bool) -> dict:
    d = 113
    G = {"unweighted": np.zeros((d, d)), "weighted": np.zeros((2, d, d))}
    b = {"unweighted": np.zeros((2, d)), "weighted": np.zeros((2, d))}
    wsum = {"unweighted": 0.0, "weighted": np.zeros(2)}
    for seq in C.stream("train", indices, quiet, label="linear/fit"):
        X = augmented(seq.features[seq.need])
        y, w = C.metric_weights(seq.targets[seq.need])
        G["unweighted"] += X.T @ X
        b["unweighted"] += (X.T @ y).T
        wsum["unweighted"] += len(X)
        for s in range(2):
            G["weighted"][s] += X.T @ (X * w[:, s:s + 1])
            b["weighted"][s] += X.T @ (w[:, s] * y[:, s])
            wsum["weighted"][s] += w[:, s].sum()
    n = wsum["unweighted"]
    mu = G["unweighted"][0, 1:] / n
    sd = np.sqrt(np.maximum(np.diag(G["unweighted"])[1:] / n - mu ** 2, 0))
    sd[sd < 1e-8] = 1.0
    T = np.eye(d)                                    # [1, z] = [1, x] @ T with z = (x - mu) / sd
    T[0, 1:] = -mu / sd
    T[1:, 1:] = np.diag(1 / sd)
    penalty = np.eye(d)
    penalty[0, 0] = 0                                # the intercept is not penalised
    models = {}
    for variant in VARIANTS:
        for lam in LAMBDAS:
            W = np.zeros((d, 2))
            Wz = np.zeros((d, 2))
            for s in range(2):
                Gs = G[variant] if variant == "unweighted" else G[variant][s]
                total = wsum[variant] if variant == "unweighted" else wsum[variant][s]
                A = T.T @ Gs @ T / total + lam * penalty
                Wz[:, s] = np.linalg.solve(A, T.T @ b[variant][s] / total)
                W[:, s] = T @ Wz[:, s]               # back to raw-feature coefficients
            models[(variant, lam)] = {"W": W, "Wz": Wz}
    return models


def select(models: dict, indices, quiet: bool) -> dict:
    keys = list(models)
    Wall = np.hstack([models[k]["W"] for k in keys])           # (113, 2 * n_models)
    accs = {k: GlobalAccumulator() for k in keys}
    for seq in C.stream("train", indices, quiet, label="linear/select"):
        P = augmented(seq.features) @ Wall
        for i, k in enumerate(keys):
            accs[k].add(seq.targets, P[:, 2 * i:2 * i + 2].astype(np.float32), seq.need)
    return {k: a.result() for k, a in accs.items()}


def mask_diagnostic(W: np.ndarray, indices, quiet: bool, seed: int) -> dict:
    """Why are scored rows easier: which rows (within sequences) or which sequences (pooling weights)?

    Scores the model on the real mask and on placebo masks that keep each sequence's scored count:
    "shifted" rolls the scored pattern by half the required rows (keeps its clumping, breaks alignment with
    the content), "random" draws rows independently with the sequence's scored share. If placebos score like
    "all", the advantage comes from which rows are picked; if they score like "scored", from sequence weights.
    """
    rng = np.random.default_rng(seed)
    accs = {m: GlobalAccumulator() for m in ("scored", "all", "shifted", "random")}
    for seq in C.stream("valid", indices, quiet, label="linear/masks"):
        pred = (augmented(seq.features) @ W).astype(np.float32)
        req = seq.scored[seq.need]
        placebo = {"shifted": np.roll(req, len(req) // 2), "random": rng.random(len(req)) < req.mean()}
        masks = {"scored": seq.need & seq.scored, "all": seq.need}
        for name, m in placebo.items():
            full = np.zeros_like(seq.need)
            full[seq.need] = m
            masks[name] = full
        for name, m in masks.items():
            accs[name].add(seq.targets, pred, m)
    return {m: {k: r[k] for k in ("weighted_pearson", "t0", "t1", "selected_rows")}
            for m, r in ((m, a.result()) for m, a in accs.items())}


def main() -> None:
    parser = C.base_parser(__doc__)
    parser.add_argument("--n-fit", type=int, default=1000, help="fit sequences from folds 2-4")
    parser.add_argument("--n-select", type=int, default=200, help="lambda-selection sequences from fold 1")
    parser.add_argument("--valid-limit", type=int, help="score on a seeded subset of valid (default: all)")
    parser.add_argument("--holdout-limit", type=int, help="score on a seeded subset of fold 0 (default: all)")
    args = parser.parse_args()
    started = time.time()
    fit_idx = C.sample_indices("train", args.n_fit, args.seed, only_folds=(2, 3, 4))
    sel_idx = C.sample_indices("train", args.n_select, args.seed, only_folds=(1,))
    train, valid = SequenceFile("train"), SequenceFile("valid")
    holdout = set(C.folds()[0])
    hold_idx = select_indices(len(train), args.holdout_limit, exclude=set(range(len(train))) - holdout, seed=args.seed)
    valid_idx = select_indices(len(valid), args.valid_limit, seed=args.seed)

    models = fit(fit_idx, args.quiet)
    selection = select(models, sel_idx, args.quiet)
    best = {v: max((k for k in selection if k[0] == v), key=lambda k: selection[k]["weighted_pearson"])
            for v in VARIANTS}

    results = {}
    for variant, key in best.items():
        W = models[key]["W"].astype(np.float32)

        def predict_batch(features: np.ndarray, W=W) -> np.ndarray:
            return features @ W[1:] + W[0]

        res_valid = evaluate.score(valid, valid_idx, predict_batch, batch_size=1, progress=False)
        res_hold = evaluate.score(train, hold_idx, predict_batch, batch_size=1, masks=("all",), progress=False)
        results[variant] = {"lambda": key[1], "valid_scored": res_valid["scored"], "valid_all": res_valid["all"],
                            "holdout_fold0_all": res_hold["all"]}
        if not args.quiet:
            print(f"{variant} (lambda={key[1]}): valid {evaluate.summary(res_valid)}  |  "
                  f"holdout {evaluate.summary(res_hold)}", flush=True)
        Wz = models[key]["Wz"]
        results[variant]["top_standardised_coefficients"] = {
            f"t{s}": [[C.NAMES[j], Wz[j + 1, s]] for j in np.argsort(-np.abs(Wz[1:, s]))[:15]] for s in range(2)}
        results[variant]["coefficients_raw"] = {"intercept": W[0], "features": W[1:].T}

    out = {
        "provenance": C.provenance(args, {"fit_folds_2_4": fit_idx, "select_fold_1": sel_idx}),
        "scored_on": {"valid_sequences": len(valid_idx), "holdout_fold0_sequences": len(hold_idx)},
        "baseline_gru": BASELINE,
        "lambda_selection_fold1_all": {f"{v}/lambda={lam}": {"wp": r["weighted_pearson"], "t0": r["t0"], "t1": r["t1"]}
                                       for (v, lam), r in selection.items()},
        "results": results,
        "mask_diagnostic_weighted_model_valid": mask_diagnostic(models[best["weighted"]]["W"], valid_idx,
                                                                args.quiet, args.seed),
        "seconds": time.time() - started,
    }
    C.write_json("linear", out)


if __name__ == "__main__":
    main()
