"""Which future quantities are worth a head? Candidates for the aux-target screen.

    python -m analysis.aux_candidates        # ~4 min, < 1.5 GB -> reports/eda/aux_candidates.json

Sequences: folds 1-4 minus the 1,000 training sequences of gru_small (seed 42), so neither the screen's training data
nor its judges (valid, fold 0) are looked at, and A3's predictions here are out of sample. For each candidate c:
  r_t0, r_t1      |y|-weighted correlation with the targets, the metric's weights
  res_t0, res_t1  the same with what A3 leaves unexplained (y minus A3's prediction after a scale and offset fit):
                  does c know something A3 does not?
  r2              R2 of a ridge on the current row, fit on half the sequences, scored on the other half: is c predictable?
Plus the correlations between candidates, to drop twins, and the sign groups of the 22 i0 price columns.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

from analysis.common import FOLDS, ROOT, provenance, stream, write_json
from connectome.data import SequenceFile, select_indices
from training.aux_targets import book_events, sequence_targets

A3 = ROOT / "training" / "runs" / "gru_small_20261026_164139"
CANDIDATES = ["a_ev1", "a_ev3", "a_ev10", "a_ev30", "b_ev1", "b_ev3", "b_ev10", "b_ev30",
              "a_row50", "a_row200", "a_row400", "b_row50", "b_row200", "b_row400",
              "moves_row100", "trades_row100", "volume_row100", "flow_row100"]


def weighted_corr(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    total = w.sum()
    xc, yc = x - (w * x).sum() / total, y - (w * y).sum() / total
    return float((w * xc * yc).sum() / np.sqrt((w * xc * xc).sum() * (w * yc * yc).sum() + 1e-30))


def ridge_r2(X: np.ndarray, y: np.ndarray, fit: np.ndarray, lam: float = 1e-3) -> float:
    mean, std = X[fit].mean(0), X[fit].std(0) + 1e-6
    Z = np.c_[(X - mean) / std, np.ones(len(X))]
    A = Z[fit].T @ Z[fit] + lam * fit.sum() * np.eye(Z.shape[1])
    beta = np.linalg.solve(A, Z[fit].T @ y[fit])
    rest = ~fit
    residual = y[rest] - Z[rest] @ beta
    return float(1 - (residual ** 2).sum() / ((y[rest] - y[fit].mean()) ** 2).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences", type=int, default=150)
    parser.add_argument("--stride", type=int, default=5, help="keep every n-th row (rows of one sequence are close twins)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    file = SequenceFile("train")
    cfg = yaml.safe_load((ROOT / "training" / "configs" / "gru_small.yaml").read_text())
    holdout = json.loads(FOLDS.read_text())["folds"][0]
    a3_train = select_indices(len(file), cfg["data"]["train_sequences"], holdout, cfg["seed"])
    pool = np.setdiff1d(np.arange(len(file)), np.r_[a3_train, holdout])
    picks = np.sort(np.random.default_rng(args.seed).choice(pool, args.sequences, replace=False))

    session = ort.InferenceSession(str(A3 / "model.onnx"), providers=["CPUExecutionProvider"])
    state = {i.name: np.zeros((i.shape[0], 1, i.shape[2]), dtype=np.float32) for i in session.get_inputs() if i.name != "features"}
    keep = {k: [] for k in ("c", "y", "p", "x", "seq")}
    sign = np.zeros((22, 22))
    for i, seq in enumerate(stream("train", picks, label="candidates")):
        values, valid = sequence_targets(seq.features, CANDIDATES)
        prediction = session.run(None, {"features": seq.features[None], **state})[0][0]
        rows = np.flatnonzero(seq.need & valid.all(1))[::args.stride]
        keep["c"].append(values[rows].astype(np.float32))
        keep["y"].append(seq.targets[rows])
        keep["p"].append(prediction[rows])
        keep["x"].append(seq.features[rows])
        keep["seq"].append(np.full(len(rows), i, np.int32))
        change = np.sign(np.diff(seq.features[:, :22].astype(np.float64), axis=0))
        change = change[book_events(seq.features)[1:]]
        sign += change.T @ change / max(len(change), 1) / len(picks)
    C, Y, P, X, S = (np.concatenate(keep[k]) for k in ("c", "y", "p", "x", "seq"))
    Y = np.clip(Y, -2, 2)
    P = np.clip(P, -2, 2)
    fit = S % 2 == 0
    table = {}
    w0, w1 = np.abs(Y[:, 0]), np.abs(Y[:, 1])
    res = [Y[:, k] - np.polyval(np.polyfit(P[:, k], Y[:, k], 1, w=np.sqrt(np.abs(Y[:, k]))), P[:, k]) for k in (0, 1)]
    for j, name in enumerate(CANDIDATES):
        c = np.clip(C[:, j], *np.percentile(C[:, j], [0.05, 99.95]))
        table[name] = {"r_t0": weighted_corr(c, Y[:, 0], w0), "r_t1": weighted_corr(c, Y[:, 1], w1),
                       "res_t0": weighted_corr(c, res[0], w0), "res_t1": weighted_corr(c, res[1], w1),
                       "r2": ridge_r2(X.astype(np.float64), c.astype(np.float64), fit),
                       "std": float(C[:, j].std()), "mean": float(C[:, j].mean())}
        print(f"{name:15s} " + " ".join(f"{k} {v:+.3f}" for k, v in table[name].items() if k not in ("std", "mean")))
    a3_wp = [weighted_corr(P[:, k], Y[:, k], np.abs(Y[:, k])) for k in (0, 1)]
    print("A3 on these rows", np.round(a3_wp, 4), "rows", len(Y))
    corr = np.corrcoef(np.clip(C, *np.percentile(C, [0.05, 99.95], axis=0)).T)
    write_json("aux_candidates", {
        "provenance": provenance(args, {"train": picks}), "rows": len(Y), "a3_wp_t0_t1": a3_wp,
        "candidates": table, "names": CANDIDATES, "correlation": corr.tolist(), "price_sign_correlation": sign.tolist()})


if __name__ == "__main__":
    main()
