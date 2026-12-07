"""Does the model's prediction lag the truth? Gate of the prediction-delay test.

    python -m analysis.lag_profile          # ~2 min, < 1 GB -> reports/eda/lag_profile.json, figures/lag_profile.png
    python -m analysis.lag_profile --run training/runs/gru_h128_ep6_20261027_175359 --out lag_profile_ep6

Model: the A3-scale control of the aux screen (gru_small_aux_ctrl_s42, final weights), run statefully from row 0 on
the 300 valid sequences of analysis.structure / analysis.partners (seed 0). Required rows only.

(a) Lag profile: for k = -K..K, the weighted Pearson of pred(t) with y(t + k), pooled over sequences exactly like the
    metric (clipped at 2, weights |y(t + k)|), on pairs where rows t and t + k are both required. A peak at k < 0
    means the prediction matches the truth of k rows earlier: it lags. Bootstrap over sequences for the peak's place.
    Reference: y(t) itself in place of pred(t) (a perfect lag-0 prediction; peak 1 at k = 0 by construction).
(b) Jump response: at rows t where y changes by >= 1 tick (tick = the sequence's smallest nonzero |target|), with
    t - 1 required and t + H - 1 in the sequence: the move of pred over the next H rows is M = pred(t + H - 1) -
    pred(t - 1), and the half-response is the first j in 0..H-1 with (pred(t + j) - pred(t - 1)) * sign(M) >= |M| / 2
    (j = 0: half of the move is already there on the jump row). The same for y in place of pred (the reference: not 0
    in general, because y jumps again inside H rows). "Isolated" jumps have no other change of that target in the
    next H - 1 rows, so their reference is exactly 0. Also the mean step response, (pred(t + j) - pred(t - 1)) /
    (y(t) - y(t - 1)) for j = -10..H-1, of isolated jumps.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort

from analysis.common import INK2, MUTED, ROOT, TRAIN, VALID, plt, provenance, sample_indices, save_figure, stream, \
    write_json
from connectome.evaluate import pooled_wp, sequence_moments

CONTROL = ROOT / "training" / "runs" / "laptop_20261104_aux" / "runs" / "gru_small_aux_ctrl_s42_20261104_102712"
TARGETS = ("t0", "t1")
BEFORE = 10                                     # rows of the step response before the jump


def lag_sums(y: np.ndarray, p: np.ndarray, need: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """(lags, 2, 6) metric moments of p(t) against y(t + k), on pairs with both rows required."""
    n = len(y)
    out = np.empty((len(lags), 2, 6))
    for i, k in enumerate(lags):
        t = np.arange(max(0, -k), min(n, n - k))
        t = t[need[t] & need[t + k]]
        out[i] = sequence_moments(y[t + k], p[t], np.ones(len(t), bool))
    return out


def corr_by_target(sums: np.ndarray) -> np.ndarray:
    """(..., 2, 6) summed moments -> (..., 2) pooled weighted Pearson per target."""
    return np.stack([pooled_wp(sums[..., [s], :]) for s in range(2)], -1)


def half_response(traj: np.ndarray) -> np.ndarray:
    """First j with traj[:, j] * sign(M) >= |M| / 2, M = traj[:, -1]; traj is the move from the row before the jump."""
    final = traj[:, -1:]
    reached = traj * np.sign(final) >= np.abs(final) / 2
    return reached.argmax(1)


def jumps(y: np.ndarray, p: np.ndarray, need: np.ndarray, horizon: int) -> list[dict]:
    """Per target: half-responses of pred and of y at every >= 1-tick jump, isolated flags and step responses."""
    nonzero = np.abs(y[y != 0])
    unit = nonzero.min() if len(nonzero) else np.inf
    n = len(y)
    out = []
    for s in range(2):
        d = np.diff(y[:, s].astype(np.float64), prepend=np.nan)
        t = np.flatnonzero((np.abs(d) >= 0.5 * unit) & need & np.r_[False, need[:-1]])
        t = t[(t + horizon <= n) & (t >= BEFORE)]
        rows = t[:, None] + np.arange(horizon)
        base_p, base_y = p[t - 1, s, None], y[t - 1, s, None].astype(np.float64)
        traj_p, traj_y = p[rows, s] - base_p, y[rows, s] - base_y
        changed = np.abs(np.diff(y[rows, s], axis=1)) > 0
        isolated = ~changed.any(1)
        step = (p[t[:, None] + np.arange(-BEFORE, horizon), s] - base_p) / d[t, None]
        out.append({"j_pred": half_response(traj_p), "j_ref": half_response(traj_y), "isolated": isolated,
                    "agree": np.sign(traj_p[:, -1]) == np.sign(d[t]), "step_sum": step[isolated].sum(0),
                    "n": len(t), "n_isolated": int(isolated.sum())})
    return out


def describe_j(j: np.ndarray, seq: np.ndarray, n_seq: int, rng: np.random.Generator, n_boot: int) -> dict:
    """Mean (95% CI, bootstrap over sequences), median, quantiles and shares of half-responses."""
    if not len(j):
        return {"events": 0}
    count = np.bincount(seq, minlength=n_seq).astype(float)
    total = np.bincount(seq, weights=j.astype(float), minlength=n_seq)
    weights = rng.multinomial(n_seq, np.full(n_seq, 1 / n_seq), size=n_boot)
    boot = (weights @ total) / np.maximum(weights @ count, 1)
    return {"events": len(j), "mean": j.mean(), "ci95": np.quantile(boot, [0.025, 0.975]), "median": np.median(j),
            "q75": np.quantile(j, 0.75), "q90": np.quantile(j, 0.9),
            "share_j0": (j == 0).mean(), "share_le1": (j <= 1).mean()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=str(CONTROL), help="run directory with model.onnx [the A3 aux control]")
    parser.add_argument("--n-valid", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-lag", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", default="lag_profile", help="name of the JSON and figure [%(default)s]")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    run = Path(args.run)
    picks = sample_indices("valid", args.n_valid, args.seed)
    lags = np.arange(-args.max_lag, args.max_lag + 1)
    session = ort.InferenceSession(str(run / "model.onnx"), providers=["CPUExecutionProvider"])
    state = {i.name: np.zeros((i.shape[0], 1, i.shape[2]), np.float32) for i in session.get_inputs() if i.name != "features"}

    sums_pred, sums_ref = [], []
    events = [{k: [] for k in ("j_pred", "j_ref", "isolated", "agree", "seq")} for _ in range(2)]
    step_sum = [np.zeros(BEFORE + args.horizon) for _ in range(2)]
    for i, seq in enumerate(stream("valid", picks, quiet=args.quiet, label="lag profile")):
        pred = session.run(None, {"features": seq.features[None], **state})[0][0]
        sums_pred.append(lag_sums(seq.targets, pred, seq.need, lags))
        sums_ref.append(lag_sums(seq.targets, seq.targets, seq.need, lags))
        for s, ev in enumerate(jumps(seq.targets, pred, seq.need, args.horizon)):
            for k in ("j_pred", "j_ref", "isolated", "agree"):
                events[s][k].append(ev[k])
            events[s]["seq"].append(np.full(ev["n"], i))
            step_sum[s] += ev["step_sum"]
    sums_pred, sums_ref = np.array(sums_pred), np.array(sums_ref)           # (sequences, lags, 2, 6)

    rng = np.random.default_rng(0)
    n_seq = len(picks)
    corr = corr_by_target(sums_pred.sum(0))                                  # (lags, 2)
    corr_ref = corr_by_target(sums_ref.sum(0))
    weights = rng.multinomial(n_seq, np.full(n_seq, 1 / n_seq), size=args.n_boot)
    boot = corr_by_target(np.einsum("bn,nlsm->blsm", weights, sums_pred))  # (boots, lags, 2)
    zero = int(np.flatnonzero(lags == 0)[0])
    profile = {}
    for s, name in enumerate(TARGETS):
        peak = int(np.argmax(corr[:, s]))
        boot_peak = lags[np.argmax(boot[:, :, s], 1)]
        gain = boot[:, peak, s] - boot[:, zero, s]
        profile[name] = {
            "peak_k": int(lags[peak]), "corr_at_peak": corr[peak, s], "corr_at_0": corr[zero, s],
            "peak_minus_0": corr[peak, s] - corr[zero, s], "peak_minus_0_ci95": np.quantile(gain, [0.025, 0.975]),
            "bootstrap_peak_k": {str(k): float((boot_peak == k).mean()) for k in np.unique(boot_peak)},
            "corr_by_k": {str(k): corr[i, s] for i, k in enumerate(lags)},
            "reference_by_k": {str(k): corr_ref[i, s] for i, k in enumerate(lags)},
            "corr_minus_corr0_ci95_by_k": {str(k): np.quantile(boot[:, i, s] - boot[:, zero, s], [0.025, 0.975])
                                            for i, k in enumerate(lags) if abs(k) <= 5},
        }

    response = {}
    for s, name in enumerate(TARGETS):
        ev = {k: np.concatenate(v) for k, v in events[s].items()}
        iso = ev["isolated"]
        response[name] = {
            "all": {"pred": describe_j(ev["j_pred"], ev["seq"], n_seq, rng, args.n_boot),
                    "reference": describe_j(ev["j_ref"], ev["seq"], n_seq, rng, args.n_boot),
                    "excess_mean": ev["j_pred"].mean() - ev["j_ref"].mean(),
                    "share_pred_move_with_jump": ev["agree"].mean()},
            "isolated": {"pred": describe_j(ev["j_pred"][iso], ev["seq"][iso], n_seq, rng, args.n_boot),
                         "reference": describe_j(ev["j_ref"][iso], ev["seq"][iso], n_seq, rng, args.n_boot),
                         "share_pred_move_with_jump": ev["agree"][iso].mean(),
                         "share_of_jumps": iso.mean()},
            "step_response_isolated": {str(j): v for j, v in zip(range(-BEFORE, args.horizon),
                                                                  step_sum[s] / max(iso.sum(), 1))},
        }

    gate_lag = all(profile[n]["peak_k"] == 0 for n in TARGETS)
    gate_response = all(response[n]["all"]["pred"]["mean"] <= 1 for n in TARGETS)
    verdict = "no lag: delay test dropped" if gate_lag and gate_response else "lag found: continue to Step B"
    write_json(args.out, {
        "provenance": provenance(args, {"valid": picks}), "run": run.name,
        "gate": {"rule": "stop if the peak is at k = 0 for both targets and the mean half-response <= 1 row",
                 "peak_at_0_both": gate_lag, "half_response_le1_both": gate_response, "verdict": verdict},
        "lag_profile": profile, "jump_response": response,
    })
    print(f"verdict: {verdict}")
    for name in TARGETS:
        a, r = response[name]["all"], response[name]["isolated"]
        print(f"  {name}: peak k {profile[name]['peak_k']:+d} ({profile[name]['peak_minus_0']:+.4f} over k = 0); "
              f"half-response all {a['pred']['mean']:.2f} (ref {a['reference']['mean']:.2f}, {a['pred']['events']} jumps), "
              f"isolated {r['pred']['mean']:.2f} ({r['pred']['events']})")

    pyplot = plt()
    fig, axes = pyplot.subplots(1, 2, figsize=(9, 3.2))
    for s, (name, color) in enumerate(zip(TARGETS, (TRAIN, VALID))):
        axes[0].plot(lags, corr[:, s], color=color, label=name)
        axes[0].plot(lags, corr_ref[:, s] * corr[zero, s], color=color, lw=1, ls=":", alpha=0.7)
        step = np.array(list(response[name]["step_response_isolated"].values()))
        axes[1].plot(np.arange(-BEFORE, args.horizon), step, color=color, label=name)
    axes[0].axvline(0, color=MUTED, lw=0.8)
    axes[0].set(title="pred(t) vs y(t + k)", xlabel="k (rows; < 0: prediction lags)", ylabel="weighted Pearson")
    axes[0].text(0.02, 0.03, "dotted: y's own profile, scaled to pred's value at k = 0", transform=axes[0].transAxes,
                 fontsize=7, color=INK2)
    axes[1].axvline(0, color=MUTED, lw=0.8)
    axes[1].set(title="mean step response, isolated jumps", xlabel="rows after the jump",
                ylabel="pred move / y jump")
    axes[1].legend()
    save_figure(fig, args.out)


if __name__ == "__main__":
    main()
