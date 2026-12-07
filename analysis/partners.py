"""Ensemble partners: do different models add more than a second seed, and could a per-regime choice help?

    python -m analysis.partners                  # predict (cached) + all steps, 300 valid sequences
    python -m analysis.partners --n 50 --n-boot 200   # quick look

Nothing is trained. Every model is scored only on sequences it never trained on:
- Group F (full scale, train folds 1-4): anchor gru_h128_ep6, seed partner gru_h128_ep6_seed43; on valid, masks all and
  scored.
- Group A (A3 scale, 1,000 train sequences): anchor gru_small (A3), seed partner gru_small_seed43; on valid, mask all and
  scored; compared only within the group.
- plusvalid / alldata runs trained on valid (and fold 0): excluded, except a second check of the best Group F partners
  next to plusvalid_ep6 on fold 0 minus its check-ups (Group F never saw fold 0).
Sample: the 300 valid sequences of analysis.structure (select_indices(1873, 300, seed 0)). The runs' best.pt were picked
on 300 seed-42 valid check-up sequences, which overlap this sample (≈ 50 sequences): the same slight optimism for all.

Predictions (required rows only) are cached in reports/eda/partners_cache/ (git-ignored, ≈ 1 GB), so reruns skip
inference. Per group the script stores per-sequence cross moments, split by rows < 1,000 / ≥ 1,000 and by mask: Σw, Σwy,
Σwy², Σw p_i, Σw y p_i, Σw p_i p_j (w = |clip(y)|). Any weighted average of the group's models, with weights that may
depend on the sequence's regime or the row segment, is then scored exactly up to the metric's clipping of the averaged
prediction; final numbers (step 1 tables, best combinations) are recomputed exactly with clipping.

Steps:
1. Partner values: anchor + M (equal weights) vs anchor alone and vs anchor + its second seed, paired bootstrap over
   sequences (2,000), with corr(anchor, M) and M alone; best 3- and 4-member equal-weight averages.
2. Ceilings for the top partners (they use the targets): best of the two models per sequence; per regime (tick unit,
   activity quartile, volatility quartile, rows < 1,000 vs the rest) the better model, and the best weight.
3. Only if a ceiling beats the best equal-weight pair by more than +0.003: a gate on past information (weights per
   observable regime chosen on one half of the sequences, tested on the other, both ways round).
Writes reports/eda/partners.json.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from analysis import common as C
from connectome.data import SequenceFile, select_indices
from connectome.evaluate import pooled_wp
from utils import METRIC_CLIP
from validation.common import batched_predictor, onnx_session
from validation.compare import fold0_rest_indices, paired_bootstrap

RUNS = C.ROOT / "training" / "runs"
CACHE = C.OUT / "partners_cache"
GROUPS = {
    "F": {"ep6": "gru_h128_ep6_20261027_175359", "ep6_seed43": "gru_h128_ep6_seed43_20261028_231936",
          "b2": "gru_h128_20261027_103308", "seed43": "gru_h128_seed43_20261027_155743",
          "ep6_drop01": "gru_h128_ep6_drop01_20261028_183831", "drop01": "gru_h128_drop01_20261028_165602",
          "wmse": "gru_h128_wmse_20261027_155750", "b256": "gru_h128_b256_20261028_165617",
          "h160": "gru_h160_20261027_215108", "l3": "gru_h128_l3_20261027_214340",
          "tick": "gru_h128_tick_20261028_101745", "timing": "gru_h128_timing_20261028_100721",
          "lstm": "lstm_h128_20261027_172644"},
    "A": {"a3": "gru_small_20261026_164139", "a3_seed43": "gru_small_seed43_20261028_015551",
          "tick": "gru_small_tick_20261028_011155", "activity": "gru_small_activity_20261028_022513",
          "imbalance": "gru_small_imbalance_20261028_032127", "flow": "gru_small_flow_20261028_035046",
          "tcn": "tcn_small_20261029_122040", "tcn_c32": "tcn_small_c32_20261029_123304",
          "tcn_rf2k": "tcn_small_rf2k_20261029_124028"},
}
ANCHOR, SEED2 = {"F": "ep6", "A": "a3"}, {"F": "ep6_seed43", "A": "a3_seed43"}
FOLD0 = {"anchor": "gru_h128_plusvalid_ep6_20261028_224205", "seed2": "gru_h128_plusvalid_ep6_seed43_20261028_223034"}
# Server time per member relative to one GRU-128 (bench ratios to B2; a two-GRU-128 ensemble took
# 44m42s with the faster loop). A pair's time ≈ 44.7 min × (1 + r) / 2: rough, extra compute costs a bit less there.
SPEED = {"lstm": 1.20, "h160": 1.19, "l3": 1.27, "tick": 1.19, "timing": 1.43, "tcn": 30.1 / 23.0,
         "tcn_c32": 23.9 / 23.0, "tcn_rf2k": 37.1 / 23.0, "activity": 1.38, "flow": 1.52, "imbalance": 1.00}
PAIR_MIN = 44.7
EARLY = 1000                                        # rows < 1,000 vs the rest (time since the sequence start)
BATCH = 16


# ---------------------------------------------------------------- predictions (cached)

def predict_all(split: str, indices: np.ndarray, runs: dict[str, str], tag: str, quiet: bool) -> dict:
    """y, masks, sequence ids, step and per-sequence regimes, plus each run's predictions, from the cache if present."""
    out = CACHE / tag
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.npz"
    file = SequenceFile(split)
    todo = {k: r for k, r in runs.items() if not (out / f"{r}.npy").exists()}
    if not meta_path.exists() or todo:
        rows = len(indices) * 19_901
        preds = {k: np.lib.format.open_memmap(out / f"{r}.npy.tmp", "w+", np.float32, (rows, 2)) for k, r in todo.items()}
        sessions = {k: batched_predictor(onnx_session(RUNS / r / "model.onnx")) for k, r in todo.items()}
        meta = {k: [] for k in ("y", "scored", "seq", "step")}
        regime = {k: [] for k in ("unit", "move_rate", "std")}
        at = 0
        for start in range(0, len(indices), BATCH):
            seqs = [file.read(int(i)) for i in indices[start:start + BATCH]]
            x = np.stack([s.features for s in seqs])
            out_b = {k: predict(x) for k, predict in sessions.items()}
            for b, s in enumerate(seqs):
                need = s.need
                n = int(need.sum())
                assert n == 19_901
                for k in todo:
                    preds[k][at:at + n] = out_b[k][b][need]
                y = s.targets.astype(np.float64)
                meta["y"].append(s.targets[need]); meta["seq"].append(np.full(n, start + b, np.int32))
                meta["step"].append(np.flatnonzero(need).astype(np.int32))
                meta["scored"].append(s.scored[need] if s.scored is not None else np.zeros(n, bool))
                regime["unit"].append(float(np.abs(y[y != 0]).min()))
                regime["move_rate"].append(float((np.diff(s.features[:, 0:22], axis=0) != 0).any(1).mean()))
                regime["std"].append(float(y[need].std(0).mean()))
                at += n
            if not quiet:
                print(f"  {tag}: {min(start + BATCH, len(indices))}/{len(indices)} sequences, {len(todo)} models", flush=True)
        for k, r in todo.items():
            preds[k].flush()
            del preds[k]
            (out / f"{r}.npy.tmp").rename(out / f"{r}.npy")
        np.savez(meta_path, indices=indices, **{k: np.concatenate(v) for k, v in meta.items()},
                 **{k: np.array(v) for k, v in regime.items()})
    meta = dict(np.load(meta_path))
    assert np.array_equal(meta["indices"], indices), f"{tag} cache holds other sequences: delete {out}"
    meta["preds"] = {k: np.load(out / f"{r}.npy", mmap_mode="r") for k, r in runs.items()}
    return meta


# ---------------------------------------------------------------- exact sums (with clipping)

def seq_sums(y: np.ndarray, p: np.ndarray, seq: np.ndarray, n_seq: int, mask: np.ndarray) -> np.ndarray:
    """Per-sequence weighted sums (n_seq, 2, 6) of clipped y and p on masked rows: what sequence_moments gives."""
    y, p = (np.clip(np.asarray(a)[mask].astype(np.float64), -METRIC_CLIP, METRIC_CLIP) for a in (y, p))
    s = seq[mask]
    w = np.abs(y)
    out = np.empty((n_seq, 2, 6))
    for k in range(2):
        for j, v in enumerate((w[:, k], w[:, k] * y[:, k], w[:, k] * y[:, k] ** 2, w[:, k] * p[:, k],
                               w[:, k] * p[:, k] ** 2, w[:, k] * y[:, k] * p[:, k])):
            out[:, k, j] = np.bincount(s, v, minlength=n_seq)
    return out


def mean_pred(data: dict, members) -> np.ndarray:
    return sum(np.asarray(data["preds"][m], np.float64) for m in members) / len(members)


def masks(data: dict) -> dict[str, np.ndarray]:
    out = {"all": np.ones(len(data["y"]), bool)}
    if data["scored"].any():
        out["scored"] = data["scored"].astype(bool)
    return out


def wp_of(sums: np.ndarray) -> float:
    return float(pooled_wp(sums.sum(0)))


def pooled_corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean([np.corrcoef(a[:, k], b[:, k])[0, 1] for k in range(2)]))


# ---------------------------------------------------------------- step 1

def step1(data: dict, group: str, n_boot: int, seed: int) -> dict:
    names = list(GROUPS[group])
    anchor, seed2 = ANCHOR[group], SEED2[group]
    n_seq = len(data["indices"])
    a = np.asarray(data["preds"][anchor], np.float64)
    out = {"anchor": anchor, "seed_partner": seed2, "masks": {}}
    for m, mask in masks(data).items():
        sums = {k: seq_sums(data["y"], np.asarray(data["preds"][k]), data["seq"], n_seq, mask) for k in names}
        ref_seed = seq_sums(data["y"], mean_pred(data, [anchor, seed2]), data["seq"], n_seq, mask)
        rows = []
        for k in names:
            if k == anchor:
                continue
            pair = seq_sums(data["y"], (a + data["preds"][k]) / 2, data["seq"], n_seq, mask)
            rows.append({"partner": k, "alone": wp_of(sums[k]), "pair": wp_of(pair),
                         "vs_anchor": paired_bootstrap(pair, sums[anchor], n_boot, seed),
                         "vs_anchor_plus_seed": paired_bootstrap(pair, ref_seed, n_boot, seed),
                         "corr_with_anchor": pooled_corr(a, np.asarray(data["preds"][k])) if m == "all" else None,
                         "server_min_pair": round(PAIR_MIN * (1 + SPEED.get(k, 1.0)) / 2, 1)})
        rows.sort(key=lambda r: -r["vs_anchor"]["diff"])
        out["masks"][m] = {"anchor_alone": wp_of(sums[anchor]), "anchor_plus_seed": wp_of(ref_seed), "partners": rows}
    return out


# ---------------------------------------------------------------- cross moments for combinations and oracles

def cross_moments(data: dict, names: list[str], mask: np.ndarray) -> dict:
    """Per (sequence, segment): Σw, Σwy, Σwy² (2,), Σw p_i, Σw y p_i (M, 2), Σw p_i p_j (M, M, 2); unclipped p."""
    n_seq, M = len(data["indices"]), len(names)
    seg = (data["step"] >= EARLY).astype(int)
    W, Sy, Syy = (np.zeros((n_seq, 2, 2)) for _ in range(3))
    Sp, Syp = np.zeros((n_seq, 2, M, 2)), np.zeros((n_seq, 2, M, 2))
    Spp = np.zeros((n_seq, 2, M, M, 2))
    bounds = np.searchsorted(data["seq"], np.arange(n_seq + 1))
    for s in range(n_seq):
        lo, hi = bounds[s], bounds[s + 1]
        y = np.clip(data["y"][lo:hi].astype(np.float64), -METRIC_CLIP, METRIC_CLIP)
        P = np.stack([np.asarray(data["preds"][k][lo:hi], np.float64) for k in names], 1)       # (r, M, 2)
        for g in (0, 1):
            r = mask[lo:hi] & (seg[lo:hi] == g)
            yy, pp = y[r], P[r]
            w = np.abs(yy)
            W[s, g], Sy[s, g], Syy[s, g] = w.sum(0), (w * yy).sum(0), (w * yy * yy).sum(0)
            Sp[s, g] = np.einsum("rk,rmk->mk", w, pp)
            Syp[s, g] = np.einsum("rk,rmk->mk", w * yy, pp)
            Spp[s, g] = np.einsum("rk,rik,rjk->ijk", w, pp, pp)
    return {"names": names, "W": W, "Sy": Sy, "Syy": Syy, "Sp": Sp, "Syp": Syp, "Spp": Spp}


def combo_wp(cm: dict, weights: np.ndarray) -> float:
    """Pooled WP of Σ_i a_i p_i with weights (M,) or per (sequence, segment) (n_seq, 2, M); unclipped."""
    a = np.broadcast_to(weights, cm["Sp"].shape[:2] + (len(cm["names"]),))
    sp = np.einsum("sgm,sgmk->k", a, cm["Sp"])
    syp = np.einsum("sgm,sgmk->k", a, cm["Syp"])
    spp = np.einsum("sgi,sgijk,sgj->k", a, cm["Spp"], a)
    W, Sy, Syy = cm["W"].sum((0, 1)), cm["Sy"].sum((0, 1)), cm["Syy"].sum((0, 1))
    cov = syp / W - Sy * sp / W ** 2
    corr = cov / np.sqrt((Syy / W - (Sy / W) ** 2) * (spp / W - (sp / W) ** 2))
    return float(corr.mean())


def best_subsets(data: dict, group: str, cm: dict, sizes=(3, 4), keep: int = 5) -> dict:
    names = cm["names"]
    out = {}
    for k in sizes:
        scored = []
        for combo in itertools.combinations(range(len(names)), k):
            w = np.zeros(len(names)); w[list(combo)] = 1 / k
            scored.append((combo_wp(cm, w), [names[i] for i in combo]))
        scored.sort(key=lambda t: -t[0])
        top = []
        for approx, members in scored[:keep]:              # exact, with clipping
            exact = wp_of(seq_sums(data["y"], mean_pred(data, members), data["seq"], len(data["indices"]),
                                   np.ones(len(data["y"]), bool)))
            top.append({"members": members, "wp": exact, "wp_unclipped": approx,
                        "server_min": round(PAIR_MIN / 2 * sum(SPEED.get(m, 1.0) for m in members), 1)})
        out[str(k)] = top
    return out


def regimes(data: dict) -> dict[str, np.ndarray]:
    """Per-sequence labels (n_seq,), and 'time': the row segment (handled by the segment axis)."""
    units = np.array([0.1254, 0.2413, 0.4685, 0.6569])
    q = lambda v: np.searchsorted(np.quantile(v, [0.25, 0.5, 0.75]), v)
    return {"tick_unit": np.abs(units[None] - data["unit"][:, None]).argmin(1),
            "activity_quartile": q(data["move_rate"]), "volatility_quartile": q(data["std"])}


def regime_labels(cm: dict, regime: str, labels: dict) -> np.ndarray:
    """(n_seq, 2) regime id per (sequence, segment)."""
    n = cm["W"].shape[0]
    if regime == "time":
        return np.tile([0, 1], (n, 1))
    return np.repeat(labels[regime][:, None], 2, 1)


def weights_from(lab: np.ndarray, per_regime: dict, i: int, j: int, M: int) -> np.ndarray:
    a = np.zeros(lab.shape + (M,))
    for r, w in per_regime.items():
        a[lab == r, i], a[lab == r, j] = w, 1 - w
    return a


def fit_regime_weights(cm: dict, lab: np.ndarray, i: int, j: int, grid: np.ndarray, rows: np.ndarray | None = None,
                       sweeps: int = 3) -> dict:
    """Coordinate ascent over one weight per regime (w on model i, 1 − w on j), maximising pooled WP of the sequences
    in rows (all if None)."""
    sub = cm if rows is None else {k: (v[rows] if isinstance(v, np.ndarray) else v) for k, v in cm.items()}
    lab_s = lab if rows is None else lab[rows]
    M = len(cm["names"])
    per = {int(r): 0.5 for r in np.unique(lab_s)}
    for _ in range(sweeps):
        for r in per:
            best = max(grid, key=lambda w: combo_wp(sub, weights_from(lab_s, {**per, r: w}, i, j, M)))
            per[r] = float(best)
    return per


def step2(data: dict, group: str, cm: dict, partners: list[str]) -> dict:
    names, M = cm["names"], len(cm["names"])
    i = names.index(ANCHOR[group])
    labels = regimes(data)
    n_seq = cm["W"].shape[0]
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    anchor_wp = combo_wp(cm, np.eye(M)[i])
    out = {"anchor_unclipped": anchor_wp, "partners": {}}
    for partner in partners:
        j = names.index(partner)
        pair = np.zeros(M); pair[[i, j]] = 0.5
        pair_wp = combo_wp(cm, pair)
        res = {"pair_unclipped": pair_wp}
        # per sequence: start from the pair's better single model, flip sequences while it helps (local optimum)
        pick = np.full(n_seq, i if combo_wp(cm, np.eye(M)[i]) >= combo_wp(cm, np.eye(M)[j]) else j)
        def picked(p):
            a = np.zeros((n_seq, 2, M)); a[np.arange(n_seq), :, p] = 1; return a
        cur = combo_wp(cm, picked(pick))
        for _ in range(4):
            changed = False
            for s in range(n_seq):
                trial = pick.copy(); trial[s] = j if pick[s] == i else i
                v = combo_wp(cm, picked(trial))
                if v > cur + 1e-12:
                    pick, cur, changed = trial, v, True
            if not changed:
                break
        res["oracle_pick_per_sequence"] = cur
        for regime in ("tick_unit", "activity_quartile", "volatility_quartile", "time"):
            lab = regime_labels(cm, regime, labels)
            ids = np.unique(lab)
            best_pick = max(itertools.product([0.0, 1.0], repeat=len(ids)),
                            key=lambda ws: combo_wp(cm, weights_from(lab, dict(zip(ids.tolist(), ws)), i, j, M)))
            per = fit_regime_weights(cm, lab, i, j, grid)
            res[f"oracle_pick_{regime}"] = combo_wp(cm, weights_from(lab, dict(zip(ids.tolist(), best_pick)), i, j, M))
            res[f"oracle_weights_{regime}"] = combo_wp(cm, weights_from(lab, per, i, j, M))
            res[f"oracle_weights_{regime}_values"] = per
        ceil = max(v for k, v in res.items() if k.startswith("oracle_") and isinstance(v, float))
        res["best_ceiling_vs_anchor"] = ceil - anchor_wp
        res["best_ceiling_vs_pair"] = ceil - pair_wp
        out["partners"][partner] = res
    return out


def step3(data: dict, group: str, cm: dict, partner: str, n_boot: int, seed: int) -> dict:
    """Gate on observable regimes: one weight per regime, chosen on one half of the sequences, tested on the other."""
    names, M = cm["names"], len(cm["names"])
    i, j = names.index(ANCHOR[group]), names.index(partner)
    labels = regimes(data)
    n_seq = cm["W"].shape[0]
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    halves = np.random.default_rng(seed).permutation(n_seq) % 2 == 0
    out = {}
    for regime in ("time", "activity_quartile", "tick_unit"):      # observable (tick unit: 93-99% recoverable)
        lab = regime_labels(cm, regime, labels)
        tests = []
        for fit, test in ((halves, ~halves), (~halves, halves)):
            per = fit_regime_weights(cm, lab, i, j, grid, rows=np.flatnonzero(fit))
            a = weights_from(lab, per, i, j, M)
            seg = (data["step"] >= EARLY).astype(int)
            wi = a[data["seq"], seg, i][:, None]
            pred = wi * np.asarray(data["preds"][names[i]]) + (1 - wi) * np.asarray(data["preds"][names[j]])
            mask = np.isin(data["seq"], np.flatnonzero(test))
            s_gate = seq_sums(data["y"], pred, data["seq"], n_seq, mask)[test]
            s_pair = seq_sums(data["y"], mean_pred(data, [names[i], names[j]]), data["seq"], n_seq, mask)[test]
            tests.append({"weights": per, **paired_bootstrap(s_gate, s_pair, n_boot, seed)})
        out[regime] = tests
    return out


# ---------------------------------------------------------------- fold-0 check next to plusvalid_ep6

def fold0_check(partners: list[str], n: int, seed: int, n_boot: int, quiet: bool) -> dict:
    pool = fold0_rest_indices([RUNS / FOLD0["anchor"]], None)["train"]
    indices = np.sort(np.random.default_rng(seed).choice(pool, size=min(n, len(pool)), replace=False))
    runs = {"anchor": FOLD0["anchor"], "seed2": FOLD0["seed2"], **{p: GROUPS["F"][p] for p in partners}}
    data = predict_all("train", indices, runs, "fold0", quiet)
    n_seq, mask = len(indices), np.ones(len(data["y"]), bool)
    s = lambda members: seq_sums(data["y"], mean_pred(data, members), data["seq"], n_seq, mask)
    anchor, ref = s(["anchor"]), s(["anchor", "seed2"])
    out = {"sequences": n_seq, "anchor_alone": wp_of(anchor), "anchor_plus_seed": wp_of(ref), "partners": {}}
    for p in partners:
        pair = s(["anchor", p])
        out["partners"][p] = {"alone": wp_of(s([p])), "pair": wp_of(pair),
                              "vs_anchor": paired_bootstrap(pair, anchor, n_boot, seed),
                              "vs_anchor_plus_seed": paired_bootstrap(pair, ref, n_boot, seed)}
    return out


def main() -> None:
    parser = C.base_parser(__doc__)
    parser.add_argument("--n", type=int, default=300, help="valid sequences (the analysis.structure sample)")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--top", type=int, default=3, help="partners taken to step 2 (plus the seed partner)")
    args = parser.parse_args()
    indices = select_indices(len(SequenceFile("valid")), args.n, seed=args.seed)
    result = {"provenance": C.provenance(args, {"valid": indices}), "groups": {}}
    result["provenance"]["note"] = ("valid sample = analysis.structure's; every model scored on sequences it never trained "
                                    "on; fold-0 check: plusvalid_ep6 + Group F partners on fold 0 minus its check-ups")
    for group, runs in GROUPS.items():
        data = predict_all("valid", indices, runs, f"valid_{group}_n{args.n}_s{args.seed}", args.quiet)
        res = {"step1": step1(data, group, args.n_boot, args.seed)}
        top = [r["partner"] for r in res["step1"]["masks"]["all"]["partners"] if r["partner"] != SEED2[group]][:args.top]
        cm = cross_moments(data, list(runs), np.ones(len(data["y"]), bool))
        res["subsets"] = best_subsets(data, group, cm)
        res["step2"] = step2(data, group, cm, top + [SEED2[group]])
        best_pair_gap = max(r["best_ceiling_vs_pair"] for r in res["step2"]["partners"].values())
        res["step3_ran"] = bool(best_pair_gap > 0.003)
        if res["step3_ran"]:
            best = max(res["step2"]["partners"], key=lambda p: res["step2"]["partners"][p]["best_ceiling_vs_pair"])
            res["step3"] = {"partner": best, "tests": step3(data, group, cm, best, args.n_boot, args.seed)}
        result["groups"][group] = res
        print(f"group {group}: anchor {res['step1']['masks']['all']['anchor_alone']:.4f}, anchor + seed "
              f"{res['step1']['masks']['all']['anchor_plus_seed']:.4f}; top partners {top}; "
              f"best ceiling vs pair {best_pair_gap:+.4f}", flush=True)
    top_f = [r["partner"] for r in result["groups"]["F"]["step1"]["masks"]["all"]["partners"]
             if r["partner"] != SEED2["F"]][:args.top]
    result["fold0_check"] = fold0_check(top_f, args.n, args.seed, args.n_boot, args.quiet)
    C.write_json("partners", result)


if __name__ == "__main__":
    main()
