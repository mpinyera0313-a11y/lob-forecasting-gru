"""Scored-rows loss test at A3 scale on the laptop: does weighting the loss toward scored rows help there?

    python -m validation.scored_loss setup --dir training/runs/laptop_20261102_scoredloss   # halves, 6 configs, run.sh
    nohup caffeinate -dis bash training/runs/laptop_20261102_scoredloss/run.sh &              # overnight, one at a time
    python -m validation.scored_loss evaluate --dir training/runs/laptop_20261102_scoredloss  # after the runs

Only valid has is_scored, so valid is split by sequence into halves A (trained on) and B (judged on), seed 0, saved as
<dir>/halves.json ({"folds": [B, A]}: B is the "holdout fold" the recipes exclude). Recipes = A3's (gru_small: 2x128,
3 epochs, cosine, batch 64, eval every 50, seed 42 or 43) on all half-A sequences; check-ups on 100 train sequences
(never trained on; a curve only) and eval.select: last, so nothing is selected on B. Variants differ only in
train.unscored_weight, the loss weight of required rows that are not scored: (i) 1.0 = control, (ii) 0.0 = scored rows
only, (iii) 0.25.

evaluate: each run's model.onnx on every half-B sequence, pooled WP on scored rows and on all required rows; paired
bootstrap over sequences (2,000) vs the control of the same seed, and the seed-averaged difference (both seeds' runs
on the same resample); the share of rows with |y| > 1 among scored vs other required rows of half B. Writes
reports/eda/scored_loss.json.

fullscale: the full-scale designs, run on Kaggle. Each run's model.onnx on valid half B (validation/splits/
valid_halves.json, folds[0]: the same lists as above) with masks scored and all, and on all of fold 0 of train (2,122
sequences, mask all: the honest holdout; design (b)'s check-ups there select nothing). Paired bootstraps vs --control
and vs --reference (gru_h128_ep6, which saw neither); the rule set before the runs per run vs the control. Per-run sums are cached in the
run folder (scoredloss_sums_*.npz, keyed by the model's sha256). Results merge into reports/eda/scored_loss_fullscale.json.

    python -m validation.scored_loss fullscale --name design_b --control <vA_ctrl run> --runs <vA_w025 run> [<vA_w010 run>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from connectome import evaluate
from connectome.data import ROOT, SequenceFile
from validation.common import batched_predictor, onnx_session
from validation.compare import paired_bootstrap

VARIANTS = {"control": 1.0, "scored_only": 0.0, "scored_w025": 0.25}
SEEDS = (42, 43)
HALF_SEED = 0


def show(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def run_name(variant: str, seed: int) -> str:
    return f"scoredloss_{variant}_s{seed}"


def setup(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    n = len(SequenceFile("valid"))
    perm = np.random.default_rng(HALF_SEED).permutation(n)
    half_a, half_b = sorted(perm[: n // 2].tolist()), sorted(perm[n // 2:].tolist())
    (d / "halves.json").write_text(json.dumps({"seed": HALF_SEED, "note": "folds[0] = half B (judge), folds[1] = half A "
                                               "(train)", "folds": [half_b, half_a]}))
    base = yaml.safe_load((ROOT / "training/configs/gru_small.yaml").read_text())
    for variant, w in VARIANTS.items():
        for seed in SEEDS:
            cfg = json.loads(json.dumps(base))
            cfg["name"], cfg["seed"] = run_name(variant, seed), seed
            cfg["data"].update(train="valid", holdout_split=str((d / "halves.json").relative_to(ROOT)), holdout_fold=0,
                               train_sequences=None)
            cfg["train"]["unscored_weight"] = w
            cfg["eval"] = {"data": "train", "sequences": 100, "seed": 42, "batch_size": 32, "select": "last"}
            (d / f"{cfg['name']}.yaml").write_text(
                f"# Scored-rows loss test: A3's recipe on valid half A ({len(half_a)} sequences), "
                f"unscored_weight {w} ({variant}), seed {seed}.\n" + yaml.safe_dump(cfg, sort_keys=False))
    lines = ["#!/bin/bash", "# Scored-rows loss test: six laptop runs, one at a time, then the half-B evaluation.",
             "# Rerunning this script resumes an interrupted run from its last.pt and skips finished ones.",
             "set -u", f"cd {ROOT}", "source .venv/bin/activate", f"D={d.relative_to(ROOT)}",
             'log() { echo "$(date \'+%F %H:%M:%S\') $*" | tee -a $D/queue.log; }', 'log "start"']
    for seed in SEEDS:
        for variant in VARIANTS:
            r = run_name(variant, seed)
            lines += [f'run=$(ls -d $D/runs/{r}_2* 2>/dev/null | tail -1)',
                      f'if [ -n "$run" ] && [ -f $run/run_info.json ]; then log "skip {r} (done)"',
                      f'elif [ -n "$run" ]; then log "resume {r}"; start=$(date +%s); '
                      f'python -u -m training.train --resume $run >> $D/train_{r}.log 2>&1 || log "  {r} FAILED"; '
                      f'log "  {r} $(( ($(date +%s) - start) / 60 )) min: $(tail -1 $D/train_{r}.log)"',
                      f'else log "train {r}"; start=$(date +%s); '
                      f'python -u -m training.train --config $D/{r}.yaml --runs-dir $PWD/$D/runs > $D/train_{r}.log 2>&1 '
                      f'|| log "  {r} FAILED"; log "  {r} $(( ($(date +%s) - start) / 60 )) min: $(tail -1 $D/train_{r}.log)"; fi']
    lines += ['log "evaluate"', 'python -u -m validation.scored_loss evaluate --dir $D > $D/evaluate.log 2>&1 || log "evaluate FAILED"',
              'log "done"']
    (d / "run.sh").write_text("\n".join(lines) + "\n")
    print(f"wrote {d}/halves.json (A {len(half_a)}, B {len(half_b)}), 6 configs, run.sh")


def latest_run(d: Path, variant: str, seed: int) -> Path:
    runs = sorted((d / "runs").glob(f"{run_name(variant, seed)}_2*"))
    if not runs or not (runs[-1] / "run_info.json").exists():
        raise SystemExit(f"no finished run for {run_name(variant, seed)} in {d / 'runs'}")
    return runs[-1]


def evaluate_runs(d: Path, n_boot: int, seed: int, limit: int | None) -> None:
    half_b = json.loads((d / "halves.json").read_text())["folds"][0][:limit]
    file = SequenceFile("valid")
    runs = {(v, s): latest_run(d, v, s) for v in VARIANTS for s in SEEDS}
    sums, wp = {}, {}
    for key, run in runs.items():
        per: dict = {}
        out = evaluate.score(file, half_b, batched_predictor(onnx_session(run / "model.onnx")), batch_size=16,
                             masks=("scored", "all"), per_sequence=per)
        sums[key] = {m: np.array(per[m]) for m in ("scored", "all")}
        wp[key] = {m: float(out[m]["weighted_pearson"]) for m in ("scored", "all")}
        print(f"{run.name}: scored {wp[key]['scored']:.4f}  all {wp[key]['all']:.4f}", flush=True)
    result = {"half_b_sequences": len(half_b), "runs": {f"{v}_s{s}": show(r) for (v, s), r in runs.items()},
              "wp": {f"{v}_s{s}": x for (v, s), x in wp.items()}, "vs_control": {}}
    n = len(half_b)
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot).astype(np.float64)
    boot = lambda x: evaluate.pooled_wp((counts @ x.reshape(n, -1)).reshape(n_boot, *x.shape[1:]))
    for v in VARIANTS:
        if v == "control":
            continue
        res = {}
        for m in ("scored", "all"):
            per_seed = {f"s{s}": paired_bootstrap(sums[(v, s)][m], sums[("control", s)][m], n_boot, seed) for s in SEEDS}
            diffs = np.mean([boot(sums[(v, s)][m]) - boot(sums[("control", s)][m]) for s in SEEDS], axis=0)
            point = float(np.mean([per_seed[f"s{s}"]["diff"] for s in SEEDS]))
            res[m] = {**per_seed, "seed_mean": {"diff": point, "ci95": np.quantile(diffs, [0.025, 0.975]).tolist()}}
        rule = all(res["scored"][f"s{s}"]["diff"] >= 0.005 and res["scored"][f"s{s}"]["ci95"][0] > 0 for s in SEEDS) \
            and res["all"]["seed_mean"]["diff"] >= -0.01
        res["passes_decision_rule"] = bool(rule)
        result["vs_control"][v] = res
    big = {"scored": [0, 0], "other": [0, 0]}                     # rows with |y| > 1 (any target), rows
    for seq in file.iter(half_b):
        ay = np.abs(seq.targets).max(1) > 1
        for k, m in (("scored", seq.need & seq.scored), ("other", seq.need & ~seq.scored)):
            big[k][0] += int((ay & m).sum()); big[k][1] += int(m.sum())
    result["share_abs_y_gt_1"] = {k: v[0] / v[1] for k, v in big.items()}
    result["share_rows_scored"] = big["scored"][1] / (big["scored"][1] + big["other"][1])
    times = {}
    for key, run in runs.items():
        info = json.loads((run / "run_info.json").read_text())
        times[f"{key[0]}_s{key[1]}"] = {"steps": info["steps"], "minutes": round(info["wall_seconds"] / 60, 1)}
    result["training"] = times
    out = ROOT / "reports" / "eda" / "scored_loss.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({v: {m: r[m]["seed_mean"] for m in ("scored", "all")} | {"rule": r["passes_decision_rule"]}
                      for v, r in result["vs_control"].items()}, indent=1))
    print(f"wrote {out.relative_to(ROOT)}")


HALVES = ROOT / "validation" / "splits" / "valid_halves.json"
FOLDS = ROOT / "validation" / "splits" / "train_folds.json"
REFERENCE = ROOT / "training" / "runs" / "gru_h128_ep6_20261027_175359"


def cached_sums(run: Path, split: str, indices: list[int], masks: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Per-sequence sums of a run's model.onnx on these sequences, from <run>/scoredloss_sums_<split>.npz if current."""
    import hashlib
    sha = hashlib.sha256((run / "model.onnx").read_bytes()).hexdigest()
    cache = run / f"scoredloss_sums_{split}.npz"
    if cache.exists():
        saved = np.load(cache)
        if str(saved["sha"]) == sha and np.array_equal(saved["indices"], indices):
            return {m: saved[m] for m in masks}
    per: dict = {}
    out = evaluate.score(SequenceFile("valid" if split == "halfB" else "train"), indices,
                         batched_predictor(onnx_session(run / "model.onnx")), batch_size=16, masks=masks, per_sequence=per)
    sums = {m: np.array(per[m]) for m in masks}
    np.savez(cache, sha=sha, indices=np.array(indices), **sums)
    print(f"{run.name}: {split} " + "  ".join(f"{m} {out[m]['weighted_pearson']:.4f}" for m in masks), flush=True)
    return sums


def fullscale(name: str, control: Path, runs: list[Path], reference: Path, n_boot: int, seed: int, limit: int | None) -> None:
    half_b = json.loads(HALVES.read_text())["folds"][0][:limit]
    fold0 = sorted(json.loads(FOLDS.read_text())["folds"][0])[:limit]
    views = {"halfB_scored": ("halfB", "scored"), "halfB_all": ("halfB", "all"), "fold0_all": ("fold0", "all")}
    def sums_of(run: Path) -> dict:
        b = cached_sums(run, "halfB", half_b, ("scored", "all"))
        f = cached_sums(run, "fold0", fold0, ("all",))
        return {"halfB_scored": b["scored"], "halfB_all": b["all"], "fold0_all": f["all"]}
    S = {r: sums_of(r) for r in [reference, control, *runs]}
    wp = lambda r: {v: float(evaluate.pooled_wp(S[r][v].sum(0))) for v in views}
    res = {"half_b_sequences": len(half_b), "fold0_sequences": len(fold0), "control": control.name,
           "reference": reference.name, "wp": {r.name: wp(r) for r in S}, "vs_control": {}, "vs_reference": {}}
    for r in [control, *runs]:
        res["vs_reference"][r.name] = {v: paired_bootstrap(S[r][v], S[reference][v], n_boot, seed) for v in views}
    for r in runs:
        d = {v: paired_bootstrap(S[r][v], S[control][v], n_boot, seed) for v in views}
        d["passes_rule"] = bool(d["halfB_scored"]["diff"] >= 0.005 and d["halfB_scored"]["ci95"][0] > 0
                                and d["halfB_all"]["diff"] >= -0.01)
        res["vs_control"][r.name] = d
    out = ROOT / "reports" / "eda" / "scored_loss_fullscale.json"
    allres = json.loads(out.read_text()) if out.exists() else {}
    allres[name] = res
    out.write_text(json.dumps(allres, indent=1))
    f = lambda x: f"{x['diff']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]"
    for r in S:
        print(f"{r.name:45s} " + "  ".join(f"{v} {res['wp'][r.name][v]:.4f}" for v in views))
    for r in runs:
        print(f"{r.name} vs control: " + "  ".join(f"{v} {f(res['vs_control'][r.name][v])}" for v in views)
              + f"  rule {'PASS' if res['vs_control'][r.name]['passes_rule'] else 'fail'}")
    for r in [control, *runs]:
        print(f"{r.name} vs {reference.name}: " + "  ".join(f"{v} {f(res['vs_reference'][r.name][v])}" for v in views))
    print(f"wrote {out.relative_to(ROOT)} [{name}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("setup", "evaluate", "fullscale"))
    parser.add_argument("--dir", help="setup / evaluate: the laptop test's folder")
    parser.add_argument("--name", help="fullscale: label of this comparison (e.g. design_b)")
    parser.add_argument("--control", help="fullscale: the weight-1 control run")
    parser.add_argument("--runs", nargs="*", default=[], help="fullscale: the weighted runs")
    parser.add_argument("--reference", default=str(REFERENCE), help="fullscale: [%(default)s]")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="evaluate: only the first n half-B sequences (quick check)")
    args = parser.parse_args()
    if args.command == "fullscale":
        p = lambda x: Path(x) if Path(x).is_absolute() else ROOT / x
        return fullscale(args.name, p(args.control), [p(r) for r in args.runs], p(args.reference), args.n_boot,
                         args.seed, args.limit)
    d = Path(args.dir) if Path(args.dir).is_absolute() else ROOT / args.dir
    setup(d) if args.command == "setup" else evaluate_runs(d, args.n_boot, args.seed, args.limit)


if __name__ == "__main__":
    main()
