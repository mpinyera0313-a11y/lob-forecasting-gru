"""Compare a run with a baseline run on full valid and the fold 0 holdout, with a paired bootstrap over sequences.

    python -m validation.compare --run training/runs/<new> --baseline training/runs/gru_h128_20261027_103308
    python -m validation.compare --run <new> --baseline <best> --limit 100        # quick check on a seeded subset
    python -m validation.compare --run <trained on valid> --baseline <best> --fold0-rest

Every Phase C experiment is judged this way against the current best:
- Views: valid all (judge), fold 0 holdout (judge, the honest number), valid scored (secondary).
- Scoring is fast_eval's: the run's model.onnx through connectome.evaluate.score with the official GlobalAccumulator,
  the same sequences (all of valid, all of fold 0) and batch size. The numbers match `validation.fast_eval` exactly.
- Each run's per-sequence weighted sums are saved next to it (eval_sums_full.npz) and reused while its model.onnx and
  the sequences are unchanged, so the baseline is scored only once.
- Paired bootstrap: resample sequences with replacement (2,000 times), score both runs on the same resample, and
  report run − baseline with its 95% interval and the share of resamples where the run is not better.
Writes <run>/compare_vs_<baseline run>.json.

--fold0-rest, for a run trained on valid (data.extra_train) whose check-ups come from fold 0 (eval.from_holdout):
valid cannot judge it, so only fold 0 without the run's check-up sequences is scored, for both runs (view
holdout_fold0_rest), cached in eval_sums_fold0rest.npz; writes <run>/compare_fold0rest_vs_<baseline run>.json.
Without the flag, such a run is refused.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from connectome import evaluate
from connectome.data import ROOT, SequenceFile, select_indices
from validation.common import batched_predictor, onnx_session, resolve_model

SPLITS = ROOT / "validation" / "splits" / "train_folds.json"
VIEWS = {"valid_all": ("valid", "all"), "holdout_fold0": ("train", "all"), "valid_scored": ("valid", "scored")}
REST_VIEWS = {"holdout_fold0_rest": ("train", "all")}
BATCH = 32                                              # fast_eval's default


def view_indices(limit: int | None) -> dict[str, np.ndarray]:
    """The sequences fast_eval scores: all of valid, and fold 0 of train (seeded subsets with --limit)."""
    valid, train = SequenceFile("valid"), SequenceFile("train")
    fold0 = set(json.loads(SPLITS.read_text())["folds"][0])
    return {"valid": select_indices(len(valid), limit),
            "train": select_indices(len(train), limit, exclude=set(range(len(train))) - fold0)}


def fold0_rest_indices(runs: list[Path], limit: int | None) -> dict[str, np.ndarray]:
    """Fold 0 of train without the runs' check-up sequences (seeded subset with --limit).

    The check-ups come from the config.yaml of each run that draws them from fold 0 (eval.from_holdout). A run without
    such a config (an ensemble folder, or a run with check-ups on valid that never saw fold 0) adds none; runs that
    have them must agree, so both are judged on the same unseen sequences.
    """
    from training.train import select_sequences
    found = {}
    for run in runs:
        cfg = yaml.safe_load((run / "config.yaml").read_text()) if (run / "config.yaml").exists() else None
        if cfg and cfg["eval"].get("from_holdout") and cfg["data"].get("holdout_fold", 0) == 0:
            found[run.name] = frozenset(int(i) for i in select_sequences(cfg)[4])
    if not found:
        raise SystemExit("--fold0-rest needs a run or baseline whose check-ups come from fold 0 (eval.from_holdout)")
    if len(set(found.values())) > 1:
        raise SystemExit(f"--fold0-rest: the runs' check-up sequences differ ({sorted(found)}), so no common judge set")
    checkups = next(iter(found.values()))
    train = SequenceFile("train")
    rest = set(json.loads(SPLITS.read_text())["folds"][0]) - checkups
    return {"train": select_indices(len(train), limit, exclude=set(range(len(train))) - rest)}


def trained_on(run: Path) -> list[str]:
    config = run / "config.yaml"
    if not config.exists():
        return []
    data = yaml.safe_load(config.read_text())["data"]
    if data.get("train_on_holdout"):                    # no sequence with targets is unseen
        raise SystemExit(f"{run.name} was trained on every sequence with targets (data.train_on_holdout): nothing "
                         "local can judge it; use validation.agreement for sanity checks")
    return data.get("extra_train") or []


def run_sums(run: Path, indices: dict[str, np.ndarray], views: dict, cache_tag: str, quiet: bool) -> dict:
    """Official results and per-sequence sums of one run for every view, from the cache when still valid."""
    model = resolve_model(run)
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    cache = run / f"eval_sums_{cache_tag}.npz"
    if cache.exists():
        saved = np.load(cache, allow_pickle=False)
        meta = json.loads(str(saved["meta"]))
        if meta["onnx_sha256"] == sha and all(np.array_equal(saved[f"{s}_indices"], i) for s, i in indices.items()):
            print(f"{run.name}: using cached sums ({cache.name})")
            return {"onnx_sha256": sha, "results": meta["results"],
                    "sums": {v: saved[f"sums_{v}"] for v in views}}
    predict = batched_predictor(onnx_session(model))
    results, sums = {}, {}
    for split in indices:
        started = time.time()
        per_sequence: dict = {}
        masks = sorted({m for s, m in views.values() if s == split})
        out = evaluate.score(SequenceFile(split), indices[split], predict, batch_size=BATCH, masks=masks,
                             progress=not quiet, per_sequence=per_sequence)
        for view, (s, m) in views.items():
            if s == split:
                results[view] = {k: out[m][k] for k in ("weighted_pearson", "t0", "t1", "blocks")}
                sums[view] = np.array(per_sequence[m])
        print(f"{run.name}: scored {len(indices[split])} {split} sequences in {time.time() - started:.0f} s")
    meta = {"onnx_sha256": sha, "results": results, "created": dt.datetime.now().isoformat(timespec="seconds")}
    np.savez(cache, meta=json.dumps(meta), **{f"{s}_indices": i for s, i in indices.items()},
             **{f"sums_{v}": a for v, a in sums.items()})
    return {"onnx_sha256": sha, "results": results, "sums": sums}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> dict:
    """WP(a) − WP(b) over the same sequences; a, b are per-sequence sums (sequences, 2, 6)."""
    n = len(a)
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot).astype(np.float64)
    boot = [evaluate.pooled_wp((counts @ x.reshape(n, -1)).reshape(n_boot, *x.shape[1:])) for x in (a, b)]
    diff = boot[0] - boot[1]
    return {"diff": float(evaluate.pooled_wp(a.sum(0)) - evaluate.pooled_wp(b.sum(0))),
            "ci95": np.quantile(diff, [0.025, 0.975]).tolist(), "share_not_better": float((diff <= 0).mean()),
            "sequences": n}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run directory of the experiment")
    parser.add_argument("--baseline", required=True, help="run directory of the current best")
    parser.add_argument("--limit", type=int, help="seeded subset of this many sequences per split (quick check)")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--fold0-rest", action="store_true",
                        help="judge only on fold 0 without the run's check-ups (for a run trained on valid)")
    args = parser.parse_args()
    run, base = Path(args.run), Path(args.baseline)
    extra = trained_on(run) + trained_on(base)
    if extra and not args.fold0_rest:
        raise SystemExit(f"a run was trained on {sorted(set(extra))}, so those scores cannot judge it: use --fold0-rest")
    limit_tag = "full" if args.limit is None else f"limit{args.limit}"
    if args.fold0_rest:
        indices, views = fold0_rest_indices([run, base], args.limit), REST_VIEWS
        tag = "fold0rest" if args.limit is None else f"fold0rest_{limit_tag}"
    else:
        indices, views, tag = view_indices(args.limit), VIEWS, limit_tag
    scored = {r: run_sums(r, indices, views, tag, args.quiet) for r in (run, base)}
    out = {"run": run.name, "baseline": base.name, "limit": args.limit, "n_boot": args.n_boot,
           **({"mode": "fold0_rest",
               "note": f"{run.name} trained on {', '.join(extra) or 'train only'}: valid views not scored; judge = the "
                       f"{len(indices['train'])} fold-0 sequences that are not the check-ups"} if args.fold0_rest else {}),
           "created": dt.datetime.now().isoformat(timespec="seconds"), "argv": sys.argv[1:],
           "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                        text=True).stdout.strip(),
           "onnx_sha256": {r.name: s["onnx_sha256"] for r, s in scored.items()}, "views": {}}
    print(f"\n{'view':14s} {run.name:>30s} {base.name:>30s}   run − baseline [95% CI]   share not better")
    for view in views:
        a, b = scored[run]["sums"][view], scored[base]["sums"][view]
        stats = paired_bootstrap(a, b, args.n_boot, args.seed)
        ra, rb = scored[run]["results"][view], scored[base]["results"][view]
        check = max(abs(float(evaluate.pooled_wp(x.sum(0))) - r["weighted_pearson"]) for x, r in ((a, ra), (b, rb)))
        out["views"][view] = {"run": ra, "baseline": rb, **stats, "sums_vs_official_max_abs_diff": check}
        print(f"{view:14s} {ra['weighted_pearson']:30.6f} {rb['weighted_pearson']:30.6f}   {stats['diff']:+.4f} "
              f"[{stats['ci95'][0]:+.4f}, {stats['ci95'][1]:+.4f}]   {stats['share_not_better']:.3f}")
    path = run / f"compare_{'fold0rest_' if args.fold0_rest else ''}vs_{base.name}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
