# Validation

All scripts score the exported ONNX / packaged submission, never a separate re-implementation.

| Script | Purpose |
|---|---|
| `splits.py` | Seeded K-fold split of train sequences → `splits/train_folds.json` (commit it; don't regenerate) |
| `fast_eval.py` | Batched scoring with the official `GlobalAccumulator`; masks `scored` (official) and `all` (hidden-test proxy) |
| `parity.py` | Streams rows through `solution.PredictionModel` like the scorer; checks warm-up `None`, shapes, match with batched ONNX, determinism; `--against <submission>`: bit-identical predictions to another submission |
| `bench.py` | 1-thread µs/row → projected test time vs the 60-min budget (with safety factor), peak RAM, ZIP size; `--against <submission> [...]`: interleaved bench (turns of 2,000 rows, 5 rounds), ratio to the first |
| `tcn_check.py` | A TCN on real sequences: torch whole = torch chunks = training windows with context = ONNX batched = ONNX row by row (state reset between sequences) = ONNX mixed chunks and rows; ONNX vs torch |
| `compare.py` | Verdict: a run vs the current best on valid all / scored and fold 0, paired bootstrap over sequences; caches each run's per-sequence sums (`eval_sums_full.npz`). `--fold0-rest`: for a run trained on valid, only fold 0 without its check-ups |

`utils.ScorerStepByStep` (37M Python calls, hours) remains the final, exact check:
`python submission/solution.py --validation datasets/valid.parquet`.
