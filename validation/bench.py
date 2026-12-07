"""Latency, memory and size check against the scoring limits.

    python -m validation.bench                             # submission/ directory
    python -m validation.bench --submission dist/submission_<run>.zip
    python -m validation.bench --submission dist/<a>.zip --against dist/<b>.zip [...]   # interleaved

Times the per-row callback on one thread (DataPoint construction included,
as in the scorer) and projects the time for the full test set. The scoring
vCPU is likely slower than a local machine, so the check requires the
projection times --safety to fit in the 60-minute budget.

With --against, all submissions are loaded in one process and take turns of
--turn rows over the same rows, for --rounds rounds (a fresh PredictionModel
each round), so laptop noise hits them alike; it prints each one's median
µs/row and its ratio to the first. The ratio to a submission with a measured
server time is the best estimate of a new one's server time.
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"   # must precede numpy import, matching the 1-vCPU scorer

import argparse
import contextlib
import resource
import statistics
import sys
import time
from pathlib import Path

from connectome.data import ROOT, SequenceFile
from utils import DataPoint
from validation.common import submission

TEST_ROWS = 1_970 * 20_000
TIME_BUDGET_S = 60 * 60
SIZE_LIMIT_MB = 20
RAM_LIMIT_GB = 16


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", default=str(ROOT / "submission"))
    parser.add_argument("--rows", type=int, default=40_000, help="rows to time (spans a sequence reset)")
    parser.add_argument("--safety", type=float, default=2.0, help="required headroom factor on the time budget")
    parser.add_argument("--against", nargs="+", help="interleaved bench: other submissions, timed in turns")
    parser.add_argument("--turn", type=int, default=2_000, help="interleaved: rows per turn")
    parser.add_argument("--rounds", type=int, default=5, help="interleaved: rounds over --rows rows")
    args = parser.parse_args()

    file = SequenceFile("valid")
    sequences = list(file.iter(range(-(-args.rows // 20_000))))
    points = [DataPoint(s.seq_ix, step, bool(s.need[step]), s.features[step])
              for s in sequences for step in range(20_000)][:args.rows]
    if args.against:
        interleaved([args.submission, *args.against], points, args.turn, args.rounds)
        return

    with submission(args.submission) as (directory, module):
        started = time.perf_counter()
        model = module.PredictionModel()
        init_s = time.perf_counter() - started
        started = time.perf_counter()
        for p in points:
            model.predict(DataPoint(p.seq_ix, p.step_in_seq, p.need_prediction, p.state))
        per_row_us = (time.perf_counter() - started) / len(points) * 1e6

    projected_s = per_row_us * 1e-6 * TEST_ROWS + init_s
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_gb = peak_rss / (1 << 30 if sys.platform == "darwin" else 1 << 20)
    checks = [("time", projected_s * args.safety <= TIME_BUDGET_S,
               f"{per_row_us:.1f} us/row -> {projected_s / 60:.1f} min projected for {TEST_ROWS:,} rows "
               f"(budget 60 min, safety x{args.safety:g} -> max {TIME_BUDGET_S / args.safety / 60:.0f} min)"),
              ("memory", peak_gb < RAM_LIMIT_GB, f"peak RSS {peak_gb:.2f} GB of {RAM_LIMIT_GB} GB"),
              ("init", True, f"model init {init_s:.2f} s")]
    path = Path(args.submission)
    if path.suffix == ".zip":
        size_mb = path.stat().st_size / 1e6
        checks.append(("size", size_mb <= SIZE_LIMIT_MB, f"ZIP {size_mb:.2f} MB of {SIZE_LIMIT_MB} MB"))
    for name, ok, message in checks:
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {message}")
    sys.exit(0 if all(ok for _, ok, _ in checks) else 1)


def interleaved(paths: list[str], points: list, turn: int, rounds: int) -> None:
    with contextlib.ExitStack() as stack:
        modules = [stack.enter_context(submission(path))[1] for path in paths]
        seconds = [[] for _ in paths]
        for _ in range(rounds):
            models = [module.PredictionModel() for module in modules]
            spent = [0.0 for _ in paths]
            for start in range(0, len(points), turn):
                chunk = points[start:start + turn]
                for k, model in enumerate(models):
                    started = time.perf_counter()
                    for p in chunk:
                        model.predict(DataPoint(p.seq_ix, p.step_in_seq, p.need_prediction, p.state))
                    spent[k] += time.perf_counter() - started
            for k in range(len(paths)):
                seconds[k].append(spent[k])
    per_row = [statistics.median(s) / len(points) * 1e6 for s in seconds]
    print(f"interleaved: {rounds} rounds x {len(points):,} rows, turns of {turn:,} rows (median per round)")
    for path, us in zip(paths, per_row):
        print(f"  {us:6.1f} us/row  {us / per_row[0]:5.3f}x  -> {us * 1e-6 * TEST_ROWS / 60:5.1f} min  "
              f"{Path(path).name}")


if __name__ == "__main__":
    main()
