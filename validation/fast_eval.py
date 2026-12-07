"""Batched scoring of an ONNX model with the official GlobalAccumulator.

    python -m validation.fast_eval --model training/runs/<run>        # full valid.parquet
    python -m validation.fast_eval --model <run> --limit 200          # seeded subset
    python -m validation.fast_eval --model <run> --data train --fold 0  # train holdout fold

Runs whole sequences through the exact artifact that gets shipped, using all
cores. Much faster than utils.ScorerStepByStep; use validation.parity to
confirm the streaming solution.py reproduces these predictions.
"""
from __future__ import annotations

import argparse
import json
import time

from connectome import evaluate
from connectome.data import ROOT, SequenceFile, select_indices
from validation.common import batched_predictor, onnx_session, resolve_model

SPLITS = ROOT / "validation" / "splits" / "train_folds.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="model.onnx, a run directory or a submission directory")
    parser.add_argument("--data", default="valid", help="valid | train | parquet path")
    parser.add_argument("--fold", type=int, help="score only this fold of validation/splits/train_folds.json")
    parser.add_argument("--limit", type=int, help="seeded random subset of this many sequences")
    parser.add_argument("--mask", choices=["scored", "all"], action="append",
                        help="default: both when the file has is_scored, else all")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", help="write the result JSON here")
    parser.add_argument("--quiet", action="store_true", help="no per-batch progress lines")
    args = parser.parse_args()

    file = SequenceFile(args.data)
    if args.fold is not None:
        indices = json.loads(SPLITS.read_text())["folds"][args.fold]
        indices = select_indices(len(file), args.limit, exclude=set(range(len(file))) - set(indices))
    else:
        indices = select_indices(len(file), args.limit)
    model = resolve_model(args.model)
    started = time.time()
    results = evaluate.score(file, indices, batched_predictor(onnx_session(model, args.threads)),
                             batch_size=args.batch, masks=args.mask, progress=not args.quiet)
    print(f"{model} on {file.path.name} ({len(indices)} sequences, {time.time() - started:.0f}s)")
    print(evaluate.summary(results))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"model": str(model), "data": str(file.path), "sequences": len(indices), **results}, f, indent=2)


if __name__ == "__main__":
    main()
