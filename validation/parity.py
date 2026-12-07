"""Check a submission's streaming callback against batched ONNX predictions.

    python -m validation.parity                          # submission/ directory
    python -m validation.parity --submission dist/submission_<run>.zip
    python -m validation.parity --submission dist/new.zip --against dist/old.zip

Feeds valid.parquet rows one at a time through solution.PredictionModel,
exactly as the scorer does (several sequences back to back, so state resets
are exercised), and checks:
  - None during warm-up, shape (2,) finite float32 predictions afterwards
  - predictions match batched ONNX inference on the same model.onnx
  - a fresh PredictionModel reproduces identical predictions (determinism)
  - with --against: another submission (e.g. the same model.onnx with an
    earlier solution.py) gives bit-identical predictions
Exits non-zero on failure.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from connectome.data import ROOT, SequenceFile
from utils import DataPoint
from validation.common import batched_predictor, onnx_session, resolve_model, submission


def stream(model_cls, sequences, steps: int) -> list[np.ndarray]:
    model, outputs = model_cls(), []
    for seq in sequences:
        preds = np.full((steps, 2), np.nan, dtype=np.float32)
        for step in range(steps):
            value = model.predict(DataPoint(seq.seq_ix, step, bool(seq.need[step]), seq.features[step]))
            if not seq.need[step]:
                if value is not None:
                    raise AssertionError(f"seq {seq.seq_ix} step {step}: expected None during warm-up")
                continue
            value = np.asarray(value, dtype=np.float32)
            if value.shape != (2,) or not np.isfinite(value).all():
                raise AssertionError(f"seq {seq.seq_ix} step {step}: invalid prediction {value!r}")
            preds[step] = value
        outputs.append(preds)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", default=str(ROOT / "submission"))
    parser.add_argument("--sequences", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20_000, help="rows per sequence to stream")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--against", help="another submission whose predictions must be bit-identical")
    args = parser.parse_args()

    file = SequenceFile("valid")
    sequences = list(file.iter(range(args.sequences)))
    with submission(args.submission) as (directory, module):
        streamed = stream(module.PredictionModel, sequences, args.steps)
        repeated = stream(module.PredictionModel, sequences[:1], args.steps)
        reference = batched_predictor(onnx_session(resolve_model(directory)))(
            np.stack([s.features[:args.steps] for s in sequences]))

    if args.against:
        with submission(args.against) as (_, other):
            others = stream(other.PredictionModel, sequences, args.steps)

    need = sequences[0].need[:args.steps]
    diff = max(float(np.abs(s[need] - r[need]).max()) for s, r in zip(streamed, reference))
    deterministic = np.array_equal(streamed[0], repeated[0], equal_nan=True)
    ok = diff <= args.tolerance and deterministic
    message = (f"streamed {args.sequences} x {args.steps} rows: max |stream - batch| = {diff:.2e} "
               f"(tolerance {args.tolerance:g}), deterministic = {deterministic}")
    if args.against:
        # Bitwise: compare the raw bytes, so even -0.0 vs 0.0 counts as a difference.
        identical = all(a.tobytes() == b.tobytes() for a, b in zip(streamed, others))
        ok = ok and identical
        message += f", identical to {Path(args.against).name} = {identical}"
    print(f"{message}  ->  {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
