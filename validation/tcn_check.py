"""Check a TCN (model.arch: tcn) on real sequences: every way of running it gives the same predictions.

    python -m validation.tcn_check --run training/runs/<tcn run>          # its best.pt
    python -m validation.tcn_check --channels 64 --layers 10              # untrained weights, stats from train

On --sequences valid sequences, against torch on whole sequences from a zero state:
  - torch chunks: random chunks (1 row to a few thousand) with the state carried between them
  - training windows: train.py's context windows at random starts, including starts closer to the
    sequence start than the receptive field; their window rows must equal the whole-sequence rows, which is
    what makes training see exactly what inference computes
  - onnx batched: the exported graph on whole sequences (its sequence branch)
  - onnx row by row: one row at a time, sequences back to back with the state reset to zero between them, as
    solution.py does (the If's row branch)
  - onnx mixed: chunks of random length alternating with single rows, so the two branches hand the state over
  - onnx vs torch on random input (export_onnx's own check)
Exits non-zero on failure. Then build a ZIP and run validation.parity and validation.bench on it.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from connectome.data import SequenceFile
from connectome.features import fit_feature_stats
from connectome.model import TCNModel, build_model, export_onnx
from training.train import context_windows


def load(args) -> TCNModel:
    if args.run:
        best = torch.load(Path(args.run) / "best.pt", map_location="cpu")
        model = build_model(best["model_cfg"])
        model.load_state_dict(best["state_dict"])
    else:
        torch.manual_seed(args.seed)
        model = build_model({"arch": "tcn", "channels": args.channels, "kernel": args.kernel, "layers": args.layers})
        model.norm.set_stats(fit_feature_stats(SequenceFile("train").iter(range(8))))
    if not isinstance(model, TCNModel):
        raise SystemExit("not a TCN")
    return model.eval()


@torch.no_grad()
def check(model: TCNModel, sequences: list, rows: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    features = np.stack([s.features[:rows] for s in sequences])
    x = torch.from_numpy(features)
    whole = model(x, model.initial_state(len(x)))[0].numpy()
    diffs = {}

    state, parts, start = model.initial_state(len(x)), [], 0
    while start < rows:
        size = int(rng.choice([1, 2, 7, 99, 1000, 4000]))
        out, state = model(x[:, start:start + size], state)
        parts.append(out.numpy())
        start += size
    diffs["torch chunks"] = float(np.abs(np.concatenate(parts, 1) - whole).max())

    window, context = 2_000, model.receptive_field - 1
    starts = [0, 5, context // 2, context, context + 1, *rng.integers(0, rows - window, 8)]
    pick = [(i, int(s)) for i in range(len(sequences)) for s in starts if s + window <= rows]
    batch = context_windows(sequences, pick, window, context)
    xb, _, _, valid = (torch.from_numpy(a) for a in batch)
    out = model(xb, model.initial_state(len(xb)), valid)[0].numpy()[:, context:]
    diffs["training windows"] = float(max(np.abs(o - whole[i, s:s + window]).max() for o, (i, s) in zip(out, pick)))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.onnx"
        diffs["onnx vs torch (random input)"] = export_onnx(model, path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    names = model.state_names
    zeros = lambda batch: {n: s.numpy() for n, s in zip(names, model.initial_state(batch))}
    diffs["onnx batched"] = float(np.abs(session.run(None, {"features": features, **zeros(len(x))})[0] - whole).max())

    streamed = np.empty_like(whole)
    for b in range(len(x)):                                             # back to back, reset per sequence
        feeds = zeros(1)
        for t in range(rows):
            result = session.run(None, {"features": features[b:b + 1, t:t + 1], **feeds})
            streamed[b, t] = result[0][0, 0]
            feeds = dict(zip(names, result[1:]))
    diffs["onnx row by row"] = float(np.abs(streamed - whole).max())

    mixed, feeds, start = [], zeros(len(x)), 0
    while start < rows:
        size = 1 if len(mixed) % 2 else int(rng.choice([2, 7, 99, 1500]))
        result = session.run(None, {"features": features[:, start:start + size], **feeds})
        mixed.append(result[0])
        feeds = dict(zip(names, result[1:]))
        start += size
    diffs["onnx mixed"] = float(np.abs(np.concatenate(mixed, 1) - whole).max())
    diffs["prediction scale (mean |p|)"] = float(np.abs(whole).mean())
    return diffs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", help="a TCN run directory (default: untrained weights of the given shape)")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--kernel", type=int, default=2)
    parser.add_argument("--layers", type=int, default=10)
    parser.add_argument("--sequences", type=int, default=2)
    parser.add_argument("--rows", type=int, default=20_000, help="rows per sequence")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    model = load(args)
    sequences = list(SequenceFile("valid").iter(range(args.sequences)))
    print(f"TCN: {model.channels} channels, kernel {model.kernel}, {len(model.blocks)} blocks, receptive field "
          f"{model.receptive_field}; {args.sequences} x {args.rows:,} rows")
    diffs = check(model, sequences, args.rows, args.seed)
    scale = diffs.pop("prediction scale (mean |p|)")
    ok = all(d <= args.tolerance for d in diffs.values()) and np.isfinite(list(diffs.values())).all()
    for name, d in diffs.items():
        print(f"  {name:30s} max |diff| vs torch whole = {d:.1e}")
    print(f"  (prediction scale: mean |p| = {scale:.3f}; tolerance {args.tolerance:g})  ->  {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
