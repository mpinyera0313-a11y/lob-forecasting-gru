"""Check the optional input features (connectome/features.py InputFeatures) on real sequences.

    python -m validation.inputs_check                        # every family alone, then all together
    python -m validation.inputs_check --families activity cross --rows 5000

For each set of families, on --sequences valid sequences:
  - chunked = whole: torch on whole sequences vs torch fed in random chunks (1 row to a few thousand) with the state
    carried between chunks. Equality also shows causality: a chunk's outputs never saw the rows after it.
  - onnx batched: the module exported alone to ONNX, whole sequences, vs torch.
  - onnx streaming: the ONNX module fed one row at a time, sequences back to back with the state reset to zero
    between them (as solution.py does), vs torch.
  - every output finite.
Exits non-zero on failure. The whole model's export, parity and bench are checked with train.py's export,
validation.parity and validation.bench on a built ZIP.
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
from connectome.features import FAMILIES, InputFeatures


class Exported(torch.nn.Module):
    """InputFeatures with a flat signature for export: (features, *states) -> (inputs, *states_out)."""

    def __init__(self, module: InputFeatures):
        super().__init__()
        self.module = module

    def forward(self, x, *state):
        out, new_state = self.module(x, state)
        return (out, *new_state) if new_state else out


def export(module: InputFeatures, path: Path) -> ort.InferenceSession:
    x = torch.randn(2, 16, 112)
    names = module.state_names
    axes = {"features": {0: "batch", 1: "time"}, "inputs": {0: "batch", 1: "time"}}
    for name, dim in zip(names, module.state_batch_dims):
        axes |= {name: {dim: "batch"}, f"{name}_out": {dim: "batch"}}
    torch.onnx.export(Exported(module), (x, *module.initial_state(2)), str(path), input_names=["features", *names],
                      output_names=["inputs", *(f"{n}_out" for n in names)], dynamic_axes=axes, opset_version=17,
                      dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


@torch.no_grad()
def check(families: list[str], features: np.ndarray, seed: int) -> dict:
    module = InputFeatures(families).eval()
    x = torch.from_numpy(features)
    whole = module(x, module.initial_state(len(x)))[0].numpy()

    rng = np.random.default_rng(seed)
    state, parts, start = module.initial_state(len(x)), [], 0
    while start < x.shape[1]:
        size = int(rng.choice([1, 2, 7, 99, 1000, 4000]))
        out, state = module(x[:, start:start + size], state)
        parts.append(out.numpy())
        start += size
    chunked = np.concatenate(parts, 1)

    with tempfile.TemporaryDirectory() as tmp:
        session = export(module, Path(tmp) / "inputs.onnx")
        names = module.state_names
        zeros = lambda batch: {n: s.numpy() for n, s in zip(names, module.initial_state(batch))}
        onnx_batched = session.run(None, {"features": features, **zeros(len(x))})[0]
        streamed = np.empty_like(whole)
        for b in range(len(x)):                                         # back to back, reset per sequence
            row_state = zeros(1)
            for t in range(x.shape[1]):
                result = session.run(None, {"features": features[b:b + 1, t:t + 1], **row_state})
                streamed[b, t] = result[0][0, 0]
                row_state = dict(zip(names, result[1:]))
        nodes = len(__import__("onnx").load(str(Path(tmp) / "inputs.onnx")).graph.node)
    size = sum(int(np.prod(s)) for s in module.state_shapes)
    return {"n_out": module.n_out, "derived": module.n_out - module.n_raw, "state": size,
            "onnx_nodes": nodes, "finite": bool(np.isfinite(whole).all()),
            "chunked": float(np.abs(chunked - whole).max()), "onnx_batched": float(np.abs(onnx_batched - whole).max()),
            "onnx_streaming": float(np.abs(streamed - whole).max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--families", nargs="+", help="check only this set (default: each family alone, then all)")
    parser.add_argument("--sequences", type=int, default=2)
    parser.add_argument("--rows", type=int, default=20_000, help="rows per sequence")
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    file = SequenceFile("valid")
    features = np.stack([s.features[:args.rows] for s in file.iter(range(args.sequences))])
    sets = [args.families] if args.families else [[f] for f in FAMILIES] + [list(FAMILIES)]
    print(f"{'families':66s} {'out':>4s} {'new':>4s} {'state':>5s} {'nodes':>5s}   max |diff| vs torch whole: "
          f"chunked / onnx batched / onnx streaming")
    ok = True
    for families in sets:
        r = check(families, features, args.seed)
        passed = r["finite"] and max(r["chunked"], r["onnx_batched"], r["onnx_streaming"]) <= args.tolerance
        ok &= passed
        print(f"{' '.join(families):66s} {r['n_out']:4d} {r['derived']:+4d} {r['state']:5d} {r['onnx_nodes']:5d}   "
              f"{r['chunked']:.1e} / {r['onnx_batched']:.1e} / {r['onnx_streaming']:.1e}  finite={r['finite']}  "
              f"{'PASS' if passed else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
