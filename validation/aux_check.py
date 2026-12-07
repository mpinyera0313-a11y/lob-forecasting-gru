"""Check the aux targets: future rows only, masked at the end, heads absent from the export.

    python -m validation.aux_check [--sequences 5]                       # the targets, on real sequences
    python -m validation.aux_check --run <aux run> --control <its control>   # the exported model of a finished run

Targets: on real sequences, for several rows t, every row before t is replaced by noise: the targets at t and later
must not change. Row t itself may only be the baseline of the first move: on a row where t and t + 1 are both book events
(so the event rows stay as they are), adding 1 to the two columns at row t must move each target at t by exactly -1. The
last rows of every target must be masked.
Export: the run's model.onnx must have the control's graph (same nodes, initializer names and shapes, inputs, outputs),
and no tensor of the heads.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from connectome.data import SequenceFile
from training.aux_targets import book_events, sequence_targets

NAMES = ["b_ev1", "b_ev3", "a_ev3", "b_ev10"]


def check_targets(n: int) -> None:
    file = SequenceFile("train")
    rng = np.random.default_rng(0)
    for index in rng.choice(len(file), n, replace=False):
        seq = file.read(int(index))
        values, valid = sequence_targets(seq.features, NAMES)
        for t in (100, 5_000, 12_345, 19_000):
            noisy = seq.features.copy()
            noisy[:t] = rng.normal(size=(t, noisy.shape[1]))
            changed, changed_valid = sequence_targets(noisy, NAMES)
            if not (np.array_equal(changed[t:], values[t:]) and np.array_equal(changed_valid[t:], valid[t:])):
                raise SystemExit(f"sequence {index}: rows before {t} changed a target at or after {t}")
        events = book_events(seq.features)
        for t in rng.choice(np.flatnonzero(events[:-1] & events[1:]), 20):
            shifted = seq.features.copy()
            shifted[t, :2] += 1.0                               # the two columns the targets read
            moved, _ = sequence_targets(shifted, NAMES)
            if not np.allclose(moved[t][valid[t]], values[t][valid[t]] - 1.0, atol=1e-5):
                raise SystemExit(f"sequence {index}: row {t} acts on its own target as more than the baseline")
        tail = {k: int((~valid[:, j]).sum()) for j, k in enumerate(NAMES)}
        if any(v == 0 or valid[-v:, j].any() for j, v in enumerate(tail.values())):
            raise SystemExit(f"sequence {index}: the end of the sequence is not masked")
        print(f"sequence {index}: future rows only, masked at the end {tail}")
    print(f"PASS: {n} sequences, {NAMES}")


def graph(path: Path) -> tuple:
    import onnx

    model = onnx.load(str(path))
    return ([(n.op_type, tuple(n.input), tuple(n.output), [a.SerializeToString() for a in n.attribute
                                                           if a.name != "value"]) for n in model.graph.node],
            sorted((i.name, tuple(i.dims), i.data_type) for i in model.graph.initializer),
            [i.SerializeToString() for i in model.graph.input], [o.SerializeToString() for o in model.graph.output])


def check_export(run: Path, control: Path) -> None:
    a, b = graph(run / "model.onnx"), graph(control / "model.onnx")
    names = ("nodes", "initializers", "inputs", "outputs")
    different = [n for n, x, y in zip(names, a, b) if x != y]
    if different:
        raise SystemExit(f"FAIL: {run.name} differs from {control.name} in {different}")
    print(f"PASS: {run.name} has the graph of {control.name}: {len(a[0])} nodes, {len(a[1])} initializers, no aux tensor")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences", type=int, default=5)
    parser.add_argument("--run")
    parser.add_argument("--control")
    args = parser.parse_args()
    if args.run:
        check_export(Path(args.run), Path(args.control))
    else:
        check_targets(args.sequences)


if __name__ == "__main__":
    main()
