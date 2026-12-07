"""Where a row's time goes in the server loop, and what a leaner loop could do.

    python -m analysis.inference_profile build     # prototype submissions in dist/proto_* (git-ignored)
    python -m analysis.inference_profile profile   # timers, cost per stage -> reports/eda/inference_profile.json

Nothing here is shipped: submission/solution.py is timed as it is. Prototypes are directories that validation.parity
and validation.bench accept as --submission:
  proto_<name>_ort     the faster solution.py + the run's own model.onnx (the reference for wider models)
  proto_<name>_slim    the faster solution.py + a streaming-only model.onnx (same GRU kernels, fewer nodes)
  proto_<name>_c       inference_proto/gru_kernel.c through ctypes
  proto_<name>_numpy   a numpy GRU step
  proto_<name>_numba   a numba GRU step (needs numba, which is not in requirements-dev.txt: run it from a scratch venv)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
import zipfile
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"          # must precede numpy import, matching the 1-vCPU scorer

import numpy as np
import onnxruntime as ort

from connectome.data import ROOT, SequenceFile
from utils import DataPoint, SEQUENCE_LENGTH

HERE = Path(__file__).resolve().parent / "inference_proto"
OUT = ROOT / "reports" / "eda" / "inference_profile.json"
ZIPS = {"single": "submission_gru_h128_plusvalid_ep6_20261028_224205_fastsol.zip",
        "pair": "submission_ensemble_plusvalid_ep6_s42_s43_fastsol.zip"}
WIDER = {"h160": "gru_h160_20261027_215108", "h256": "gru_h256_ep6_20261102_162808"}
TEST_ROWS = 1_970 * 20_000


def read_weights(model_bytes: bytes) -> tuple[dict, dict]:
    """(meta, arrays) of a plain or ensemble GRU model.onnx: one list of layers per member, in graph order."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load_from_string(model_bytes)
    init = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    constants = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in model.graph.node if n.op_type == "Constant"}
    grus = [n for n in model.graph.node if n.op_type == "GRU"]
    heads = [n for n in model.graph.node if n.op_type == "MatMul"]
    clip_node = next(n for n in model.graph.node if n.op_type == "Clip")
    hidden = next(a.i for a in grus[0].attribute if a.name == "hidden_size")
    members = len(heads)
    layers = len(grus) // members
    prefix = "members.0." if members > 1 or "members.0.norm.mean" in init else ""
    w = {"mean": init[f"{prefix}norm.mean"].astype(np.float32), "std": init[f"{prefix}norm.std"].astype(np.float32),
         "clip": np.float32(constants[clip_node.input[2]])}
    for k in range(members):
        for l in range(layers):
            node = grus[k * layers + l]
            W, R, B = init[node.input[1]][0], init[node.input[2]][0], init[node.input[3]][0]
            b_w, b_r = B[:3 * hidden], B[3 * hidden:]
            w[f"W_{k}_{l}"], w[f"R_{k}_{l}"] = W.astype(np.float32), R.astype(np.float32)
            w[f"b_{k}_{l}"] = np.concatenate([b_w[:2 * hidden] + b_r[:2 * hidden], b_w[2 * hidden:]]).astype(np.float32)
            w[f"brh_{k}_{l}"] = b_r[2 * hidden:].astype(np.float32)
            w[f"gru_{k}_{l}"] = np.array([W.shape[1]])
        w[f"head_{k}"] = init[heads[k].input[1]].T.astype(np.float32)
        bias = f"members.{k}.head.bias" if prefix else "head.bias"
        w[f"headb_{k}"] = init[bias].astype(np.float32)
    return {"members": members, "layers": layers, "hidden": hidden}, w


def slim_onnx(model_bytes: bytes, meta: dict):
    """The same weights as a streaming-only graph: batch = time = 1 fixed, one state per layer.

    With time = 1 the GRU's Y_h (1, 1, H) already has the shape of the next layer's input and of the head's input, so
    the Transpose / Slice / Squeeze / Concat nodes go, and the members share one Sub, Div, Clip.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    source = onnx.load_from_string(model_bytes)
    init = {i.name: i for i in source.graph.initializer}
    constants = {n.output[0]: n.attribute[0].t for n in source.graph.node if n.op_type == "Constant"}
    grus = [n for n in source.graph.node if n.op_type == "GRU"]
    heads = [n for n in source.graph.node if n.op_type == "MatMul"]
    clip_node = next(n for n in source.graph.node if n.op_type == "Clip")
    k_n, l_n, hidden = meta["members"], meta["layers"], meta["hidden"]
    prefix = "members.0." if f"members.0.norm.mean" in init else ""
    keep = [init[f"{prefix}norm.mean"], init[f"{prefix}norm.std"]]
    for name, c in (("clip_min", constants[clip_node.input[1]]), ("clip_max", constants[clip_node.input[2]])):
        tensor = onnx.TensorProto()
        tensor.CopyFrom(c)
        tensor.name = name
        keep.append(tensor)
    nodes = [helper.make_node("Sub", ["features", keep[0].name], ["sub"]),
             helper.make_node("Div", ["sub", keep[1].name], ["div"]),
             helper.make_node("Clip", ["div", "clip_min", "clip_max"], ["x"])]
    in_state, out_state, predictions = [], [], []
    for k in range(k_n):
        x = "x"
        for l in range(l_n):
            node = grus[k * l_n + l]
            keep += [init[node.input[1]], init[node.input[2]], init[node.input[3]]]
            state = f"hidden_m{k}_l{l}"
            nodes.append(helper.make_node("GRU", [x, *node.input[1:4], "", state], ["", f"{state}_out"],
                                          hidden_size=hidden, linear_before_reset=1))
            in_state.append(helper.make_tensor_value_info(state, TensorProto.FLOAT, [1, 1, hidden]))
            out_state.append(helper.make_tensor_value_info(f"{state}_out", TensorProto.FLOAT, [1, 1, hidden]))
            x = f"{state}_out"
        keep += [init[heads[k].input[1]], init[f"members.{k}.head.bias" if prefix else "head.bias"]]
        last = "prediction" if k_n == 1 else f"p{k}"
        nodes += [helper.make_node("MatMul", [x, heads[k].input[1]], [f"mm{k}"]),
                  helper.make_node("Add", [keep[-1].name, f"mm{k}"], [last])]
        predictions.append(last)
    if k_n > 1:
        total = predictions[0]
        for i, p in enumerate(predictions[1:]):
            nodes.append(helper.make_node("Add", [total, p], [f"sum{i}"]))
            total = f"sum{i}"
        keep.append(numpy_helper.from_array(np.float32(k_n), "n_members"))
        nodes.append(helper.make_node("Div", [total, "n_members"], ["prediction"]))
    graph = helper.make_graph(
        nodes, "slim", [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 1, 112]), *in_state],
        [helper.make_tensor_value_info("prediction", TensorProto.FLOAT, [1, 1, 2]), *out_state], keep)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=source.ir_version)
    onnx.checker.check_model(model)
    return model


def build_one(name: str, model_bytes: bytes, solution: bytes, kernels: list[str], repeat: int = 1) -> None:
    """repeat > 1 stacks copies of the member (timing only: same bytes in separate buffers, same work per member)."""
    import onnx

    meta, w = read_weights(model_bytes)
    if repeat > 1:
        for k in range(1, repeat):
            w |= {key.replace("_0", f"_{k}", 1): value.copy() for key, value in w.items() if "_0" in key}
        meta = {**meta, "members": repeat}
    for kernel in kernels:
        target = ROOT / "dist" / f"proto_{name}_{kernel}"
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir()
        if kernel == "ort":
            (target / "model.onnx").write_bytes(model_bytes)
            (target / "solution.py").write_bytes(solution)
            continue
        if kernel == "slim":
            onnx.save(slim_onnx(model_bytes, meta), str(target / "model.onnx"))
            (target / "solution.py").write_bytes(solution)
            continue
        (target / "model.onnx").write_bytes(model_bytes)          # for parity's batched reference
        shutil.copy(HERE / "solution_kernel.py", target / "solution.py")
        np.savez(target / "weights.npz", **{k: v for k, v in w.items() if not k.startswith("gru_")})
        info = {**meta, "kernel": kernel}
        if kernel == "c":
            shutil.copy(HERE / "gru_kernel.c", target / "gru_kernel.c")
            started = time.perf_counter()
            subprocess.run(["cc", "-O3", "-mcpu=apple-m1", "-ffp-contract=fast", "-fno-math-errno", "-shared", "-fPIC",
                            "-o", str(target / "gru_kernel.so"), str(target / "gru_kernel.c")], check=True)
            info |= {"library": "gru_kernel.so", "compile_s": round(time.perf_counter() - started, 3)}
        (target / "kernel.json").write_text(json.dumps(info))
    print(f"{name}: {meta}")


class Timers:
    """The faster predict(), with a clock read between the stages. Its own clock cost is measured and subtracted."""

    def __init__(self, module):
        self.model = module.PredictionModel()
        self.names = ["parse", "copy_features", "ort_run", "swap_state", "output"]
        self.ns = np.zeros(5, dtype=np.int64)

    def predict(self, data_point, clock=time.perf_counter_ns):
        m = self.model
        t0 = clock()
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)
        if m.current_seq_ix != seq_ix:
            m.current_seq_ix = seq_ix
            m.previous_step = None
            m._reset()
        if m.previous_step is not None and step != m.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        m.previous_step = step
        t1 = clock()
        state = np.asarray(data_point.state, dtype=np.float32)
        if state.shape != (112,):
            raise ValueError
        m.features_row[:] = state
        t2 = clock()
        m.session.run_with_iobinding(m.bindings[m.turn])
        t3 = clock()
        m.turn ^= 1
        t4 = clock()
        if not data_point.need_prediction:
            self.ns += (t1 - t0, t2 - t1, t3 - t2, t4 - t3, 0)
            return None
        prediction = m.prediction_row.copy()
        first, second = prediction.tolist()
        import math
        if not (math.isfinite(first) and math.isfinite(second)):
            prediction[~np.isfinite(prediction)] = 0.0
        t5 = clock()
        self.ns += (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)
        return prediction


def clock_cost_ns(n: int = 2_000_000) -> float:
    clock = time.perf_counter_ns
    start = clock()
    for _ in range(n // 10):
        clock(); clock(); clock(); clock(); clock(); clock(); clock(); clock(); clock(); clock()
    return (clock() - start) / n


def scorer_loop(sequences: list, predict, checks: bool = True) -> float:
    """utils.ScorerStepByStep.score's row loop, without the parquet read: seconds per row."""
    total = 0
    started = time.perf_counter()
    for seq in sequences:
        predictions = np.full((SEQUENCE_LENGTH, 2), np.nan, dtype=np.float32)
        features, need, ix = seq.features, seq.need, seq.seq_ix
        for step in range(SEQUENCE_LENGTH):
            point = DataPoint(ix, step, bool(need[step]), features[step])
            value = predict(point)
            if not need[step]:
                if value is not None:
                    raise ValueError
            elif checks:
                value = np.asarray(value, dtype=np.float32)
                if value.shape != (2,) or not np.isfinite(value).all():
                    raise ValueError
                predictions[step] = value
        total += SEQUENCE_LENGTH
    return (time.perf_counter() - started) / total


class Noop:
    def __init__(self):
        self.value = np.zeros(2, dtype=np.float32)

    def predict(self, point):
        return None if not point.need_prediction else self.value


def node_profile(directory: Path, sequences: list, rows: int = 20_000) -> dict:
    """Mean kernel time per op type from onnxruntime's own profiler (µs per row; the profiler inflates small nodes)."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.enable_profiling = True
    options.enable_cpu_mem_arena = False
    with tempfile.TemporaryDirectory() as tmp:
        options.profile_file_prefix = str(Path(tmp) / "ort")
        options.optimized_model_filepath = str(Path(tmp) / "opt.onnx")
        session = ort.InferenceSession(str(directory / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
        states = {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], dtype=np.float32)
                  for i in session.get_inputs() if i.name != "features"}
        outputs = [o.name for o in session.get_outputs()]
        features = sequences[0].features
        for step in range(rows):
            result = session.run(outputs, {"features": features[step:step + 1][None], **states})
            states = dict(zip(states, result[1:]))
        path = session.end_profiling()
        events = json.loads(Path(path).read_text())
        import onnx
        kept = [n.op_type for n in onnx.load(str(Path(tmp) / "opt.onnx")).graph.node]
    per_op: dict[str, float] = {}
    per_node: dict[str, list] = {}
    for e in events:
        if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
            op = e["args"]["op_name"]
            per_op[op] = per_op.get(op, 0.0) + e["dur"] / rows
            per_node.setdefault(op, set()).add(e["name"])
    return {"us_per_row_by_op": {k: round(v, 2) for k, v in sorted(per_op.items(), key=lambda kv: -kv[1])},
            "nodes_by_op": {k: len(v) for k, v in per_node.items()}, "nodes_after_optimiser": len(kept),
            "ops_after_optimiser": sorted(kept)}


def batched_rows(directory: Path, sequences: list, n: int = 3) -> float:
    """µs/row of one onnxruntime call over whole sequences: the kernels with no per-row Python and no per-row run()."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(directory / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
    states = {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], dtype=np.float32)
              for i in session.get_inputs() if i.name != "features"}
    times = []
    for seq in sequences[:n]:
        started = time.perf_counter()
        session.run(None, {"features": seq.features[None], **states})
        times.append((time.perf_counter() - started) / SEQUENCE_LENGTH * 1e6)
    return statistics.median(times)


def threaded_pair(directory: Path, sequences: list, rows: int = 20_000) -> dict:
    """Two single-model sessions on two Python threads, one row at a time (the laptop has spare cores; the server not)."""
    from validation.common import submission

    with submission(directory) as (_, module):
        a, b = module.PredictionModel(), module.PredictionModel()
    features = sequences[0].features
    points = [DataPoint(0, s, s >= 99, features[s]) for s in range(rows)]
    start_b, done_b = threading.Semaphore(0), threading.Semaphore(0)
    box = [None]

    def worker():
        while True:
            start_b.acquire()
            if box[0] is None:
                return
            b.predict(box[0])
            done_b.release()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    started = time.perf_counter()
    for p in points:
        box[0] = p
        start_b.release()
        a.predict(p)
        done_b.acquire()
    threaded = (time.perf_counter() - started) / rows * 1e6
    box[0] = None
    start_b.release()
    a2, b2 = None, None
    with submission(directory) as (_, module):
        a2, b2 = module.PredictionModel(), module.PredictionModel()
    started = time.perf_counter()
    for p in points:
        a2.predict(p)
        b2.predict(p)
    serial = (time.perf_counter() - started) / rows * 1e6
    return {"threads_us": round(threaded, 2), "serial_us": round(serial, 2)}


def profile(args) -> None:
    from validation.common import submission

    file = SequenceFile("valid")
    started = time.perf_counter()
    sequences = list(file.iter(range(args.sequences)))
    read_us = (time.perf_counter() - started) / (args.sequences * SEQUENCE_LENGTH) * 1e6
    rows = args.sequences * SEQUENCE_LENGTH
    clock_ns = clock_cost_ns()
    results: dict = {"rows": rows, "sequences": args.sequences, "clock_ns_per_read": round(clock_ns, 1),
                     "parquet_read_us_per_row": round(read_us, 2)}
    print(f"{rows:,} rows, clock {clock_ns:.1f} ns, parquet read {read_us:.2f} us/row")

    floor = [scorer_loop(sequences, Noop().predict) * 1e6 for _ in range(3)]
    bare = [scorer_loop(sequences, Noop().predict, checks=False) * 1e6 for _ in range(3)]
    results["scorer_loop_no_model_us"] = round(statistics.median(floor), 2)
    results["scorer_loop_without_output_checks_us"] = round(statistics.median(bare), 2)
    print(f"scorer loop, no model: {statistics.median(floor):.2f} us/row "
          f"({statistics.median(bare):.2f} without its checks on the returned value)")

    for name, zip_name in ZIPS.items():
        path = ROOT / "dist" / zip_name
        entry: dict = {}
        with submission(path) as (directory, module):
            whole = []
            for _ in range(3):
                model = module.PredictionModel()
                whole.append(scorer_loop(sequences, model.predict) * 1e6)
            entry["scorer_loop_total_us"] = round(statistics.median(whole), 2)

            timed = []
            for _ in range(3):
                t = Timers(module)
                total = scorer_loop(sequences, t.predict) * 1e6
                timed.append((total, t.ns / rows / 1e3))
            total, stages = sorted(timed, key=lambda kv: kv[0])[1]
            clock_us = clock_ns / 1e3
            entry["stages_us"] = {n: round(float(v) - clock_us, 3) for n, v in zip(t.names, stages)}

            model = module.PredictionModel()
            run, bindings = model.session.run_with_iobinding, model.bindings
            features_row = model.features_row
            loop = []
            for _ in range(3):
                model._reset()
                turn = 0
                begin = time.perf_counter()
                for seq in sequences[:5]:
                    model._reset()
                    for row in seq.features:
                        features_row[:] = row
                        run(bindings[turn])
                        turn ^= 1
                loop.append((time.perf_counter() - begin) / (5 * SEQUENCE_LENGTH) * 1e6)
            entry["tight_python_loop_us"] = round(statistics.median(loop), 2)
            entry["batched_one_call_us"] = round(batched_rows(directory, sequences), 2)
            entry["ort_profiler"] = node_profile(directory, sequences)
            if name == "single":
                entry["two_threads_vs_serial"] = threaded_pair(directory, sequences)
        results[name] = entry
        print(name, json.dumps(entry, indent=1))
    OUT.write_text(json.dumps(results, indent=2))
    print(f"wrote {OUT.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "profile"])
    parser.add_argument("--sequences", type=int, default=15, help="sequences of valid to time (20,000 rows each)")
    parser.add_argument("--kernels", nargs="+", default=["slim", "c", "numpy"])
    args = parser.parse_args()
    if args.command == "profile":
        profile(args)
        return
    with zipfile.ZipFile(ROOT / "dist" / ZIPS["single"]) as z:
        solution = z.read("solution.py")
    for name, zip_name in ZIPS.items():
        with zipfile.ZipFile(ROOT / "dist" / zip_name) as z:
            build_one(name, z.read("model.onnx"), solution, args.kernels)
    with zipfile.ZipFile(ROOT / "dist" / ZIPS["single"]) as z:
        single = z.read("model.onnx")
    for repeat in (3, 4, 6):
        build_one(f"k{repeat}", single, solution, ["c"], repeat)
    for name, run in WIDER.items():
        build_one(name, (ROOT / "training" / "runs" / run / "model.onnx").read_bytes(), solution, ["ort", "slim", "c"])


if __name__ == "__main__":
    main()
