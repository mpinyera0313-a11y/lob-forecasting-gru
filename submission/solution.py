"""Stateful ONNX inference callback for the competition submission.

Model-agnostic thin loop: all feature transforms live inside model.onnx
(see connectome/model.py for the contract). Inputs other than "features"
are recurrent state; outputs are the prediction followed by the updated
state in the same order. Depends only on numpy and onnxruntime.

Per-row overhead is kept low: every input and output is a
preallocated buffer bound once through IO binding, and two bindings swap the
state buffers (row t reads A and writes B, row t + 1 reads B and writes A),
so a row costs one copy of the 112 features and one onnxruntime call. The
model, its kernels and therefore the predictions are the same as with a plain
session.run.
"""
from pathlib import Path
import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import onnxruntime as ort

N_FEATURES = 112


class PredictionModel:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.use_per_session_threads = True
        # Outputs go to bound buffers, so the arena only adds bookkeeping per call (≈ 1.3 µs/row).
        options.enable_cpu_mem_arena = False
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(Path(__file__).resolve().parent / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        state_inputs = [i for i in self.session.get_inputs() if i.name != "features"]
        state_names = [i.name for i in state_inputs]
        state_shapes = [[d if isinstance(d, int) else 1 for d in i.shape] for i in state_inputs]
        output_names = [o.name for o in self.session.get_outputs()]

        # The buffers the bindings point at: written in place, never replaced.
        self.features = np.zeros((1, 1, N_FEATURES), dtype=np.float32)
        self.prediction = np.zeros((1, 1, 2), dtype=np.float32)
        self.state_buffers = [[np.zeros(shape, dtype=np.float32) for shape in state_shapes] for _ in range(2)]
        as_value = ort.OrtValue.ortvalue_from_numpy   # wraps the numpy memory on CPU, no copy
        features, prediction = as_value(self.features), as_value(self.prediction)
        states = [[as_value(b) for b in buffers] for buffers in self.state_buffers]
        self.bindings = []
        for source, target in ((states[0], states[1]), (states[1], states[0])):
            binding = self.session.io_binding()
            binding.bind_ortvalue_input("features", features)
            for name, value in zip(state_names, source):
                binding.bind_ortvalue_input(name, value)
            binding.bind_ortvalue_output(output_names[0], prediction)
            for name, value in zip(output_names[1:], target):
                binding.bind_ortvalue_output(name, value)
            self.bindings.append(binding)
        self.features_row = self.features.reshape(N_FEATURES)
        self.prediction_row = self.prediction.reshape(2)
        self.current_seq_ix = None
        self.previous_step = None
        self.turn = 0   # which binding runs next

    def _reset(self):
        for buffers in self.state_buffers:
            for buffer in buffers:
                buffer.fill(0.0)
        self.turn = 0

    def predict(self, data_point):
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)
        if self.current_seq_ix != seq_ix:
            if step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self.previous_step = None
            self._reset()
        if self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        self.previous_step = step

        state = np.asarray(data_point.state, dtype=np.float32)
        if state.shape != (N_FEATURES,):
            raise ValueError(f"expected {N_FEATURES} features, got shape {state.shape}")
        self.features_row[:] = state
        self.session.run_with_iobinding(self.bindings[self.turn])
        self.turn ^= 1
        if not data_point.need_prediction:
            return None
        prediction = self.prediction_row.copy()
        # Guard: a nonfinite output is a submission error; 0 is a neutral prediction.
        first, second = prediction.tolist()
        if not (math.isfinite(first) and math.isfinite(second)):
            prediction[~np.isfinite(prediction)] = 0.0
        return prediction


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils import ScorerStepByStep

    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()
    print(ScorerStepByStep(args.validation).score(PredictionModel()))
