"""Helpers shared by the validation scripts."""
from __future__ import annotations

import contextlib
import importlib.util
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

from connectome.data import ROOT


def onnx_session(path: str | Path, threads: int = 0) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads   # 0 = all cores (fine for offline evaluation)
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def resolve_model(path: str | Path) -> Path:
    """Accept an .onnx path, or a run / submission directory holding exactly one .onnx."""
    path = Path(path)
    if not path.is_dir():
        return path
    models = sorted(path.glob("*.onnx"))
    if len(models) != 1:
        raise SystemExit(f"expected exactly one .onnx in {path}, found {[m.name for m in models]}")
    return models[0]


def batched_predictor(session: ort.InferenceSession):
    """features (B, T, 112) -> predictions (B, T, 2), states starting at zero.

    State inputs are every input other than "features"; symbolic dimensions
    are the batch dimension (see the contract in connectome/model.py).
    """
    states = [i for i in session.get_inputs() if i.name != "features"]
    features_shape = next(i.shape for i in session.get_inputs() if i.name == "features")
    fixed_shape = features_shape[:2] == [1, 1]   # e.g. the organisers' baseline: no batching

    def zero_states(batch: int) -> dict[str, np.ndarray]:
        return {s.name: np.zeros([d if isinstance(d, int) else batch for d in s.shape], dtype=np.float32)
                for s in states}

    def predict(features: np.ndarray) -> np.ndarray:
        features = features.astype(np.float32, copy=False)
        if not fixed_shape:
            return session.run(None, {"features": features, **zero_states(features.shape[0])})[0]
        out = np.empty((*features.shape[:2], 2), dtype=np.float32)
        for b in range(features.shape[0]):
            feeds = zero_states(1)
            for t in range(features.shape[1]):
                feeds["features"] = features[b:b + 1, t:t + 1]
                pred, *new_states = session.run(None, feeds)
                feeds.update(zip((s.name for s in states), new_states))
                out[b, t] = pred[0, 0]
        return out
    return predict


@contextlib.contextmanager
def submission(path: str | Path = ROOT / "submission"):
    """Yield (directory, solution module) for a submission ZIP or directory.

    A ZIP is extracted to a temporary directory, so checks run on exactly
    what will be uploaded.
    """
    path = Path(path)
    with contextlib.ExitStack() as stack:
        if path.suffix == ".zip":
            directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            with zipfile.ZipFile(path) as archive:
                archive.extractall(directory)
        else:
            directory = path
        if not (directory / "solution.py").exists():
            raise SystemExit(f"no solution.py at the root of {path}")
        sys.path.insert(0, str(directory))
        try:
            spec = importlib.util.spec_from_file_location("submitted_solution", directory / "solution.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            yield directory, module
        finally:
            sys.path.remove(str(directory))
