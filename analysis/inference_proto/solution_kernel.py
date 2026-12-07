"""Prototype submission around a hand-written GRU step. Analysis only: not the shipping solution.py.

Same contract and the same checks as submission/solution.py; only the model call differs. kernel.json picks the
kernel: "c" (gru_kernel.c through ctypes), "numpy" or "numba". weights.npz comes from analysis.inference_profile build.
"""
from pathlib import Path
import ctypes
import json
import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

N_FEATURES = 112
HERE = Path(__file__).resolve().parent


def load(here=HERE):
    meta = json.loads((here / "kernel.json").read_text())
    with np.load(here / "weights.npz") as w:
        weights = {k: w[k] for k in w.files}
    return meta, weights


class CKernel:
    def __init__(self, meta, w, features, prediction):
        K, L, H = meta["members"], meta["layers"], meta["hidden"]
        lib = ctypes.CDLL(str(HERE / meta["library"]))
        self.keep = [features, prediction]
        ptr = lambda a: ctypes.c_void_p(self.keep.append(a) or a.ctypes.data)
        float_copy = lambda a: np.array(a, dtype=np.float32, order="F" if a.ndim == 2 else "C")
        lib.gru_setup(K, L, H, N_FEATURES, ptr(w["mean"]), ptr(w["std"]), ctypes.c_float(float(w["clip"])),
                      ptr(features), ptr(prediction))
        for k in range(K):
            for l in range(L):
                W, R = float_copy(w[f"W_{k}_{l}"]), float_copy(w[f"R_{k}_{l}"])
                state = np.zeros(H, dtype=np.float32)
                lib.gru_layer(k, l, W.shape[1], ptr(W), ptr(R), ptr(w[f"b_{k}_{l}"]), ptr(w[f"brh_{k}_{l}"]), ptr(state))
            lib.gru_head(k, ptr(w[f"head_{k}"].astype(np.float32).ravel(order="C")), ptr(w[f"headb_{k}"]))
        self.step, self.reset = lib.gru_step, lib.gru_reset


class NumpyKernel:
    """One numpy expression per GRU line: the plain way, with one Python-level operation per gate."""

    def __init__(self, meta, w, features, prediction):
        self.K, self.L, self.H, self.w = meta["members"], meta["layers"], meta["hidden"], w
        self.features, self.prediction = features, prediction
        self.hs = [[np.zeros(self.H, dtype=np.float32) for _ in range(self.L)] for _ in range(self.K)]

    def reset(self):
        for member in self.hs:
            for h in member:
                h.fill(0.0)

    def step(self):
        w, H = self.w, self.H
        x0 = np.clip((self.features - w["mean"]) / w["std"], -w["clip"], w["clip"])
        total = 0.0
        for k in range(self.K):
            x = x0
            for l in range(self.L):
                h = self.hs[k][l]
                a = w[f"W_{k}_{l}"] @ x + w[f"b_{k}_{l}"]
                b = w[f"R_{k}_{l}"] @ h
                z = 1.0 / (1.0 + np.exp(-(a[:H] + b[:H])))
                r = 1.0 / (1.0 + np.exp(-(a[H:2 * H] + b[H:2 * H])))
                n = np.tanh(a[2 * H:] + r * (b[2 * H:] + w[f"brh_{k}_{l}"]))
                h[:] = (1.0 - z) * n + z * h
                x = h
            total = total + w[f"head_{k}"] @ x + w[f"headb_{k}"]
        self.prediction[:] = total / self.K


class NumbaKernel:
    """The same loops as gru_kernel.c, jitted at start-up."""

    def __init__(self, meta, w, features, prediction):
        import numba

        @numba.njit(fastmath=True, boundscheck=False)
        def layer(x, W, R, b, brh, h, H):
            H3 = 3 * H
            a = b.copy()
            c = np.zeros(H3, dtype=np.float32)
            for j in range(W.shape[1]):
                xj = x[j]
                for i in range(H3):
                    a[i] += W[j, i] * xj
            for j in range(H):
                hj = h[j]
                for i in range(H3):
                    c[i] += R[j, i] * hj
            for i in range(H):
                z = 1.0 / (1.0 + np.exp(-(a[i] + c[i])))
                r = 1.0 / (1.0 + np.exp(-(a[H + i] + c[H + i])))
                n = np.tanh(a[2 * H + i] + r * (c[2 * H + i] + brh[i]))
                h[i] = (1.0 - z) * n + z * h[i]

        @numba.njit(fastmath=True, boundscheck=False)
        def step(f, mean, std, clip, Ws, Rs, bs, brhs, hs, heads, headbs, pred, K, L, H, n_in):
            x0 = np.clip((f - mean) / std, -clip, clip).astype(np.float32)
            p0, p1 = 0.0, 0.0
            for k in range(K):
                layer(x0, Ws[k * L], Rs[k * L], bs[k * L, :], brhs[k * L, :], hs[k * L, :], H)
                for l in range(1, L):
                    layer(hs[k * L + l - 1, :], Ws[k * L + l], Rs[k * L + l], bs[k * L + l, :], brhs[k * L + l, :],
                          hs[k * L + l, :], H)
                last = hs[k * L + L - 1, :]
                p0 += float((heads[k, 0, :] * last).sum()) + headbs[k, 0]
                p1 += float((heads[k, 1, :] * last).sum()) + headbs[k, 1]
            pred[0] = p0 / K
            pred[1] = p1 / K

        K, L, H = meta["members"], meta["layers"], meta["hidden"]
        layers = [(k, l) for k in range(K) for l in range(L)]
        Ws = tuple(np.asarray(w[f"W_{k}_{l}"].T, dtype=np.float32, order="C") for k, l in layers)
        Rs = tuple(np.asarray(w[f"R_{k}_{l}"].T, dtype=np.float32, order="C") for k, l in layers)
        bs = np.stack([w[f"b_{k}_{l}"] for k, l in layers])
        brhs = np.stack([w[f"brh_{k}_{l}"] for k, l in layers])
        self.hs = np.zeros((len(layers), H), dtype=np.float32)
        heads = np.stack([w[f"head_{k}"] for k in range(K)]).astype(np.float32)
        headbs = np.stack([w[f"headb_{k}"] for k in range(K)]).astype(np.float32)
        args = (features, w["mean"], w["std"], float(w["clip"]), Ws, Rs, bs, brhs, self.hs, heads, headbs, prediction,
                K, L, H, N_FEATURES)
        self.step = lambda: step(*args)
        self.step()
        self.reset()

    def reset(self):
        self.hs.fill(0.0)


KERNELS = {"c": CKernel, "numpy": NumpyKernel, "numba": NumbaKernel}


class PredictionModel:
    def __init__(self):
        meta, weights = load()
        self.features_row = np.zeros(N_FEATURES, dtype=np.float32)
        self.prediction_row = np.zeros(2, dtype=np.float32)
        self.kernel = KERNELS[meta["kernel"]](meta, weights, self.features_row, self.prediction_row)
        self.step_kernel, self.reset_kernel = self.kernel.step, self.kernel.reset
        self.current_seq_ix = None
        self.previous_step = None

    def predict(self, data_point):
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)
        if self.current_seq_ix != seq_ix:
            if step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self.previous_step = None
            self.reset_kernel()
        if self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        self.previous_step = step

        state = np.asarray(data_point.state, dtype=np.float32)
        if state.shape != (N_FEATURES,):
            raise ValueError(f"expected {N_FEATURES} features, got shape {state.shape}")
        self.features_row[:] = state
        self.step_kernel()
        if not data_point.need_prediction:
            return None
        prediction = self.prediction_row.copy()
        first, second = prediction.tolist()
        if not (math.isfinite(first) and math.isfinite(second)):
            prediction[~np.isfinite(prediction)] = 0.0
        return prediction
