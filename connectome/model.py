"""Model definition and ONNX export.

ONNX contract (relied on by submission/solution.py):
  inputs:  "features" (batch, time, 112), then one or more state tensors
  outputs: "prediction" (batch, time, 2), then the updated state tensors
           in the same order as the state inputs.
  GRU: one state ("hidden" -> "hidden_out"); LSTM: two ("hidden", "cell" -> "hidden_out", "cell_out"),
  each (layers, batch, hidden).
  With optional input features that need memory (model.inputs, connectome/features.py), their states follow, e.g.
  "inputs_votes" (batch, 4), "inputs_prices" (batch, 45), "inputs_units" (1, batch, units), each -> "<name>_out".
  TCN (model.arch: tcn): "tcn_buffer" (receptive field - 1, batch, channels) and "tcn_step" (batch, 1).
The same graph serves batched evaluation (time = 20000) and streaming
inference (time = 1).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from utils import N_FEATURES
from connectome.features import InputFeatures, Normalizer


RNNS = {"gru": nn.GRU, "lstm": nn.LSTM}


class RecurrentModel(nn.Module):
    """Normalise -> GRU/LSTM -> linear head. With inputs (model.inputs), InputFeatures computes the model's inputs
    from the raw features first; with none (the default) the model is the plain one, parameter for parameter."""

    def __init__(self, hidden: int = 128, layers: int = 2, dropout: float = 0.0, input_clip: float = 10.0,
                 rnn: str = "gru", inputs: list[str] | tuple[str, ...] = ()):
        super().__init__()
        self.hidden, self.layers, self.kind = hidden, layers, rnn
        self.inputs = InputFeatures(inputs) if inputs else None
        n_inputs = self.inputs.n_out if self.inputs else N_FEATURES
        self.norm = Normalizer(n_inputs, input_clip)
        self.rnn = RNNS[rnn](n_inputs, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 2)

    @property
    def state_names(self) -> list[str]:
        """ONNX names of the state tensors, in the order of initial_state()."""
        names = ["hidden", "cell"] if self.kind == "lstm" else ["hidden"]
        return names + (self.inputs.state_names if self.inputs else [])

    @property
    def state_batch_dims(self) -> list[int]:
        rnn = [1, 1] if self.kind == "lstm" else [1]                  # (layers, batch, hidden)
        return rnn + (self.inputs.state_batch_dims if self.inputs else [])

    def initial_state(self, batch: int, device=None):
        """Zero state: a tensor for the GRU, a (hidden, cell) pair for the LSTM; with input features that need
        memory, one flat tuple: (hidden[, cell], *input feature states)."""
        zeros = lambda: torch.zeros(self.layers, batch, self.hidden, device=device)
        state = (zeros(), zeros()) if self.kind == "lstm" else zeros()
        if not (self.inputs and self.inputs.state_names):
            return state
        return (*(state if self.kind == "lstm" else (state,)), *self.inputs.initial_state(batch, device))

    def forward(self, features: torch.Tensor, hidden):
        if self.inputs is None:
            out, hidden = self.rnn(self.norm(features), hidden)
            return self.head(out), hidden
        if not self.inputs.state_names:
            out, hidden = self.rnn(self.norm(self.inputs(features)[0]), hidden)
            return self.head(out), hidden
        n_rnn = 2 if self.kind == "lstm" else 1
        x, inputs_state = self.inputs(features, tuple(hidden[n_rnn:]))
        rnn_state = tuple(hidden[:n_rnn]) if self.kind == "lstm" else hidden[0]
        out, rnn_state = self.rnn(self.norm(x), rnn_state)
        return self.head(out), (*(rnn_state if self.kind == "lstm" else (rnn_state,)), *inputs_state)


def _flat(state) -> list[torch.Tensor]:
    return list(state) if isinstance(state, tuple) else [state]


class EnsembleModel(nn.Module):
    """Equal-weight mean of several models' predictions, as one graph.

    Its states are the members' states in order, named <state>_m<i> (e.g. hidden_m0, hidden_m1), so the ONNX contract
    and solution.py are unchanged: one exported file runs all members on every row.
    """

    def __init__(self, members: list[RecurrentModel]):
        super().__init__()
        self.members = nn.ModuleList(members)

    @property
    def state_names(self) -> list[str]:
        return [f"{name}_m{i}" for i, m in enumerate(self.members) for name in m.state_names]

    @property
    def state_batch_dims(self) -> list[int]:
        return [d for m in self.members for d in m.state_batch_dims]

    def initial_state(self, batch: int, device=None) -> tuple[torch.Tensor, ...]:
        return tuple(t for m in self.members for t in _flat(m.initial_state(batch, device)))

    def forward(self, features: torch.Tensor, state):
        predictions, new_state, k = [], [], 0
        for m in self.members:
            n = len(m.state_names)
            prediction, member_state = m(features, state[k] if n == 1 else tuple(state[k:k + n]))
            predictions.append(prediction)
            new_state += _flat(member_state)
            k += n
        return sum(predictions) / len(predictions), tuple(new_state)


def fuse_gru_ensemble(members: list[RecurrentModel]) -> RecurrentModel:
    """The equal-weight mean of plain GRU members as one wider GRU (hidden = sum of the members' hidden sizes).

    Each member keeps its own block of units: layer 1's input weights are stacked (all members read the same
    normalised inputs), every other weight matrix is block-diagonal per gate, biases are concatenated, and the head
    is the members' heads side by side, scaled by 1/n. GRU gates act unit by unit, so no block reads another and the
    prediction equals EnsembleModel's up to float rounding, with one GRU node instead of n. Requires the same layers,
    input_clip and normalisation statistics in every member, and no model.inputs.
    """
    first = members[0]
    for m in members:
        if m.kind != "gru" or m.inputs is not None or m.layers != first.layers or m.norm.clip != first.norm.clip:
            raise ValueError("fusing needs plain GRU members with the same layers and input_clip")
        if not (torch.equal(m.norm.mean, first.norm.mean) and torch.equal(m.norm.std, first.norm.std)):
            raise ValueError("fusing needs identical normalisation statistics in every member")
    sizes = [m.hidden for m in members]
    fused = RecurrentModel(hidden=sum(sizes), layers=first.layers, input_clip=first.norm.clip)
    fused.norm.load_state_dict(first.norm.state_dict())

    def gates(name: str) -> list[list[torch.Tensor]]:
        """Per member, the parameter split into its 3 gate blocks (r, z, n), as stacked by nn.GRU."""
        return [getattr(m.rnn, name).detach().chunk(3) for m in members]

    with torch.no_grad():
        for layer in range(first.layers):
            for kind in ("ih", "hh"):
                weights = gates(f"weight_{kind}_l{layer}")
                stack = kind == "ih" and layer == 0                 # members share the 112 inputs
                fused_gates = [torch.cat(w) if stack else torch.block_diag(*w) for w in zip(*weights)]
                getattr(fused.rnn, f"weight_{kind}_l{layer}").copy_(torch.cat(fused_gates))
                biases = gates(f"bias_{kind}_l{layer}")
                getattr(fused.rnn, f"bias_{kind}_l{layer}").copy_(torch.cat([torch.cat(b) for b in zip(*biases)]))
        fused.head.weight.copy_(torch.cat([m.head.weight for m in members], 1) / len(members))
        fused.head.bias.copy_(sum(m.head.bias for m in members) / len(members))
    return fused


class TCNModel(nn.Module):
    """Normalise -> Linear -> residual blocks of one causal dilated convolution -> linear head.

    Block i (dilation d_i = 2^i, kernel k): x <- ReLU(x + W_i [x(t), x(t - d_i), ..., x(t - (k - 1) d_i)] + b_i), a
    residual block in the post-activation form, so that streaming folds the residual into the block's one Gemm
    (identity added to the current-tap weight): one onnxruntime node per block. The receptive field is 1 + (k - 1)(2^layers - 1) rows. The state holds each block's past inputs in a ring:
    "tcn_buffer" (N, batch, C) with N = receptive field - 1, where block i owns rows offsets[i] .. + (k - 1) d_i and
    the row for time tau sits at slot tau mod (k - 1) d_i, and "tcn_step" (batch, 1), the rows seen so far (the same
    for every batch element). Zeros are a sequence start: every block sees zero inputs before row 0, i.e. causal
    zero padding. Exported by tcn_onnx() as one graph whose If takes a few-node path for one row at a time.
    """

    def __init__(self, channels: int = 64, kernel: int = 2, layers: int = 10, input_clip: float = 10.0):
        super().__init__()
        self.kind, self.channels, self.kernel = "tcn", channels, kernel
        self.dilations = [2 ** i for i in range(layers)]
        self.lengths = [(kernel - 1) * d for d in self.dilations]                 # ring rows per block
        self.offsets = np.cumsum([0, *self.lengths[:-1]]).tolist()
        self.receptive_field = 1 + sum(self.lengths)
        self.inputs = None                                                        # no model.inputs
        self.norm = Normalizer(N_FEATURES, input_clip)
        self.proj = nn.Linear(N_FEATURES, channels)
        self.blocks = nn.ModuleList(nn.Linear(kernel * channels, channels) for _ in self.dilations)
        self.head = nn.Linear(channels, 2)

    state_names = ["tcn_buffer", "tcn_step"]
    state_batch_dims = [1, 0]

    def initial_state(self, batch: int, device=None) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.zeros(sum(self.lengths), batch, self.channels, device=device),
                torch.zeros(batch, 1, device=device))

    def forward(self, features: torch.Tensor, state, valid: torch.Tensor | None = None):
        """valid (batch, time), training only: 0 marks left padding, whose block inputs are zeroed like the rows
        before a sequence start, so a window with fewer context rows than the receptive field stays exact."""
        buffer, step = state
        x = self.proj(self.norm(features))
        n, t0 = x.shape[1], int(step[0, 0])
        mask = None if valid is None else valid.unsqueeze(-1).to(x.dtype)
        rings = []
        for block, d, length, offset in zip(self.blocks, self.dilations, self.lengths, self.offsets):
            if mask is not None:
                x = x * mask
            slots = offset + (t0 + torch.arange(length, device=x.device)) % length    # times t0 - length .. t0 - 1
            z = torch.cat([buffer[slots].transpose(0, 1), x], 1)
            taps = [z[:, length - j * d:length - j * d + n] for j in range(self.kernel)]
            rows = n + (torch.arange(length, device=x.device) - t0 - n) % length       # slot s <- its latest time
            rings.append(z[:, rows].transpose(0, 1))
            x = torch.relu(x + block(torch.cat(taps, -1)))
        return self.head(x), (torch.cat(rings, 0), step + n)


def tcn_onnx(model: TCNModel):
    """The TCN as an ONNX model: If(time == 1) picks a row-by-row branch with few nodes, else a sequence branch.

    Both branches read and write the same ring state (see TCNModel), so chunks of any length can follow one another.
    Row branch: one Gather of every block's past rows, one batched MatMul for all past taps, then per block one
    Gemm + ReLU (residual folded into the weight). The branches return only the ring rows to write and their slots (the row branch: one row
    per block), and one ScatterND after the If writes them: an If copies its outputs, and copying the whole ring out
    of the row branch cost ≈ 8 µs/row at 64 channels.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    f32 = lambda a: np.asarray(a, dtype=np.float32)
    i64 = lambda a: np.asarray(a, dtype=np.int64)
    k, n_blocks, channels = model.kernel, len(model.blocks), model.channels
    weights = [b.weight.detach().numpy() for b in model.blocks]                  # (C, k C): taps lag 0, d, 2d, ...
    inits = {
        "mean": f32(model.norm.mean), "std": f32(model.norm.std),
        "clip_lo": f32(-model.norm.clip), "clip_hi": f32(model.norm.clip),
        "proj_w": f32(model.proj.weight.detach()), "proj_b": f32(model.proj.bias.detach()),
        "head_w": f32(model.head.weight.detach()), "head_b": f32(model.head.bias.detach()),
        "one": f32([1.0]), "one_i": i64([1]), "two_i": i64([2]),
    }
    nodes_top, row, seq = [], [], []
    node = lambda nodes, op, ins, outs, **kw: nodes.append(helper.make_node(op, ins, outs, **kw)) or outs[0]

    # ---- row branch. Taps: entry (j - 1) * L + i is block i's lag-j input, so the first L are the oldest (lag k - 1
    # for k = 2): reading x(t - (k - 1) d) and writing x(t) use the same slot, t mod (k - 1) d.
    lags = [(k - 1 - j, i) for j in range(k - 1) for i in range(n_blocks)]          # (lag multiple, block)
    lengths, offsets = model.lengths, model.offsets
    inits["tap_shift"] = f32([[lengths[i] - lag * model.dilations[i]] for lag, i in lags])
    inits["tap_length"] = f32([[lengths[i]] for _, i in lags])
    inits["tap_offset"] = f32([[offsets[i]] for _, i in lags])
    # past taps of block i as one matrix: rows in the gathered order (lag k - 1 first), (L, (k - 1) C, C)
    inits["past_w"] = f32(np.stack([np.concatenate([w[:, lag * channels:(lag + 1) * channels].T
                                                    for lag in range(k - 1, 0, -1)]) for w in weights]))
    inits["past_b"] = f32(np.stack([b.bias.detach().numpy() for b in model.blocks])[:, None, :])
    for i, w in enumerate(weights):
        inits[f"now_w{i}"] = f32(w[:, :channels].T + np.eye(channels))                     # + identity: residual
    inits["shape_row"], inits["shape_flat"] = i64([-1, N_FEATURES]), i64([-1, channels])
    inits["shape_ring"] = i64([n_blocks, -1, channels])
    inits["first"], inits["axis0"] = i64([0]), i64([0])
    if k > 2:
        inits["n_blocks"] = i64([n_blocks])
        inits["shape_taps"] = i64([k - 1, n_blocks, -1, channels])
        inits["shape_past"] = i64([n_blocks, -1, (k - 1) * channels])

    f = node(row, "Reshape", ["features", "shape_row"], ["r_f"])
    f = node(row, "Clip", [node(row, "Div", [node(row, "Sub", [f, "mean"], ["r_c"]), "std"], ["r_n"]),
                           "clip_lo", "clip_hi"], ["r_z"])
    x = node(row, "Gemm", [f, "proj_w", "proj_b"], ["r_x0"], transB=1)
    t = node(row, "Slice", ["tcn_step", "first", "one_i", "axis0"], ["r_t"])                  # (1, 1)
    slot = node(row, "Mod", [node(row, "Add", [t, "tap_shift"], ["r_ts"]), "tap_length"], ["r_tm"], fmod=1)
    index = node(row, "Cast", [node(row, "Add", [slot, "tap_offset"], ["r_slot"])], ["r_slots" if k == 2 else "r_idx"],
                 to=TensorProto.INT64)                                                         # (M, 1)
    past = node(row, "Gather", ["tcn_buffer", index], ["r_g"], axis=0)                         # (M, 1, B, C)
    if k > 2:
        past = node(row, "Reshape", [past, "shape_taps"], ["r_g4"])                           # (k-1, L, B, C)
        past = node(row, "Transpose", [past], ["r_gt"], perm=[1, 2, 0, 3])                    # (L, B, k-1, C)
        past = node(row, "Reshape", [past, "shape_past"], ["r_gp"])                           # (L, B, (k-1) C)
    else:
        inits["past_w"] = inits["past_w"][:, None]                                           # (L, 1, C, C)
        inits["past_b"] = inits["past_b"][:, None]
    q = node(row, "Add", [node(row, "MatMul", [past, "past_w"], ["r_pm"]), "past_b"], ["r_pq"])
    q = node(row, "Reshape", [q, "shape_flat"], ["r_qf"])                                    # (L B, C)
    parts = [f"r_q{i}" for i in range(n_blocks)]
    node(row, "Split", [q], parts, axis=0)
    inputs_seen = []
    for i in range(n_blocks):
        inputs_seen.append(x)
        x = node(row, "Relu", [node(row, "Gemm", [x, f"now_w{i}", parts[i]], [f"r_v{i}"])], [f"r_x{i + 1}"])
    pred = node(row, "Gemm", [x, "head_w", "head_b"], ["r_p2"], transB=1)
    node(row, "Unsqueeze", [pred, "one_i"], ["r_pred"])
    node(row, "Reshape", [node(row, "Concat", inputs_seen, ["r_new"], axis=0), "shape_ring"], ["r_rows"])
    if k > 2:                                                                               # k = 2: all slots
        node(row, "Slice", [index, "first", "n_blocks", "axis0"], ["r_slots"])
    node(row, "Add", ["tcn_step", "one"], ["r_step"])

    # ---- sequence branch: any length n, the same arithmetic as TCNModel.forward
    inits["proj_w_t"] = f32(model.proj.weight.detach().T)
    inits["head_w_t"] = f32(model.head.weight.detach().T)
    shape = node(seq, "Shape", ["features"], ["s_shape"])
    n = node(seq, "Slice", [shape, "one_i", "two_i", "axis0"], ["s_n"])                     # (1,) int64
    t = node(seq, "Cast", [node(seq, "Slice", ["tcn_step", "first", "one_i", "axis0"], ["s_tf"])],
             ["s_t2"], to=TensorProto.INT64)
    t = node(seq, "Reshape", [t, "one_i"], ["s_t"])                                          # (1,) int64
    tn = node(seq, "Add", [t, n], ["s_tn"])
    z = node(seq, "Clip", [node(seq, "Div", [node(seq, "Sub", ["features", "mean"], ["s_c"]), "std"], ["s_n0"]),
                           "clip_lo", "clip_hi"], ["s_z"])
    x = node(seq, "Add", [node(seq, "MatMul", [z, "proj_w_t"], ["s_pm"]), "proj_b"], ["s_x0"])
    rings = []
    for i, (d, length, offset) in enumerate(zip(model.dilations, lengths, offsets)):
        inits[f"ar{i}"], inits[f"len{i}"], inits[f"off{i}"] = i64(np.arange(length)), i64([length]), i64([offset])
        hist = node(seq, "Add", [node(seq, "Mod", [node(seq, "Add", [t, f"ar{i}"], [f"s_ha{i}"]), f"len{i}"],
                                      [f"s_hm{i}"]), f"off{i}"], [f"s_hs{i}"])
        hist = node(seq, "Transpose", [node(seq, "Gather", ["tcn_buffer", hist], [f"s_hg{i}"], axis=0)],
                    [f"s_h{i}"], perm=[1, 0, 2])
        zi = node(seq, "Concat", [hist, x], [f"s_z{i}"], axis=1)                              # (B, length + n, C)
        taps = []
        for j in range(k):
            inits[f"st{i}_{j}"] = i64([length - j * d])
            end = node(seq, "Add", [f"st{i}_{j}", n], [f"s_e{i}_{j}"])
            taps.append(node(seq, "Slice", [zi, f"st{i}_{j}", end, "one_i"], [f"s_tap{i}_{j}"]))
        u = node(seq, "Concat", taps, [f"s_u{i}"], axis=2)
        inits[f"w{i}"], inits[f"b{i}"] = f32(weights[i].T), f32(model.blocks[i].bias.detach())
        h = node(seq, "Add", [node(seq, "MatMul", [u, f"w{i}"], [f"s_m{i}"]), f"b{i}"], [f"s_a{i}"])
        rows = node(seq, "Add", [node(seq, "Mod", [node(seq, "Sub", [f"ar{i}", tn], [f"s_ra{i}"]), f"len{i}"],
                                      [f"s_rm{i}"]), n], [f"s_rows{i}"])
        rings.append(node(seq, "Transpose", [node(seq, "Gather", [zi, rows], [f"s_rg{i}"], axis=1)],
                          [f"s_ring{i}"], perm=[1, 0, 2]))
        x = node(seq, "Relu", [node(seq, "Add", [x, h], [f"s_r{i}"])], [f"s_x{i + 1}"])
    node(seq, "Add", [node(seq, "MatMul", [x, "head_w_t"], ["s_hm"]), "head_b"], ["s_pred"])
    node(seq, "Concat", rings, ["s_rows"], axis=0)                                           # every slot
    inits["all_slots"] = i64(np.arange(sum(lengths))[:, None])
    node(seq, "Identity", ["all_slots"], ["s_slots"])
    node(seq, "Add", ["tcn_step", node(seq, "Cast", [n], ["s_nf"], to=TensorProto.FLOAT)], ["s_step"])

    value = lambda name, dims=None, kind=TensorProto.FLOAT: helper.make_tensor_value_info(name, kind, dims)

    def branch(nodes, prefix):
        """A branch with its own copy of the weights it reads: outer-scope tensors are implicit inputs of the If,
        which onnxruntime sets up on every call (≈ 8 µs/row for ≈ 40 weights)."""
        used = sorted({i for n in nodes for i in n.input if i in inits})
        for n in nodes:
            n.input[:] = [f"{prefix}w_{i}" if i in inits else i for i in n.input]
        return helper.make_graph(
            nodes, prefix, [], [value(f"{prefix}_pred"), value(f"{prefix}_slots", None, TensorProto.INT64),
                                value(f"{prefix}_rows"), value(f"{prefix}_step")],
            [numpy_helper.from_array(inits[u], f"{prefix}w_{u}") for u in used])
    is_row = node(nodes_top, "Equal", [node(nodes_top, "Slice", [node(nodes_top, "Shape", ["features"], ["shape"]),
                                                                  "one_i", "two_i", "axis0"], ["time"]),
                                       "one_i"], ["is_row"])
    nodes_top.append(helper.make_node("If", [is_row], ["prediction", "slots", "rows", "tcn_step_out"],
                                      then_branch=branch(row, "r"), else_branch=branch(seq, "s")))
    node(nodes_top, "ScatterND", ["tcn_buffer", "slots", "rows"], ["tcn_buffer_out"])
    graph = helper.make_graph(
        nodes_top, "tcn",
        [value("features", ["batch", "time", N_FEATURES]), value("tcn_buffer", [sum(lengths), "batch", channels]),
         value("tcn_step", ["batch", 1])],
        [value("prediction", ["batch", "time", 2]), value("tcn_buffer_out", [sum(lengths), "batch", channels]),
         value("tcn_step_out", ["batch", 1])],
        [numpy_helper.from_array(inits[name], name) for name in ("one_i", "two_i", "axis0")])
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8,
                                   producer_name="connectome.model.tcn_onnx")
    onnx.checker.check_model(onnx_model)
    return onnx_model


def _torch_export(model: nn.Module, args: tuple, path: str | Path) -> None:
    states = model.state_names                                              # the tuple is flattened in this order
    batch_dim = dict(zip(states, model.state_batch_dims))
    torch.onnx.export(
        model, args, str(path),
        input_names=["features", *states], output_names=["prediction", *(f"{s}_out" for s in states)],
        dynamic_axes={"features": {0: "batch", 1: "time"}, "prediction": {0: "batch", 1: "time"},
                      **{s: {batch_dim[s]: "batch"} for s in states},
                      **{f"{s}_out": {batch_dim[s]: "batch"} for s in states}},
        opset_version=17, dynamo=False,
    )


def ensemble_onnx(model: EnsembleModel):
    """EnsembleModel as one ONNX graph built from its members' own graphs, for members torch.onnx.export cannot
    trace (a TCN). Member i's names get the prefix "m<i>/" (inside If branches too), its states become
    <state>_m<i> -> <state>_m<i>_out as in EnsembleModel, and the prediction is Sum / n, like EnsembleModel's mean."""
    import tempfile

    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes, inits = [], []
    inputs = [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", "time", N_FEATURES])]
    outputs, predictions = [], []
    for i, member in enumerate(model.members):
        if isinstance(member, TCNModel):
            graph = tcn_onnx(member).graph
        else:
            with tempfile.TemporaryDirectory() as tmp:
                _torch_export(member, (torch.randn(2, 8, N_FEATURES), member.initial_state(2)), Path(tmp) / "m.onnx")
                graph = onnx.load(str(Path(tmp) / "m.onnx")).graph
        rename = {"features": "features", "prediction": f"m{i}/prediction"}
        rename |= {v.name: f"{v.name}_m{i}" for v in graph.input if v.name != "features"}
        rename |= {v.name: f"{v.name[:-len('_out')]}_m{i}_out" for v in graph.output if v.name != "prediction"}
        name = lambda n, i=i, rename=rename: rename.get(n, f"m{i}/{n}") if n else n

        def renamed(graph_nodes):
            out = []
            for original in graph_nodes:
                n = onnx.NodeProto()
                n.CopyFrom(original)
                n.name = name(n.name)
                n.input[:] = [name(x) for x in n.input]
                n.output[:] = [name(x) for x in n.output]
                for attribute in n.attribute:
                    for sub in [attribute.g] if attribute.type == onnx.AttributeProto.GRAPH else attribute.graphs:
                        new_nodes = renamed(sub.node)
                        del sub.node[:]
                        sub.node.extend(new_nodes)
                        for v in [*sub.output, *sub.initializer]:
                            v.name = name(v.name)
                out.append(n)
            return out

        nodes += renamed(graph.node)
        for init in graph.initializer:
            inits.append(numpy_helper.from_array(numpy_helper.to_array(init), name(init.name)))
        for v in graph.input:
            if v.name != "features":
                copy = onnx.ValueInfoProto()
                copy.CopyFrom(v)
                copy.name = name(v.name)
                inputs.append(copy)
        for v in graph.output:
            if v.name != "prediction":
                copy = onnx.ValueInfoProto()
                copy.CopyFrom(v)
                copy.name = name(v.name)
                outputs.append(copy)
        predictions.append(name("prediction"))
    inits.append(numpy_helper.from_array(np.asarray(len(model.members), dtype=np.float32), "ensemble_n"))
    nodes.append(helper.make_node("Sum", predictions, ["ensemble_sum"]))
    nodes.append(helper.make_node("Div", ["ensemble_sum", "ensemble_n"], ["prediction"]))
    prediction = helper.make_tensor_value_info("prediction", TensorProto.FLOAT, ["batch", "time", 2])
    graph = helper.make_graph(nodes, "ensemble", inputs, [prediction, *outputs], inits)
    merged = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8,
                               producer_name="connectome.model.ensemble_onnx")
    onnx.checker.check_model(merged)
    return merged


def build_model(cfg: dict) -> RecurrentModel | TCNModel:
    """model.arch: gru (default; RecurrentModel, also the LSTM via rnn: lstm) | tcn (TCNModel)."""
    cfg = dict(cfg)
    if cfg.pop("arch", "gru") == "tcn":
        return TCNModel(**cfg)
    return RecurrentModel(**cfg)


def export_onnx(model: RecurrentModel | TCNModel | EnsembleModel, path: str | Path, check_steps: int = 64) -> float:
    """Export to ONNX and return the max abs difference to torch on random input."""
    import onnxruntime as ort

    model = model.to("cpu").eval()
    x = torch.randn(2, check_steps, N_FEATURES)
    h = model.initial_state(2)
    states = model.state_names                                              # the tuple is flattened in this order
    if isinstance(model, TCNModel):
        import onnx
        onnx.save(tcn_onnx(model), str(path))
    elif isinstance(model, EnsembleModel) and any(isinstance(m, TCNModel) for m in model.members):
        import onnx
        onnx.save(ensemble_onnx(model), str(path))
    else:
        _torch_export(model, (x, h), path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    h_in = h if isinstance(h, tuple) else (h,)
    onnx_pred, *_ = session.run(None, {"features": x.numpy(), **{s: t.numpy() for s, t in zip(states, h_in)}})
    with torch.no_grad():
        torch_pred, _ = model(x, h)
    return float(np.abs(onnx_pred - torch_pred.numpy()).max())
