"""Export an equal-weight ensemble of trained runs as one model.onnx, in a run-like folder.

    python -m scripts.build_ensemble --runs training/runs/<a> training/runs/<b> --name b2_seed43
    -> training/runs/ensemble_b2_seed43/{model.onnx, run_info.json}
    python -m scripts.build_ensemble --runs ... --name b2_seed43_fused --fuse      # one wider GRU, same prediction

Each member is rebuilt from its run's best.pt (the same weights its own model.onnx was exported from) and the
prediction is their mean (connectome.model.EnsembleModel). Members may be GRUs or TCNs; with a TCN the graph is
merged from the members' own graphs (connectome.model.ensemble_onnx). With --fuse, plain GRU members with identical
normalisation become one GRU with block-diagonal weights (connectome.model.fuse_gru_ensemble): one state "hidden". The folder works with the run tools that only need
model.onnx: validation.compare, validation.fast_eval, scripts.build_submission (then parity and bench).
Checks before writing run_info.json: ONNX vs torch on random input, and the ensemble ONNX vs the mean of the members'
own model.onnx on the first 2,000 rows of a valid sequence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import SequenceFile
from connectome.model import EnsembleModel, build_model, export_onnx, fuse_gru_ensemble
from training.train import RUNS, git_commit
from validation.common import batched_predictor, onnx_session


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="member run directories (two or more)")
    parser.add_argument("--name", required=True, help="the folder becomes <runs dir>/ensemble_<name>")
    parser.add_argument("--fuse", action="store_true", help="export one block-diagonal GRU instead of n members")
    args = parser.parse_args()
    runs = [Path(r) for r in args.runs]
    if len(runs) < 2:
        raise SystemExit("an ensemble needs at least two runs")
    members = []
    for run in runs:
        best = torch.load(run / "best.pt", map_location="cpu")
        model = build_model(best["model_cfg"])
        model.load_state_dict(best["state_dict"])
        members.append(model)
    out = RUNS / f"ensemble_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    diff = export_onnx(fuse_gru_ensemble(members) if args.fuse else EnsembleModel(members), out / "model.onnx")

    features = SequenceFile("valid").read(0).features[None, :2000]
    ensemble = batched_predictor(onnx_session(out / "model.onnx"))(features)
    mean = np.mean([batched_predictor(onnx_session(run / "model.onnx"))(features) for run in runs], 0)
    member_diff = float(np.abs(ensemble - mean).max())
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    info = {"run": out.name, "ensemble_of": [r.name for r in runs], "weights": "equal (mean of predictions)",
            "form": "fused block-diagonal GRU" if args.fuse else "members side by side",
            "member_onnx_sha256": {r.name: sha(r / "model.onnx") for r in runs},
            "onnx_sha256": sha(out / "model.onnx"), "onnx_vs_torch_max_abs_diff": diff,
            "onnx_vs_mean_of_member_onnx_max_abs_diff": member_diff, "git_commit": git_commit()}
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(f"wrote {out}/model.onnx: onnx vs torch {diff:.1e}, vs mean of the members' own model.onnx {member_diff:.1e}")


if __name__ == "__main__":
    main()
