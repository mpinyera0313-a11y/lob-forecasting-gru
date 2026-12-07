"""Sanity checks for a run that nothing local can judge (the all-data final models).

    python -m validation.agreement --run training/runs/<alldata run> \
        --reference training/runs/gru_h128_plusvalid_ep6_20261028_224205 \
        --control training/runs/gru_h128_plusvalid_ep6_seed43_20261028_223034 [--data valid] [--sequences 100]

1. Agreement: on a seeded sample of sequences, the correlation between the run's predictions and the reference's over
   the required rows, per target: plain Pearson, and |y|-weighted on clipped values as in the metric. With --control
   (another run of the reference's recipe, e.g. its seed 43), the same for control vs reference: the yardstick for "two
   runs of one recipe agree this much". A run that agrees with the reference about as well as the control learned the
   same thing; clearly less means something went wrong.
2. Each model's WP on the sample. In-sample for a run trained on it (all models here saw valid): it shows that nothing
   broke, it does not judge.
3. Curves from metrics.jsonl at the end of each epoch (runs of different lengths are aligned by epoch): mean training
   loss since the previous check-up, and the check-up score.
Writes <run>/agreement_vs_<reference run>.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from connectome import evaluate
from connectome.data import ROOT, SequenceFile, select_indices
from utils import METRIC_CLIP
from validation.common import batched_predictor, onnx_session, resolve_model

SPLITS = ROOT / "validation" / "splits" / "train_folds.json"


def sample(data: str, n: int, seed: int) -> tuple[SequenceFile, np.ndarray]:
    """n seeded sequences of valid, or of fold 0 of train ("fold0")."""
    if data == "valid":
        file = SequenceFile("valid")
        return file, select_indices(len(file), n, seed=seed)
    file = SequenceFile("train")
    fold0 = set(json.loads(SPLITS.read_text())["folds"][0])
    return file, select_indices(len(file), n, exclude=set(range(len(file))) - fold0, seed=seed)


def correlations(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> dict:
    """Per target: Pearson(a, b), and the metric-style weighted Pearson(a, b) (clipped, weights |y|)."""
    out = {}
    for k, name in enumerate(("t0", "t1")):
        out[f"pearson_{name}"] = float(np.corrcoef(a[:, k], b[:, k])[0, 1])
        ca, cb = (np.clip(x[:, k].astype(np.float64), -METRIC_CLIP, METRIC_CLIP) for x in (a, b))
        w = np.abs(np.clip(y[:, k].astype(np.float64), -METRIC_CLIP, METRIC_CLIP))
        da, db = ca - np.average(ca, weights=w), cb - np.average(cb, weights=w)
        out[f"weighted_{name}"] = float((w * da * db).sum() / np.sqrt((w * da * da).sum() * (w * db * db).sum()))
    out["pearson"] = (out["pearson_t0"] + out["pearson_t1"]) / 2
    out["weighted"] = (out["weighted_t0"] + out["weighted_t1"]) / 2
    return out


def curve(run: Path) -> list[dict]:
    """metrics.jsonl at the check-up nearest each epoch end (needs config.yaml for the step count)."""
    config, metrics = run / "config.yaml", run / "metrics.jsonl"
    if not (config.exists() and metrics.exists()):
        return []
    from training.train import select_sequences, total_steps
    cfg = yaml.safe_load(config.read_text())
    steps = total_steps(select_sequences(cfg)[1], cfg["train"], cfg["seed"])
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    epochs = cfg["train"]["epochs"]
    out = []
    for e in range(1, epochs + 1):
        row = min(rows, key=lambda r: abs(r["step"] - steps * e / epochs))
        out.append({"epoch": e, "step": row["step"], "train_loss_mean": row.get("train_loss_mean"),
                    "checkup_all": row["all_weighted_pearson"]})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run (or ensemble folder) to check")
    parser.add_argument("--reference", required=True, help="the run it should resemble (e.g. plusvalid_ep6)")
    parser.add_argument("--control", help="another run of the reference's recipe: the agreement yardstick")
    parser.add_argument("--data", choices=("valid", "fold0"), default="valid")
    parser.add_argument("--sequences", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    runs = {"run": Path(args.run), "reference": Path(args.reference)}
    if args.control:
        runs["control"] = Path(args.control)
    file, indices = sample(args.data, args.sequences, args.seed)
    predictors = {k: batched_predictor(onnx_session(resolve_model(r))) for k, r in runs.items()}

    preds = {k: [] for k in runs}
    targets, sums = [], {k: [] for k in runs}
    for n, seq in enumerate(file.iter(indices), 1):
        targets.append(seq.targets[seq.need])
        for k, predict in predictors.items():
            p = predict(seq.features[None])[0]
            preds[k].append(p[seq.need])
            sums[k].append(evaluate.sequence_moments(seq.targets, p, seq.need))
        print(f"\r{n}/{len(indices)} {file.path.name} sequences", end="", flush=True)
    print()
    y = np.concatenate(targets)
    preds = {k: np.concatenate(v) for k, v in preds.items()}
    result = {"data": args.data, "sequences": len(indices), "rows": len(y), "seed": args.seed,
              "runs": {k: str(r) for k, r in runs.items()},
              "agreement": {"run_vs_reference": correlations(preds["run"], preds["reference"], y)},
              "wp_on_sample": {k: float(evaluate.pooled_wp(np.sum(v, 0))) for k, v in sums.items()},
              "prediction_std": {k: preds[k].std(0).tolist() for k in runs},
              "curves": {k: curve(r) for k, r in runs.items()}}
    if args.control:
        result["agreement"]["control_vs_reference"] = correlations(preds["control"], preds["reference"], y)
        result["agreement"]["run_vs_control"] = correlations(preds["run"], preds["control"], y)

    print(f"{len(indices)} {args.data} sequences, {len(y):,} required rows")
    for name, c in result["agreement"].items():
        print(f"  {name:22s} pearson {c['pearson']:.4f} (t0 {c['pearson_t0']:.4f}, t1 {c['pearson_t1']:.4f})  "
              f"weighted {c['weighted']:.4f}")
    for k, wp in result["wp_on_sample"].items():
        print(f"  WP on the sample, {k:9s} {wp:.4f}  prediction std {np.round(result['prediction_std'][k], 3).tolist()}")
    for k, rows in result["curves"].items():
        if rows:
            print(f"  curve {k:9s} " + "  ".join(
                f"ep{r['epoch']} loss {r['train_loss_mean']:.4f} chk {r['checkup_all']:.4f}" for r in rows))
    out = runs["run"] / f"agreement_vs_{runs['reference'].name}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
