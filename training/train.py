"""Train a model from a YAML config into <runs dir>/<name>_<timestamp>/.

    python -m training.train --config training/configs/smoke.yaml
    python -m training.train --resume training/runs/<run>        # continue from its last.pt

A run directory holds everything needed to reproduce and ship the model:
config.yaml, feature_stats.npz, metrics.jsonl, best.pt, last.pt,
model.onnx (exported from best.pt) and run_info.json.

The config describes the experiment; command-line flags and environment
variables describe the machine and never change results:
  --runs-dir / CONNECTOME_RUNS_DIR   where run directories go (default training/runs)
  CONNECTOME_DATA_DIR                where the parquet files are (see connectome/data.py)
  --stop-after-hours                 stop cleanly before a session limit; resume later
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from connectome import evaluate
from connectome.data import ROOT, SequenceFile, SequenceFiles, select_indices
from connectome.features import fit_feature_stats
from connectome.model import build_model, export_onnx
from training.aux_targets import AuxHeads, AuxTargets
from training.losses import LOSSES, aux_pearson, delta_pearson
from utils import SEQUENCE_LENGTH

RUNS = Path(os.environ.get("CONNECTOME_RUNS_DIR", ROOT / "training" / "runs"))
SELECT_ON = "all"           # checkpoint selection mask (G3); "scored" is logged as a secondary metric


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                             text=True).stdout.strip() or cpu
    return f"{cpu} (MPS)" if device.type == "mps" else cpu


def environment() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").is_dir():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    return "local"


def rng_states() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None}


def restore_rng_states(states: dict) -> None:
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if states["cuda"] is not None and torch.cuda.is_available() and len(states["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(states["cuda"])
    if states.get("mps") is not None and torch.backends.mps.is_available():
        torch.mps.set_rng_state(states["mps"])


def save_atomic(obj: dict, path: Path) -> None:
    """Write to a temporary file, then rename: a run killed mid-save keeps the previous file intact."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_holdout(data_cfg: dict) -> list[int]:
    path = data_cfg.get("holdout_split")
    if not path:
        return []
    split_file = ROOT / path
    if not split_file.exists():
        raise SystemExit(f"{path} not found; create it with: python -m validation.splits")
    return json.loads(split_file.read_text())["folds"][data_cfg.get("holdout_fold", 0)]


def epoch_rng(seed: int, epoch: int) -> np.random.Generator:
    """Data order depends only on (seed, epoch), so a resumed run replays it and skips what was done."""
    return np.random.default_rng([seed, epoch])


def plan_epoch(indices: np.ndarray, cfg: dict, rng: np.random.Generator):
    """Yield (buffer of sequences, its windows, their shuffled order): all of an epoch's random draws, no data."""
    window = cfg["window"]
    order = rng.permutation(indices)
    for start in range(0, len(order), cfg["buffer_sequences"]):
        chunk = order[start:start + cfg["buffer_sequences"]]
        windows = []                                    # (position in chunk, window start)
        for i in range(len(chunk)):
            offset = int(rng.integers(0, window))
            windows += [(i, s) for s in range(offset, SEQUENCE_LENGTH - window + 1, window)]
        yield chunk, windows, rng.permutation(len(windows))


def total_steps(indices: np.ndarray, cfg: dict, seed: int) -> int:
    """Optimizer steps the whole run will take, counted from the seeded plan (capped by max_steps)."""
    planned = sum(-(-len(perm) // cfg["batch_size"])
                  for epoch in range(cfg["epochs"]) for _, _, perm in plan_epoch(indices, cfg, epoch_rng(seed, epoch)))
    return min(planned, cfg["max_steps"]) if cfg.get("max_steps") else planned


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict, n_steps) -> torch.optim.lr_scheduler.LRScheduler | None:
    """None for a constant lr; cosine decays from lr to lr * lr_min_ratio over the run's n_steps()."""
    schedule = cfg.get("lr_schedule", "constant")
    if schedule == "constant":
        return None
    if schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps(),
                                                          eta_min=cfg["lr"] * cfg.get("lr_min_ratio", 0.01))
    raise SystemExit(f"unknown lr_schedule {schedule!r}; use constant or cosine")


def init_source(cfg: dict, model) -> dict:
    """Load train.init_from (a {model_cfg, state_dict, source_run, ...} file, e.g. cloud/init/*.pt) into model."""
    path = ROOT / cfg["train"]["init_from"]
    src = torch.load(path, map_location="cpu", weights_only=False)            # our own file
    if src["model_cfg"] != cfg["model"]:
        raise SystemExit(f"train.init_from: {path.name} has model {src['model_cfg']}, the config {cfg['model']}")
    model.load_state_dict(src["state_dict"])
    return {"path": cfg["train"]["init_from"], "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "source_run": src.get("source_run"), "source_step": src.get("source_step")}


def select_sequences(cfg: dict) -> tuple[SequenceFile | SequenceFiles, np.ndarray, list[int], SequenceFile, np.ndarray]:
    """(training data, its sequences, holdout, eval file, check-up sequences) of a config.

    The one definition of which sequences a run reads; cloud/warm_cache.py uses it to warm exactly those.
    Training data: data.train without the holdout fold. With data.extra_train (e.g. [valid]), every sequence of those
    files is added (connectome.data.SequenceFiles, indices after train's), so the run cannot be judged on them.
    Check-ups: eval.sequences of eval.data; with eval.from_holdout they are drawn from the holdout fold of data.train
    (eval.data must then be data.train), and the rest of that fold stays unseen (validation.compare --fold0-rest).
    With data.train_on_holdout (the final all-data models) the holdout fold is trained on too: it still defines
    where the check-ups come from, but nothing is unseen any more, so check-ups are in-sample.
    With data.extra_exclude = {split: <json>, fold: k}, fold k of that split file is left out of the (single)
    extra file, e.g. valid half B, so only valid half A is trained on.
    All options default to off, which gives the same sequences as before they existed.
    """
    data, eval_cfg = cfg["data"], cfg["eval"]
    train_file = SequenceFile(data["train"])
    holdout = load_holdout(data)
    excluded = () if data.get("train_on_holdout") else holdout
    train_idx = select_indices(len(train_file), data.get("train_sequences"), excluded, cfg["seed"])
    if data.get("extra_train"):
        n_train = len(train_file)
        train_file = SequenceFiles([data["train"], *data["extra_train"]])
        extra = np.arange(n_train, len(train_file))
        if data.get("extra_exclude"):
            if len(data["extra_train"]) != 1:
                raise SystemExit("data.extra_exclude needs exactly one data.extra_train file")
            ex = data["extra_exclude"]
            dropped = json.loads((ROOT / ex["split"]).read_text())["folds"][ex["fold"]]
            extra = extra[~np.isin(extra - n_train, dropped)]
        train_idx = np.concatenate([train_idx, extra])   # train first: stats from train
    valid_file = SequenceFile(eval_cfg["data"])
    not_in_pool = ()
    if eval_cfg.get("from_holdout"):
        if eval_cfg["data"] != data["train"] or not holdout:
            raise SystemExit("eval.from_holdout draws check-ups from the holdout fold: set eval.data to data.train "
                             "and data.holdout_split")
        not_in_pool = set(range(len(valid_file))) - set(holdout)
    # eval.seed (default: seed) picks the check-up subset, so a seed-only experiment can keep the same check-ups
    valid_idx = select_indices(len(valid_file), eval_cfg.get("sequences"), not_in_pool,
                               seed=eval_cfg.get("seed", cfg["seed"]))
    return train_file, train_idx, holdout, valid_file, valid_idx


def iter_batches(file: SequenceFile, indices: np.ndarray, cfg: dict, rng: np.random.Generator, skip: int = 0,
                 context: int = 0, aux: AuxTargets | None = None):
    """Yield shuffled (features, targets, loss_mask) batches of windows.

    Sequences are read in buffers, cut into windows at a random phase, and
    each window starts from a zero state, so the first `burn_in` steps of
    every window are excluded from the loss. The random draws do not depend
    on the data, so the first `skip` batches (when resuming) are planned with
    the same draws but their sequences are not read.

    With context > 0 (a TCN: receptive field - 1), each window is
    preceded by its `context` real preceding rows, left-padded where the
    sequence starts sooner, and a fourth array `valid` marks the padding (0).
    The model's output on every window row is then exactly what inference
    computes, so there is no burn-in: the loss covers every window row that
    needs a prediction, and none of the context rows.

    With train.unscored_weight = w (the scored-rows loss test), required rows that are not scored get loss
    weight w (0 = scored rows only) and scored rows 1, multiplied into the 0/1 mask, so wpearson's |y| weights become
    |y| x (1 or w). Sequences without an is_scored column (train, in train + valid data) keep weight 1 on every
    row. Unset (the default), the mask is exactly as before.

    With aux targets (train.aux_targets), two more arrays follow: the standardised targets (B, T, k) and
    their mask (B, T, k), the loss rows that also have a target. They are computed on whole sequences, so a window can
    look past its own end; only the end of the sequence masks a row.
    """
    window, burn_in, batch_size = cfg["window"], cfg["burn_in"], cfg["batch_size"]
    loss_rows = np.arange(window) >= burn_in
    unscored = cfg.get("unscored_weight")
    files = getattr(file, "files", [file])
    if unscored is not None and (context or not any(getattr(f, "has_scored", False) for f in files)):
        raise SystemExit("train.unscored_weight needs training data with is_scored (valid) and a GRU (no context)")
    for chunk, windows, perm in plan_epoch(indices, cfg, rng):
        n_batches = -(-len(perm) // batch_size)
        if skip >= n_batches:
            skip -= n_batches
            continue
        seqs = list(file.iter(chunk))
        extras = [aux.of(seq) for seq in seqs] if aux else None
        for b in range(skip * batch_size, len(perm), batch_size):
            pick = [windows[k] for k in perm[b:b + batch_size]]
            if context:
                yield context_windows(seqs, pick, window, context)
                continue
            mask = np.stack([seqs[i].need[s:s + window] & loss_rows for i, s in pick]).astype(np.float32)
            if unscored is not None:
                mask *= np.stack([np.where(seqs[i].scored[s:s + window], 1.0, unscored) if seqs[i].scored is not None
                                  else np.ones(window) for i, s in pick]).astype(np.float32)
            batch = (np.stack([seqs[i].features[s:s + window] for i, s in pick]),
                     np.stack([seqs[i].targets[s:s + window] for i, s in pick]),
                     mask)
            if aux:
                batch += (np.stack([extras[i][0][s:s + window] for i, s in pick]),
                          np.stack([extras[i][1][s:s + window] for i, s in pick]) * (mask[..., None] > 0))
            yield batch
        skip = 0


def context_windows(seqs: list, pick: list[tuple[int, int]], window: int, context: int):
    """(features, targets, loss_mask, valid) for windows with `context` preceding rows (see iter_batches)."""
    n = len(pick)
    features = np.zeros((n, context + window, seqs[0].features.shape[1]), dtype=np.float32)
    targets = np.zeros((n, context + window, 2), dtype=np.float32)
    loss_mask = np.zeros((n, context + window), dtype=np.float32)
    valid = np.zeros((n, context + window), dtype=np.float32)
    for b, (i, s) in enumerate(pick):
        start = max(0, s - context)                                    # the sequence start limits the context
        pad = context - (s - start)
        features[b, pad:] = seqs[i].features[start:s + window]
        targets[b, context:] = seqs[i].targets[s:s + window]
        loss_mask[b, context:] = seqs[i].need[s:s + window]
        valid[b, pad:] = 1.0
    return features, targets, loss_mask, valid


def torch_predictor(model: torch.nn.Module, device: torch.device, chunk: int):
    @torch.no_grad()
    def predict(features: np.ndarray) -> np.ndarray:
        out = []
        for b in range(0, len(features), chunk):
            x = torch.from_numpy(features[b:b + chunk]).to(device)
            pred, _ = model(x, model.initial_state(len(x), device))
            out.append(pred.float().cpu().numpy())
        return np.concatenate(out)
    return predict


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip() or None
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def show(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="start a new run from this YAML")
    source.add_argument("--resume", help="continue the run in this directory from its last.pt")
    parser.add_argument("--init-from", help="new runs only: start from these weights (sets train.init_from)")
    parser.add_argument("--runs-dir", default=str(RUNS), help="parent folder for new runs [%(default)s]")
    parser.add_argument("--stop-after-hours", type=float, default=None,
                        help="stop cleanly (save, export) once this session has trained this long")
    args = parser.parse_args()

    if args.resume:
        run_dir = Path(args.resume)
        resume = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)  # our own file
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    else:
        resume = None
        cfg = yaml.safe_load(Path(args.config).read_text())
        run_dir = Path(args.runs_dir) / f"{cfg['name']}_{datetime.now():%Y%m%d_%H%M%S}"
        run_dir.mkdir(parents=True)
        if args.init_from:                              # recorded in the run's own config, so --resume keeps it
            cfg["train"]["init_from"] = args.init_from
            (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        else:
            shutil.copy(args.config, run_dir / "config.yaml")
    train_cfg, eval_cfg = cfg["train"], cfg["eval"]
    if eval_cfg.get("select", "best") not in ("best", "last"):
        raise SystemExit(f"unknown eval.select {eval_cfg['select']!r}; use best or last")

    set_seed(cfg["seed"])
    device = pick_device(cfg.get("device", "auto"))
    session = {"started": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
               "device": str(device), "device_name": device_name(device), "environment": environment(),
               "start_step": resume["step"] if resume else 0}
    print(f"run: {show(run_dir)}  device: {device} ({session['device_name']}, {session['environment']})"
          + (f"  resuming at step {resume['step']}" if resume else ""))

    train_file, train_idx, holdout, valid_file, valid_idx = select_sequences(cfg)
    print(f"train sequences: {len(train_idx)} (holdout {'trained on' if cfg['data'].get('train_on_holdout') else 'excluded'}: "
          f"{len(holdout)}"
          + "".join(f"; {'all ' if len(i) == len(f) else f'{len(i)} of '}{len(f)} of {f.path.name}"
                    for f, i in train_file.parts(train_idx)[1:]) + ")  "
          f"eval sequences: {len(valid_idx)} from {valid_file.path.name}"
          + (" (holdout fold)" if cfg["eval"].get("from_holdout") else ""))

    model = build_model(cfg["model"])
    init = init_source(cfg, model) if cfg["train"].get("init_from") else None
    if init and not resume:                             # weights and normalisation stats from a finished run
        np.savez(run_dir / "feature_stats.npz", mean=model.norm.mean.numpy(), std=model.norm.std.numpy())
        print(f"init from {init['path']} ({init['source_run']}, step {init['source_step']}): fresh optimiser and lr schedule")
    elif not resume:                                    # on resume the stats come back with the state dict
        stats = fit_feature_stats(train_file.iter(train_idx[:cfg["data"]["stats_sequences"]]), model.inputs)
        np.savez(run_dir / "feature_stats.npz", **stats)
        model.norm.set_stats(stats)
    model.to(device)

    # train.aux_targets: extra heads beside the model, trained and then dropped; off by default
    aux, aux_heads = None, None
    if train_cfg.get("aux_targets"):
        if model.kind == "tcn" or "aux_lambda" not in train_cfg:
            raise SystemExit("train.aux_targets needs a GRU or LSTM and train.aux_lambda")
        aux = (AuxTargets.from_state(resume["aux"]) if resume else
               AuxTargets.fit(train_cfg["aux_targets"], train_file.iter(train_idx[:cfg["data"]["stats_sequences"]])))
        aux_heads = AuxHeads(model, len(aux.names)).to(device)
        print(f"aux targets: {', '.join(aux.names)}; lambda {train_cfg['aux_lambda']}; heads dropped at export")
    parameters = [*model.parameters(), *(aux_heads.parameters() if aux_heads else ())]

    optimizer = torch.optim.AdamW(parameters, lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    scheduler = build_scheduler(optimizer, train_cfg, lambda: total_steps(train_idx, train_cfg, cfg["seed"]))
    if scheduler:
        print(f"lr schedule: {train_cfg['lr_schedule']} over {scheduler.T_max} steps "
              f"({train_cfg['lr']:.1e} -> {scheduler.eta_min:.1e})")
    loss_fn = LOSSES[train_cfg["loss"]]
    # train.delta_lambda: + lambda x delta_pearson; off when unset. Set to 0, the term is computed and multiplied
    # by 0, which leaves every number as without it (the check that lets the aux-screen controls serve as the delay screen's controls)
    delta_lambda = train_cfg.get("delta_lambda")
    if delta_lambda is not None:
        print(f"delta term: lambda {delta_lambda} x negative weighted Pearson of the row-to-row changes")
    metrics_path = run_dir / "metrics.jsonl"
    # loss_sum / loss_steps: training loss since the last check-up (saved, so a resumed run logs the same mean)
    state = {"step": 0, "epoch": 0, "batch_in_epoch": 0, "best_score": -np.inf, "best_step": None,
             "best_eval": None, "elapsed": 0.0, "sessions": [], "loss_sum": 0.0, "loss_steps": 0}
    if resume:
        model.load_state_dict(resume["state_dict"])
        if aux_heads:
            aux_heads.load_state_dict(resume["aux_heads"])
        optimizer.load_state_dict(resume["optimizer"])
        if scheduler:
            scheduler.load_state_dict(resume["scheduler"])
        restore_rng_states(resume["rng"])
        state = {k: resume.get(k, default) for k, default in state.items()}   # runs from before loss logging
        if (run_dir / "best.pt").exists():              # best.pt may be newer if the run died right after it
            best = torch.load(run_dir / "best.pt", map_location="cpu")
            if best["score"] > state["best_score"]:
                state.update(best_score=best["score"], best_step=best["step"], best_eval=best["eval"])
        if metrics_path.exists():                       # drop evals the resumed run will repeat
            keep = [line for line in metrics_path.read_text().splitlines() if json.loads(line)["step"] <= state["step"]]
            metrics_path.write_text("".join(line + "\n" for line in keep))
    state["sessions"].append(session)
    loss_sum = torch.tensor(state["loss_sum"], dtype=torch.float32, device=device)   # on device: no sync per step
    metrics_log = metrics_path.open("a")
    session_start = time.time()

    def elapsed() -> float:
        return state["elapsed"] + time.time() - session_start

    def save_last() -> None:
        session["end_step"] = state["step"]
        state["loss_sum"] = loss_sum.item()
        extra = {"aux": aux.state(), "aux_heads": aux_heads.state_dict()} if aux else {}
        save_atomic({"model_cfg": cfg["model"], "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict() if scheduler else None,
                     "rng": rng_states(), **state, "elapsed": elapsed(), **extra}, run_dir / "last.pt")

    def current_lr() -> float:
        return optimizer.param_groups[0]["lr"]

    def run_eval() -> None:
        model.eval()
        eval_start = time.time()
        results = evaluate.score(valid_file, valid_idx, torch_predictor(model, device, eval_cfg["batch_size"]),
                                 batch_size=eval_cfg["batch_size"])
        eval_seconds = time.time() - eval_start
        model.train()
        summary = {f"{m}_{k}": float(r[k]) for m, r in results.items() for k in ("weighted_pearson", "t0", "t1")}
        n = state["loss_steps"]
        train_loss = {"train_loss_mean": loss_sum.item() / n if n else None, "train_loss_steps": n}
        loss_sum.zero_()
        state["loss_steps"] = 0
        metrics_log.write(json.dumps({"step": state["step"], "elapsed": elapsed(), "lr": current_lr(),
                                      "eval_seconds": round(eval_seconds, 1), **train_loss, **summary}) + "\n")
        metrics_log.flush()
        value = summary[f"{SELECT_ON}_weighted_pearson"]
        # eval.select: last keeps the latest check-up in best.pt, so the export is the final weights
        improved = value > state["best_score"] or eval_cfg.get("select", "best") == "last"
        if improved:
            state.update(best_score=value, best_step=state["step"], best_eval=summary)
            save_atomic({"model_cfg": cfg["model"], "state_dict": model.state_dict(), "step": state["step"],
                         "score": value, "eval": summary}, run_dir / "best.pt")
        save_last()
        print(f"[eval step {state['step']}] {evaluate.summary(results)}{('  *kept*' if eval_cfg.get('select') == 'last' else '  *best*') if improved else ''}")

    model.train()
    context = model.receptive_field - 1 if model.kind == "tcn" else 0       # windows see their real past
    if context:
        print(f"tcn: receptive field {model.receptive_field} rows; each {train_cfg['window']}-row window gets "
              f"{context} context rows, no burn-in")
    max_steps = train_cfg.get("max_steps")
    checkpoint_every = train_cfg.get("checkpoint_every") or 0
    finished, stopped = bool(max_steps and state["step"] >= max_steps), False
    while not (finished or stopped) and state["epoch"] < train_cfg["epochs"]:
        rng = epoch_rng(cfg["seed"], state["epoch"])
        for batch in iter_batches(train_file, train_idx, train_cfg, rng, skip=state["batch_in_epoch"], context=context,
                                  aux=aux):
            x, y, m, *rest = (torch.from_numpy(a).to(device) for a in batch)
            valid = [] if aux else rest
            pred, _ = model(x, model.initial_state(len(x), device), *valid)
            loss = loss_fn(pred, y, m)
            objective = loss + train_cfg["aux_lambda"] * aux_pearson(aux_heads(), *rest) if aux else loss
            if delta_lambda is not None:
                objective = objective + delta_lambda * delta_pearson(pred, y, m)
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
            if aux:                                     # separately: the model's clip stays the control's, to the bit
                torch.nn.utils.clip_grad_norm_(aux_heads.parameters(), train_cfg["grad_clip"])
            optimizer.step()
            if scheduler:
                scheduler.step()
            loss_sum += loss.detach()
            state["loss_steps"] += 1
            state["step"] += 1
            state["batch_in_epoch"] += 1
            step = state["step"]
            if step % train_cfg["log_every"] == 0:
                print(f"epoch {state['epoch']} step {step} loss {loss.item():.5f} lr {current_lr():.2e} "
                      f"({elapsed():.0f}s)")
            if step % train_cfg["eval_every"] == 0:
                run_eval()
            elif checkpoint_every and step % checkpoint_every == 0:
                save_last()
            finished = bool(max_steps and step >= max_steps)
            stopped = bool(args.stop_after_hours and time.time() - session_start > args.stop_after_hours * 3600)
            if finished or stopped:
                break
        else:
            state["epoch"] += 1
            state["batch_in_epoch"] = 0
    finished = finished or state["epoch"] >= train_cfg["epochs"]
    if state["step"] % train_cfg["eval_every"] or state["best_step"] is None:
        run_eval()
    else:
        save_last()
    if stopped:
        print(f"stopped after {args.stop_after_hours} h at step {state['step']}; "
              f"continue with: python -m training.train --resume {show(run_dir)}")

    best = torch.load(run_dir / "best.pt", map_location="cpu")
    if aux_heads:
        aux_heads.hook.remove()
    model.load_state_dict(best["state_dict"])
    export_diff = export_onnx(model, run_dir / "model.onnx")
    commits = {s["git_commit"] for s in state["sessions"]}
    info = {
        "run": run_dir.name, "config": cfg, "finished": finished, "steps": state["step"],
        "selection": ("last check-up (eval.select: last): the final weights" if eval_cfg.get("select") == "last" else
                      f"valid WP ({SELECT_ON})" if not cfg["eval"].get("from_holdout") else
                      f"WP ({SELECT_ON}) on {len(valid_idx)} check-up sequences of the {valid_file.path.name} holdout fold"),
        "best_step": best["step"], "best_eval": best["score"],
        "best_eval_metrics": best["eval"],
        "onnx_sha256": hashlib.sha256((run_dir / "model.onnx").read_bytes()).hexdigest(),
        "onnx_vs_torch_max_abs_diff": export_diff, "git_commit": session["git_commit"],
        "torch": torch.__version__, "python": platform.python_version(), "device": str(device),
        "device_name": session["device_name"], "environment": session["environment"],
        "train_sequences": len(train_idx), "wall_seconds": elapsed(), "sessions": state["sessions"],
    }
    if init:
        info["init_from"] = init
    if aux:
        info["aux"] = aux.state()
    if cfg["data"].get("train_on_holdout"):
        info["judge"] = ("trained on every sequence with targets (holdout fold included): nothing local can judge this "
                         "run; sanity checks only (training loss, in-sample check-ups, validation.agreement)")
    elif cfg["data"].get("extra_train"):
        info["judge"] = (f"trained on all of {', '.join(cfg['data']['extra_train'])}: those scores cannot judge this run; "
                         "judge on the holdout fold without the check-ups (validation.compare --fold0-rest)")
    if len(commits) > 1:
        info["warning"] = f"sessions ran on different git commits: {sorted(map(str, commits))}"
        print(f"WARNING: {info['warning']}")
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    print(f"exported {show(run_dir)}/model.onnx (onnx vs torch diff {export_diff:.2e}); "
          f"{'last' if eval_cfg.get('select') == 'last' else 'best'} "
          f"{'check-up' if cfg['eval'].get('from_holdout') else 'valid'}-{SELECT_ON} {best['score']:.6f} "
          f"at step {best['step']}"
          + ("" if finished else "  [run not finished]"))


if __name__ == "__main__":
    main()
