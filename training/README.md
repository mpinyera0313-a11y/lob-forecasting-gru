# Training

Training code only; nothing here is shipped in the submission ZIP.

- `train.py`: entry point: `python -m training.train --config training/configs/<name>.yaml`;
  continue an interrupted run with `python -m training.train --resume <run dir>`
- `losses.py`: `wpearson` (negative batch Weighted Pearson, same form as the metric) and `wmse`
- `configs/`: one YAML per experiment; the seed, data subset, model and optimiser are all in the config.
  `model.inputs` (optional, default none) switches on input-feature families computed inside the model
  (`connectome/features.py` `InputFeatures`), e.g. `inputs: [activity]`
- `runs/<name>_<timestamp>/`: git-ignored run output: `config.yaml`, `feature_stats.npz`,
  `metrics.jsonl`, `best.pt` (highest valid WP on all required rows), `last.pt` (full resumable state:
  model, optimiser, step/epoch, RNG states; written every `checkpoint_every` steps and at every eval),
  `model.onnx` (exported from `best.pt`), `run_info.json` (commit, device name, environment, one entry per session)

The config describes the experiment. Flags and environment variables describe the machine and never change results:

| Setting | Flag | Environment variable | Default |
|---|---|---|---|
| where run directories go | `--runs-dir` | `CONNECTOME_RUNS_DIR` | `training/runs` |
| where the parquet files are | – | `CONNECTOME_DATA_DIR` (read by every tool) | `datasets` |
| stop cleanly before a session limit | `--stop-after-hours` | – | none |

A resumed run gives the same weights as an uninterrupted one on CPU: the data order depends only on
(seed, epoch), so resuming replays the epoch's plan and skips the batches already done.

Model definition, feature transforms and data loading live in `../connectome/` so validation and export
use the same code. Train configs exclude `holdout_fold` of `validation/splits/train_folds.json`.
