# lob-forecasting-gru

A stateful GRU that forecasts two short-term price-move targets from tick-level limit-order-book data, built for the Wunder Fund Alfa Connectome competition (September to November 2026).

## Key results

The metric is a weighted Pearson correlation between predictions and targets, averaged over the two targets (higher is better). "Validation" is the organisers' labelled validation set on the scored rows; the public leaderboard uses a hidden test set.

| Model | Validation | Public leaderboard |
|---|---:|---:|
| Organisers' GRU baseline | 0.6171 | ≈ 0.5935 |
| My first full-scale GRU (2 layers, 128 units) | 0.6757 | 0.6484 |
| Two seeds of that GRU, averaged | **0.6773** (+9.8%) | 0.6498 |
| Final: trained on train + validation, 6 epochs, two seeds averaged | not measurable (trained on it) | **0.6549** (+10.3%) |

| Inference (one CPU core, Apple M2) | Before | After |
|---|---:|---:|
| Time per row, single model | 32.9 µs | **22.7 µs** (−31%) |
| Time per row, two-model ensemble | 55.9 µs | 42.2 µs (−25%) |
| Server time for the 39.4M test rows, single model | 34.8 min | 24.4 min |

The faster loop gives bit-identical predictions. The hard limit was 60 minutes on one vCPU for the whole test set.

## Figures

![Holdout change per experiment](reports/figures/experiments_holdout.png)

Each row changes one thing against the first full-scale GRU and is scored on a holdout fold of the training data. A second random seed moves the score by about 0.001, so I only treated gains above +0.002 as real.

![Public leaderboard by upload](reports/figures/public_leaderboard.png)

## Approach

**Data.** 10,607 training and 1,873 validation sequences of 20,000 rows each (about 250M rows). Each row has 112 features for two instruments: 11 bid and 11 ask price levels, the matching volumes, recent trades, and 8 extra columns. Rows 0 to 98 of each sequence are warm-up; predictions are needed from row 99 on, one row at a time, with no look-ahead.

**Validation.** I split the training sequences into 5 seeded folds and kept fold 0 as a holdout. Every experiment was compared to a reference run with a paired bootstrap over sequences (2,000 resamples). A second-seed control set the noise level, and the rule was decided before the runs: a change is kept only if it gains at least +0.002 on both the validation set and the holdout.

**Model.** Feature normalisation, a 2-layer GRU with 128 units (about 192k parameters) and a linear head. Normalisation lives inside the network, so the exported ONNX graph is the whole model and the submission code has no feature logic. Training uses windows of 2,000 rows, a cosine learning rate from 1e-3 to 1e-5, and a loss that is the negative weighted Pearson computed the same way as the metric (`training/losses.py`).

**What worked.** Training longer (6 epochs instead of 3), adding the validation sequences to the training data, and averaging two seeds. The two models are merged into one ONNX graph.

**What did not.** An LSTM, a temporal convolutional network, wider or deeper GRUs (hidden 256 scored a little higher but was too slow for the time limit), dropout, larger batches, 12 epochs (overfits), a weighted MSE loss, six families of extra input features, auxiliary prediction heads, and a loss weighted toward the scored rows. The full record is in [`reports/experiment_log.md`](reports/experiment_log.md): 81 dated entries with the numbers, confidence intervals and the verdict for each.

**Inference.** `submission/solution.py` runs the ONNX graph one row at a time and carries the GRU state between rows. Binding preallocated input and output buffers and swapping the state buffers instead of copying them cut the per-row time by 31% with identical outputs (`validation/parity.py` checks this; `validation/bench.py` measures it).

## Repo structure

```
connectome/     shared code: data streaming, input features, models, ONNX export, batched scoring
training/       train.py, losses.py, one YAML per experiment in configs/
validation/     fold split, fast scoring, run comparison with bootstrap CIs, parity and speed checks
submission/     solution.py, the stateful inference loop that was uploaded
scripts/        build a submission ZIP, merge runs into one ensemble graph
cloud/          Kaggle launcher for GPU training (see cloud/KAGGLE.md)
analysis/       exploratory analysis scripts; write-ups in reports/eda.md and reports/eda/
reports/        experiment log, analysis write-ups, README figures and the script that draws them
```

## How to reproduce

The competition data and the organisers' `utils.py` (metric and scorer callback) are not included: they belong to the organisers. Get the starter pack from the competition page, then put `utils.py` in the repo root and `train.parquet`, `valid.parquet` in `datasets/` (or point `CONNECTOME_DATA_DIR` at them). The training data is about 27 GB.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

# pipeline check, about a minute on a laptop
python -m training.train --config training/configs/smoke.yaml

# first full-scale GRU, then the final recipe and its second seed (GPU recommended; 1 to 6 hours each on a Kaggle T4)
python -m training.train --config training/configs/gru_h128.yaml
python -m training.train --config training/configs/gru_h128_plusvalid_ep6.yaml
python -m training.train --config training/configs/gru_h128_plusvalid_ep6_seed43.yaml

# score a run on the validation set (scored rows and all rows)
python -m validation.fast_eval --model training/runs/<run>

# merge two runs, build the ZIP, check it matches the batched model and fits the time limit
python -m scripts.build_ensemble --runs training/runs/<run_a> training/runs/<run_b> --name final
python -m scripts.build_submission --run training/runs/ensemble_final
python -m validation.parity --submission dist/submission_ensemble_final.zip
python -m validation.bench --submission dist/submission_ensemble_final.zip

# redraw the README figures
python reports/make_figures.py
```

`requirements.txt` holds what the submission needs (numpy, onnxruntime, pyarrow); `requirements-dev.txt` adds PyTorch and the training tools. Seeds and the full config are saved in every run folder, and on CPU a resumed run gives the same weights as an uninterrupted one.

## Limitations

- The data is not redistributable, so nothing here runs without the organisers' starter pack. If they stop distributing it, the code can be read but not rerun.
- Public leaderboard scores come from a hidden test set and cannot be recomputed. The baseline's public score (≈ 0.5935) is read from 85 identical leaderboard entries, not published by the organisers.
- Validation scores of trained runs are slightly optimistic, because each run keeps its best checkpoint on that set. The holdout fold is the fairer number, and the figure above uses it.
- The best public scores were around 0.674, so this solution was about 0.02 behind the leaders. The 60-minute single-CPU limit kept the model small; wider networks scored higher but did not fit.
- No trained weights are published: they were fitted on the competition data.

**What I would try next:** a hand-written C step for the GRU (a prototype in `analysis/inference_proto/` ran at 0.58× the time), which would leave room for a wider model or a third seed; and a cheaper version of the order-flow features, which I could not test at full scale because they were too slow.
