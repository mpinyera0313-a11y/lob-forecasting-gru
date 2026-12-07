# Analysis (EDA)

Read-only exploratory analysis of the data. Nothing here is imported by training, validation or the
submission; it only reads the datasets (through `connectome/data.py`) and writes to `reports/eda/`.
`inputs.py` also computes the model's optional input features with `connectome/features.py`, so it judges
exactly what a model with `model.inputs` would see.
The written summary with interpretations is `reports/eda.md`.

Run from the project root:

```bash
python -m analysis.targets     # t0/t1: distribution, tick grid, t0-t1 relation, autocorrelation, train vs valid
python -m analysis.scored      # is_scored: share, runs, position, what distinguishes scored rows (valid only)
python -m analysis.features    # per-feature stats, sentinels/a7, change structure (clustered), i0/i1 lead-lag
python -m analysis.trades      # trade features dp/dv: co-changes, quiet value, bursts, slot structure, signal
python -m analysis.signal      # weighted corr (metric-style) of feature levels / changes with t0, t1
python -m analysis.linear      # ridge on the current row, scored with the official metric
python -m analysis.history     # ridge + causal history columns, group-removal sensitivity (A2)
python -m analysis.inputs      # ridge pre-screen of the model.inputs families, one at a time
python -m analysis.inference_profile build|profile   # where a server row's time goes, leaner loops
python -m analysis.aux_candidates                    # future quantities worth an aux head
python -m analysis.lag_profile                       # does the prediction lag the truth? (gate of the delay test)
```

| Script | Default sample | Time (M2) | Outputs |
|---|---|---:|---|
| `targets.py` | 200 train + 200 valid | ~1 min | `targets.json`, `figures/targets_*.png` |
| `scored.py` | 200 valid (+ all valid for the scored share) | ~1 min | `scored.json`, `figures/scored_*.png` |
| `features.py` | 200 train + 200 valid | ~3 min | `features.json`, `figures/features_*.png` |
| `trades.py` | 200 train + 200 valid (trade, price and target columns only) | ~20 s | `trades.json`, `figures/trades_slot_rank_corr.png` |
| `signal.py` | 200 train + 200 valid | ~1 min | `signal.json`, `figures/signal_*.png` |
| `linear.py` | fit 1000 (folds 2-4), select 200 (fold 1), score all valid + all fold 0 | ~5 min | `linear.json` |
| `history.py` | as `linear.py` | ~4 min | `history.json` |
| `inputs.py` | as `linear.py` (+ checks on 200 fit sequences) | ~25 min | `inputs.json` |
| `inference_profile.py` | 15 valid sequences; `inference_proto/` holds the prototypes, built to `dist/proto_*` | ~3 min | `inference_profile.json`, `inference_profile.md` |
| `aux_candidates.py` | 150 train sequences outside A3's training set and fold 0 | ~1 min | `aux_candidates.json` |
| `lag_profile.py` | 300 valid sequences (seed 0); the A3 aux control, or `--run` | ~2 min | `lag_profile.json`, `figures/lag_profile.png`; write-up `lag_profile.md` |

Common options: `--n-train`, `--n-valid`, `--seed` (default 0), `--quiet`. The same seed and sizes give the
same sequences in every script (`common.sample_indices`).

Rules:
- One sequence (row group) in memory at a time; statistics are per-sequence summaries or streaming
  accumulators (`common.Hist`, `common.WCorr`), so memory stays flat as the sample grows.
- Train samples come from folds 1-4 only. Fold 0 (the holdout) is used only to score `linear.py`, `history.py`
  and `inputs.py`.
- Each JSON starts with a `provenance` block (script, arguments, seed, row groups used, git commit, time).
- The sequence is the unit of evidence: rows within a sequence are strongly autocorrelated, so findings are
  reported as distributions over sequences, with the number of sequences.
