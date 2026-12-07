# Does the prediction lag the truth? Gate of the prediction-delay test

> **Reproduce:** `python -m analysis.lag_profile` (2026-11-10; ≈ 2 min on the M2,
> CPU). Second model: `python -m analysis.lag_profile --run training/runs/gru_h128_ep6_20261027_175359 --out lag_profile_ep6`.
> Numbers: `reports/eda/lag_profile.json`, `reports/eda/lag_profile_ep6.json`. Figures: `figures/lag_profile.png`,
> `figures/lag_profile_ep6.png`. Nothing was trained.
>
> **Model:** `gru_small_aux_ctrl_s42_20261104_102712`, the A3-scale control of the aux screen (final weights). As a
> second opinion, the full-scale `gru_h128_ep6`. Both run statefully from row 0, as on the server.
>
> **Sample:** the 300 valid sequences of `analysis.structure` / `analysis.partners` (seed 0); required rows only (rows
> 99–19,999 of every sequence). Neither model trained on valid. Bootstraps: 2,000 resamples of sequences.
>
> **Idea being tested** (Jhin, Kim & Park, KDD'24, arXiv 2407.01622): a forecaster trained on a level loss can learn to
> trail the truth, so its prediction at t looks like the truth some rows earlier. Their cure is a loss on the changes
> (derivatives). Only that loss term is in scope here, not their neural-ODE GRU.

## Verdict: the gate opens, by the rule as written; the evidence for a delay is weak

**Rule (set before running):** stop if the lag-profile peak is at k = 0 for both targets *and* the half-response is ≤ 1 row.
The peak is at **k = −16 (t0) and −24 (t1)**, and the mean half-response is ≈ 5.7 rows. **So Step B and Step C go ahead.**

What the numbers say beyond the rule:
- **No short delay.** Within ±5 rows the profile peaks exactly at k = 0: k = −1 is lower than k = 0 (both targets,
  interval below 0), and so is k = +1. The higher values at k ≤ −8 are a broad shoulder, not a shifted peak.
- **The response to a jump is a step, not a ramp.** On isolated jumps the prediction moves 0.67 (t0) / 0.70 (t1) of
  the jump on the jump row itself and then stays roughly flat. On all jumps, the half-response equals that of the truth
  itself (5.8 / 5.7 rows vs 5.7).
- **The same GRU trained at full scale shows the same shoulder** (`gru_h128_ep6`: all of folds 1–4 for 6 epochs, not
  1,000 sequences for 3; peak k = −24, +0.015 / +0.018 over k = 0). If the shoulder were a training failure, more data
  and training would shrink it. They don't.

**Interpretation (not proven):** the targets look forward (they change on i0 book moves, and t0/t1 behave like
"gain from trading now"). By row t, part of y(t − 16) has already happened and is visible in the inputs, so even a
predictor with no delay can correlate more with past targets than with the current one. On that reading, the change
loss has little to fix. The A3-scale screen (Step C) is cheap and is the real judge.

## (a) Lag profile: weighted Pearson of pred(t) with y(t + k)

Pooled over sequences like the metric (clip ±2, weights |y(t + k)|), on pairs where rows t and t + k are both
required. k < 0: the prediction matches the truth of |k| rows earlier.

| Model | Target | Peak k | WP at peak | WP at k = 0 | Peak − 0 [95% CI] | k = −1 minus k = 0 [95% CI] | k = +1 minus k = 0 |
|---|---|---:|---:|---:|---:|---:|---:|
| A3 control | t0 | **−16** | 0.4796 | 0.4667 | +0.0130 [+0.0084, +0.0179] | [−0.0082, −0.0056] | −0.0154 |
| A3 control | t1 | **−24** | 0.4882 | 0.4696 | +0.0187 [+0.0151, +0.0226] | [−0.0069, −0.0048] | −0.0138 |
| `gru_h128_ep6` | t0 | −24 | 0.5261 | 0.5116 | +0.0145 [+0.0099, +0.0194] | [−0.0097, −0.0069] | −0.0177 |
| `gru_h128_ep6` | t1 | −24 | 0.5261 | 0.5081 | +0.0180 [+0.0143, +0.0217] | [−0.0088, −0.0064] | −0.0169 |

Peak in the bootstrap (A3 control): t0 at −16 in 84% of resamples, at −24 in 16%; t1 at −24 in 99%.

Shape (A3 control, t0; t1 alike): 0.474 at k = −28, 0.480 at −16, 0.473 at −8, **0.460 at −4**, 0.467 at 0, 0.418 at +4,
0.374 at +12, 0.320 at +28. The truth's own profile, y(t) with y(t + k), is symmetric: 1 at 0, ≈ 0.92 at ±16,
≈ 0.89 at ±24. The prediction's profile is lopsided. It falls fast for future rows and stays flat for past rows.

## (b) Jump response

Jumps: rows t where a target changes by ≥ 1 tick (the sequence's smallest nonzero |target|), with row t − 1 required
and 50 rows after t inside the sequence. M = pred(t + 49) − pred(t − 1). Half-response = first j ≥ 0 with
(pred(t + j) − pred(t − 1)) · sign(M) ≥ |M| / 2. **Reference:** the same statistic with the truth in place of the
prediction. It is not 0, because targets change on 8–10% of rows (up to ≈ 24% in fine-tick sequences) and jump again within
50 rows. **Isolated** jumps
(≈ 3% of them) have no other change of that target in the next 49 rows, so their reference is exactly 0.

| Model | Target | Jumps | Half-response, mean [95% CI] | median | share j = 0 | Reference mean (share 0) | Pred's 50-row move has the jump's sign |
|---|---|---:|---:|---:|---:|---:|---:|
| A3 control | t0 | 622,119 | 5.83 [5.40, 6.28] | 0 | 50% | 5.70 (71%) | 68% |
| A3 control | t1 | 605,084 | 5.68 [5.22, 6.16] | 1 | 50% | 5.70 (72%) | 68% |
| `gru_h128_ep6` | t0 | 622,119 | 5.59 [5.20, 5.99] | 0 | 54% | 5.70 | 70% |
| `gru_h128_ep6` | t1 | 605,084 | 5.63 [5.23, 6.05] | 0 | 55% | 5.70 | 71% |
| A3 control, isolated | t0 | 19,754 | 7.46 [7.16, 7.79] | 1 | 46% | 0 | 76% |
| A3 control, isolated | t1 | 19,983 | 7.42 [7.12, 7.73] | 1 | 45% | 0 | 75% |

**Mean step response on isolated jumps,** (pred(t + j) − pred(t − 1)) / jump, A3 control:

| j | −10 | −5 | −1 | **0** | 1 | 3 | 10 | 20 | 49 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t0 | 0.45 | 0.32 | 0 | **0.67** | 0.68 | 0.62 | 0.67 | 0.69 | 0.72 |
| t1 | 0.45 | 0.32 | 0 | **0.70** | 0.68 | 0.63 | 0.65 | 0.67 | 0.70 |
| t0, `gru_h128_ep6` | 0.66 | 0.44 | 0 | **0.98** | 0.94 | 0.97 | 0.97 | 0.97 | 1.00 |

- **Observation.** The prediction takes most of its move on the jump row. It does not ramp up over the next rows.
  Before the jump it moves against the jump's direction: 10 rows earlier it sat 0.45 (A3) / 0.66 (ep6) of a jump
  higher, for an up-jump.
- **Observation.** The isolated-jump mean of 7.4 rows comes from half the cases, where the prediction keeps drifting
  after the jump. Its median is 1, and the average curve is flat after row 0.
- **Interpretation.** A delayed forecaster would show a ramp after j = 0 and a half-response well above the truth's
  own. Neither model shows either. The pre-jump drift against the jump's direction fits targets that look ahead, which
  jump back when the present catches up with them.
