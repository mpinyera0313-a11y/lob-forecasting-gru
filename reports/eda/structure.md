# Structural questions: where the loss is, the metric's pooling, t0/t1

> **Reproduce:** `python -m analysis.structure` (2026-11-02; ≈ 12 min on the M2, < 1.5 GB). Numbers:
> `reports/eda/structure.json` (exact row groups in `provenance`).
>
> **Two held-out views, 300 sequences each (seed 0).** A model is never scored here on sequences it trained on:
> - **valid**: `gru_h128_ep6` (train folds 1–4, 6 epochs, same architecture as the best model) on valid. Masks: all and
>   scored. On this sample its WP is 0.5098 all / 0.6762 scored (full valid: 0.5067 / 0.6770).
> - **fold0**: `gru_h128_plusvalid_ep6` (the best single model) on fold 0 minus its check-ups. Mask: all. WP 0.4506 (all
>   1,822 sequences: 0.4429).
>
> The plan was to run `plusvalid_ep6` on valid. It trained on valid, so its errors there are in-sample; the two views
> above are the honest replacements.
>
> **Bootstraps** are paired and over sequences (2,000 resamples, as in A2 / `validation.compare`). Each causal rescaling
> family has its parameter **chosen on one half of the sequences and tested on the other half**, both ways round, so the
> reported gains carry no selection bias.

## Verdicts

| Question | Verdict | One line |
|---|---|---|
| a) where the error is | **small** | It sits in rows with \|y\| in (1, 2) (65–71% of the loss), 3-tick rows, coarse-tick (0.657) and low-activity sequences; 88% is within sequences. A diagnosis, not a trick |
| b) pooling across sequences | **nothing** | Pooling already helps us (pooled WP 0.51 vs 0.38 per sequence). An oracle per-sequence recalibration would add +0.04–0.06, but every causal rescaling tried loses, and so does every tick-unit rescaling |
| c) meaning of t0/t1 | **nothing** (for Kaggle) | New fact: the targets change **only** on rows where the i0 book prices move. The strict "buy now / sell now" reading fails on 14% of rows and can't be tested against prices. The tick unit is recoverable (93% from the warm-up, 99% after 1,000 rows), but the model doesn't need it |

**No Kaggle run comes out of this.** The quota stays with the all-data models.

## a) Where the error is

With weights w = |y| and y, p clipped to ±2, standardise y and p with the pooled weighted mean and std. Then
1 − r = Σ w (ỹ − p̃)² / (2 Σ w) exactly: the loss (1 − WP) is a sum of per-row contributions that add up over any grouping.
The check (loss − (1 − WP)) is 1e-16. "loss share" is a group's share of 1 − WP; "WP inside" is the group's own WP.

**By |target| (mean of |t0|, |t1|, clipped):**

| \|y\| | valid all: rows / weight / loss share / WP inside | valid scored | fold0 all |
|---|---|---|---|
| (0, 0.5] | 0.60 / 0.29 / **0.15** / 0.53 | 0.56 / 0.24 / 0.17 / 0.56 | 0.57 / 0.25 / 0.13 / 0.49 |
| (0.5, 1] | 0.21 / 0.26 / 0.19 / 0.54 | 0.17 / 0.19 / 0.14 / 0.77 | 0.17 / 0.18 / 0.14 / 0.51 |
| (1, 1.5] | 0.14 / 0.30 / **0.32** / 0.64 | 0.19 / 0.35 / 0.29 / 0.79 | 0.17 / 0.31 / 0.29 / 0.59 |
| (1.5, 2) | 0.05 / 0.15 / **0.33** / 0.44 | 0.09 / 0.22 / **0.40** / 0.63 | 0.10 / 0.24 / **0.43** / 0.43 |
| ≥ 2 (clipped) | 0.002 / 0.006 / 0.01 / 0.63 | 0.003 / 0.009 / 0.004 / 0.95 | 0.003 / 0.009 / 0.01 / 0.59 |

**Other cuts (valid all; fold0 in brackets):**
- **Ticks (max(|t0|, |t1|) / unit):** 3-tick rows carry **38% (46%)** of the loss with 31% (41%) of the weight, WP inside
  0.34 (0.33). 1-tick rows: half the rows, 9% (10%) of the loss.
- **Tick unit:** sequences with unit 0.657 carry **31% (45%)** of the loss, WP inside **0.24 (0.28)** against 0.36–0.56
  (0.38–0.64) for the other units. On the scored mask: 0.38 vs 0.71–0.79. With that unit, 3 ticks = 1.97, just under the clip.
- **Volatility (per-sequence target std, quintiles):** the loss share rises 10% → 28% (10% → 31%), roughly with weight
  (16% → 24%); WP inside is similar or higher for volatile sequences. Volatile sequences are not harder, just heavier.
- **Activity (share of rows where i0 book prices move, observable):** quiet sequences are harder: WP inside 0.35 (Q1)
  → 0.60 (Q5) (fold0 0.35 → 0.59).
- **Book-move rows:** rows where the i0 book prices move are easier (WP inside 0.61 vs 0.49; fold0 0.54 vs 0.44).
- **Within vs between sequences:** of 1 − WP = 0.490 (0.549), **0.433 (0.487) is within sequences** and only 0.057
  (0.062) is the sequence-level part (each sequence's mean standardised error), i.e. 12% (11%).

**Reading.** The loss is where the weight is (large |y|) and where the targets are coarse: unit-0.657 sequences, where a
few ±1–3-tick jumps carry all the weight, and quiet sequences with few book moves. It is mostly a within-sequence
problem, not one of levels across sequences. Nothing here is a trick on its own. The one handle, the tick unit, was
already given to the model as an input (`tick_hint`: no gain), and b) and c) show the model already uses it.

## b) Does the pooling across sequences matter?

| | valid all | valid scored | fold0 all |
|---|---:|---:|---:|
| pooled WP (the metric) | **0.5098** | **0.6762** | **0.4506** |
| mean of per-sequence WPs | 0.3767 | 0.6287 | 0.3570 |
| per-sequence WPs weighted by Σ\|y\| | 0.3798 | 0.5814 | 0.3555 |

**Pooling works for us:** the model gets part of the between-sequence variation right, which per-sequence scoring
would not reward.

**Oracle per-sequence recalibrations** use each sequence's own targets, so they are ceilings, not tricks. Gain in pooled
WP vs the model:

| oracle | valid all | valid scored | fold0 all |
|---|---|---|---|
| affine a_s + b_s p | +0.044 [+0.036, +0.053] | +0.022 [+0.010, +0.035] | +0.059 [+0.049, +0.070] |
| level only p + a_s | +0.028 [+0.021, +0.036] | +0.014 [+0.006, +0.024] | +0.040 [+0.032, +0.049] |
| scale only b_s p | +0.019 [+0.013, +0.027] | +0.001 [−0.006, +0.006] | +0.025 [+0.019, +0.032] |
| × true tick unit^0.5 | −0.024 | −0.042 | −0.017 |
| × true tick unit | −0.066 | −0.112 | −0.044 |

So knowing each sequence's level and scale exactly would be worth +0.04–0.06 (+0.02 on scored rows), mostly the level.
Rescaling by the true tick unit **hurts**: the model's output scale already reflects the unit.

**Causal rescalings** use only rows up to t. Each parameter was chosen on one half of the sequences and tested on the other:

| family (chosen parameter) | valid all, test half A / B | valid scored | fold0 all |
|---|---|---|---|
| p · rms_t(p)^a (±0.25) | −0.0014 [−0.0026, −0.0004] / −0.0007 [−0.0012, −0.0001] | −0.0016 / −0.0009 | −0.0002 [−0.0010, +0.0007] / +0.0002 [−0.0005, +0.0008] |
| p − l · mean_t(p) (l = −0.5 / 0.5) | −0.0098 / −0.0060 | −0.0057 / −0.0093 | −0.0074 / −0.0065 |
| p · activity_t^b (0.25) | −0.0057 / −0.0048 | −0.0069 / −0.0124 | −0.0084 / −0.0086 |
| p · guessed unit^g (from the warm-up's quiet value; 0.5) | −0.0164 / −0.0193 | −0.0289 / −0.0384 | −0.0096 / −0.0146 |
| within each stretch between book moves: mix of p and the stretch's mean | −0.0038 / −0.0048 | −0.0076 / −0.0042 | −0.0085 / −0.0087 |

On the full grid (no split), the best value of any family is +0.0001 (rms^0.25, fold0). Holding the prediction made at
the last book move loses −0.06 to −0.09; the stretch mean loses −0.02 to −0.04.

**Reading.** The ceiling is real, but it is information about each sequence's level that the model does not have yet.
Simple causal statistics (prediction scale, activity, tick-unit guess) don't supply it; the GRU already uses what they
carry. Post-hoc rescaling is **nothing**.

## c) What t0 and t1 are

Ticks: unit = the smallest nonzero |t| of the sequence (as in `analysis.targets`); s = (t0 + t1) / unit,
d = (t0 − t1) / unit. 600 sequences (both views).

**1. The targets change only on rows where the i0 book prices move.** Share of each series' changes that fall on a
book-move row (median over sequences; minimum in brackets): t0 100% (99.8%), t1 100% (99.8%), s 100% (99.8%),
d 100% (99.8%), while 22% of rows (median) are book-move rows. 57% of book moves change a target. So the targets are
constant between i0 book events. The horizon is tied to book events, not to a fixed number of rows. A target that looks
a fixed number of rows ahead would also change on rows where the current book is still.

**2. t0 + t1.** s = −1 on 46% of rows, −2 on 28%, ≤ −3 on 12.5%, 0 on 3.6% and **> 0 on 10.1%** (up to +38).
- The reading "t0 = future mid − current ask, t1 = current bid − future mid" gives s = −current spread, which is ≤ −1
  always; it fits the mode (−1).
- The reading "t0 = future bid − current ask, t1 = current bid − future ask" gives s = −(two spreads), which is ≤ −2.
- Neither allows s ≥ 0, which occurs on 14% of rows. So t0 and t1 are not a clean pair of round-trip trades with the
  same horizon. They may use different horizons, or prices other than the touch.

**3. Against future prices.** Proxy for the price level: each i0 price feature's rank among its distinct values in the
sequence, oriented by its moves and averaged over the 22. Its correlation with d at horizons of 1–1,000 rows or 1–100
book events is **|r| ≤ 0.06** (median per sequence), with no consistent sign. The price features are relative quantities
(eda.md §4: "one quantity seen through 22 lenses"), not a price level. So the buy/sell reading **can't be tested with
the features**: unresolved, not refuted.

**4. How well the models get the two parts.** Median per-sequence correlation of p0 + p1 with s: 0.35 (valid) / 0.32
(fold0); of p0 − p1 with d: 0.36 / 0.31. The "cost" part s is no easier than the "direction" part d.

**5. The tick unit from the features.** The warm-up's quiet dv value gives the unit exactly for 2 of its 3 values (270 of
600 sequences, 100% correct). For quiet value 0.0253 (unit 0.657 or 0.241; 233 vs 97 sequences), the number of
distinct values of price feature 0 separates the two: one threshold, chosen on one half and tested on the other, is
right for 88% after the 99 warm-up rows and 98.5% after 1,000 rows. **Overall: 93% after the warm-up, 99% after 1,000
rows.** So the unit is observable, and almost surely the GRU learns it itself: `tick_hint` added nothing, and
rescaling by the unit hurts (b).

**Reading.** The structural facts are new (useful for the technical report), but none gives a lever. Event-time targets
suggested holding or smoothing predictions between book moves, and that loses (b). The unit is already known
to the model, and the buy/sell reading is untestable with these features.
