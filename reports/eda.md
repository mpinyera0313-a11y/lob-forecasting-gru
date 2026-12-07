# Exploratory data analysis

> **Sample.** 200 train sequences (folds 1–4 only; the holdout fold 0 is never used descriptively) and
> 200 valid sequences, seed 0, drawn by `analysis.common.sample_indices` (identical in every script).
> Exceptions are stated where they occur: the scored share uses **all 1,873** valid sequences, and the
> ridge model is fit on 1,000 train sequences (folds 2–4) and scored on **all** valid and **all** of fold 0.
> **Reproduce:** `python -m analysis.<targets|scored|features|trades|signal|linear>` (2026-09-30, on top of commit
> `d9b907e`; the exact row groups, arguments and commit are in each JSON's `provenance`). About 7 minutes in
> total on the M2, peak memory ≤ 1.0 GB. Numbers: `reports/eda/*.json`. Figures: `reports/eda/figures/`.
>
> **n** below always counts **sequences**, not rows. Rows within a sequence are strongly autocorrelated, so
> row counts overstate the evidence. Each section separates what was measured (**Observations**) from what we
> think it means (**Interpretation**) and what to do about it (**Implications**).

## Key findings

1. **The targets are discrete.** In every sampled sequence (400/400), t0 and t1 are integer multiples of a
   per-sequence unit (one "tick"). Only four units occur: 0.657, 0.469, 0.241 and 0.125. 22% of rows are exactly 0
   and therefore carry no weight in the metric. The target changes on only 8–10% of rows.
2. **t0 and t1 are strongly anti-correlated but not redundant.** The median per-sequence correlation is −0.85 (train) and
   −0.83 (valid). t0 and t1 are never both positive, and t0 + t1 is almost always −1 or −2 ticks. About 30% of t1's
   variance is not explained by t0.
3. **The targets are persistent over hundreds of rows.** Autocorrelation is 0.46 (train) and 0.39 (valid) at lag 100, and falls
   below 0.05 after about 370–460 rows.
4. **Valid is not more volatile than train; it is more active.** Per-sequence target std is *lower* in
   valid (ratio 0.89, CI 0.84–0.97). But valid targets change more often, valid features change more often
   (+18% for i0), and valid has twice the share of fine-tick sequences.
5. **The scored share is 9.5%, not 0.7%.** Across all 1,873 valid sequences, the median is 7.8%, the range is 0.5–60%, and the share doesn't depend on
   position. Scored rows come in bursts of short runs. No simple observable rule reproduces them (every AUC ≤ 0.59).
6. **Scored rows are easier because of which rows are picked, not which sequences.** The ridge scores 0.42 on
   all rows, 0.45–0.46 on placebo masks with the same per-sequence counts, and 0.59 on the real mask.
7. **The signal is in feature levels, mostly i0 prices and volumes.** Row-to-row changes carry almost
   nothing (|corr| ≤ 0.04).
8. **A linear model on the current row gets about 95% of the baseline GRU:** valid scored 0.588 vs 0.617,
   valid all 0.425 vs 0.440. The GRU gains little from its memory.
9. **The features are a per-feature quantile-to-normal transform.** Every value lies within ±5.1993 = Φ⁻¹(1e−7). a5,
   a6 and a7 have 13–44% of their rows at the lower bound. The 22 i0 price features move as **one** block with
   exactly ±1 correlated changes.

---

## 1. Targets

Figures: [distribution](eda/figures/targets_distribution.png), [t0 vs t1](eda/figures/targets_t0_t1.png),
[autocorrelation](eda/figures/targets_autocorrelation.png), [std by sequence](eda/figures/targets_std_by_sequence.png).
Data: `eda/targets.json`.

### Observations (n = 200 train + 200 valid)

**Distribution and tick grid**

| | train t0 | train t1 | valid t0 | valid t1 |
|---|---:|---:|---:|---:|
| mean | −0.28 | −0.26 | −0.22 | −0.22 |
| std (pooled) | 1.01 | 0.99 | 0.91 | 0.88 |
| share exactly 0 | 22.2% | 22.2% | 21.4% | 20.8% |
| share < 0 / > 0 | 58% / 19% | 58% / 20% | 59% / 20% | 59% / 20% |
| share clipped (\|t\| > 2) | 3.1% | 3.0% | 2.7% | 2.6% |
| rows where the target changes | 7.6% | 7.7% | 10.1% | 9.8% |
| excess kurtosis | 9.4 | 5.7 | 9.3 | 7.4 |

- **Every** sampled sequence (400/400) is on a grid: all target values are integer multiples of the smallest
  nonzero |t| in that sequence, to within 1e−3.
- Only four grid units occur:

  | unit | train | valid |
  |---|---:|---:|
  | 0.6569 | 44% | 34% |
  | 0.4685 | 32% | 26% |
  | 0.2413 | 14% | 20% |
  | 0.1254 | 10% | 21% |

- Because |t| < 0.1 means exactly 0, the shares below 0.01, 0.05 and 0.1 are identical. There is no "near zero";
  there is only zero or at least one tick.
- **Metric weight concentration:** the 10% of rows with the largest |t| carry 28% (train) and 30% (valid) of the total
  metric weight Σ|clip(t)|. The top 25% carry 57–59%. The weight is spread out, not dominated by a few extreme rows.

**t0 vs t1**
- Per-sequence corr(t0, t1): median −0.85 (train) / −0.83 (valid). The range is −0.97 to −0.32 (train) and −0.95 to −0.22 (valid).
  - Share of sequences below −0.65: 86% (train), 74% (valid).
  - Share below −0.9: 17% (train), 12% (valid).
- Regression t1 ≈ b·t0 per sequence: median slope −0.81 / −0.80. The residual holds a median 27% (train) /
  32% (valid) of t1's variance, and that residual is itself persistent (autocorrelation 0.34 / 0.30 at lag 100).
- corr(t0 at t, t1 at t+k) peaks at **k = 0** and is symmetric in k. For example, it is −0.36 at both k = ±100 in train.
- **t0 and t1 are never both positive:** the top-right quadrant of the joint plot is empty. In units of the grid, t0 + t1 is
  most often −1 (the modal value in 134/200 train and 122/200 valid sequences) or −2 (55 / 48 sequences). A median
  86% of rows per sequence have t0 + t1 ∈ {−1, −2} ticks.

**Autocorrelation** (within each sequence, median over sequences)

| lag | 1 | 5 | 10 | 20 | 50 | 100 | 200 | 500 | 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train t0 | 0.98 | 0.93 | 0.89 | 0.82 | 0.66 | 0.46 | 0.26 | 0.04 | 0.00 |
| valid t0 | 0.97 | 0.90 | 0.86 | 0.78 | 0.59 | 0.39 | 0.19 | 0.03 | 0.00 |

- t1 is almost identical to t0 (for example 0.46 / 0.37 at lag 100).
- The median autocorrelation first falls below 0.5 at lag 91 (train) / 67 (valid). It falls below 0.05 at 459 / 373.
- Neither simple shape fits across lags:
  - A fixed-horizon sum of independent returns would give a constant "implied H". The measured implied H grows from 44 to 520.
  - Exponential smoothing would give a constant τ. The measured τ grows from 44 to 160.

**Spread across sequences**
- Per-sequence std of t0: median 0.92 (train) / 0.82 (valid). The 5–95% range is 0.54–1.41 / 0.51–1.34. The ratio of the
  largest to the median is 2.8 / 2.0.
- The 10% most volatile sequences carry 13% (train) / 11% (valid) of the pooled metric weight.
- Per-sequence mean t0: median −0.31 (train) / −0.22 (valid). The 5–95% range is about −0.6 to +0.15.

### Interpretation
- **The targets look like price differences measured in ticks.** The grid unit is fixed within a sequence, and it takes one of
  four values, which fits a few tick-size or price-level regimes. That the unit differs between sequences suggests the targets are scaled
  by a global constant rather than per sequence.
- **Reading t0 and t1 as the two sides of a trade fits the data well.** Take t0 as the gain from buying now
  and selling later (future bid − current ask), and t1 as the gain from selling now and buying back later
  (current bid − future ask). Then:
  - t0 + t1 = −(current spread + future spread), which is −1 or −2 ticks when spreads are one tick wide.
  - Both can't be positive at once.
  - Both are negative on average (the spread is a cost).
  - Both share the same horizon, so the cross-correlation peaks at lag 0.

  This is a hypothesis, not something the organisers have confirmed.
- On that reading, t1 ≈ −t0 − (spread terms). The ~30% of t1 not explained by t0 would be mostly
  spread dynamics, which are real information and not noise.
- **Why lag-1 autocorrelation is so high:** the target is piecewise constant and changes on under 10% of rows. The
  decay over 100–500 rows says the horizon is on the order of a few hundred rows, but it isn't one fixed number. It could be a
  fixed horizon in *time* with a variable number of rows per unit of time, or a mix of horizons.

### Implications for modelling
- **Loss.** 22% of rows have zero metric weight, and 3% are clipped. Training with |y| weights, as `wpearson` and `wmse`
  already do, matches the metric. Clip targets to ±2 in the loss too. The targets are only a few integer values, so an
  ordinal or classification head over ticks is worth trying.
- **Outputs.** Keep two outputs on a shared trunk. One idea to test: predict the "direction" (t0 − t1)/2
  and the "cost" (t0 + t1)/2, then recombine them.
- **Memory.** Relevant context spans at least a few hundred rows. Training windows of 2,000 rows cover that.
  The 99-row burn-in is shorter than the target's time scale, so for longer contexts, check that state carried
  over 99 rows is enough.
- **Pooling.** Per-sequence target means differ (−0.6 to +0.15), and the metric pools sequences. A model that
  gets each sequence's *level* right gains correlation, which is one more reason to use memory.

---

## 2. Train vs valid

Figures: [target std ECDF](eda/figures/targets_std_by_sequence.png), [features](eda/figures/features_train_vs_valid.png).
Data: `train_vs_valid` in `eda/targets.json` and `eda/features.json`.

### Observations (n = 200 train + 200 valid)
- **Target std:** the median per-sequence std, valid/train, is **0.89** for t0 (95% bootstrap CI 0.84–0.97) and 0.89 for t1
  (0.86–0.93). Valid is *less* volatile at the 25th, 50th, 75th and 90th percentiles.
- **Activity:** in valid,
  - targets change on 10.1% of rows vs 7.6% in train
  - autocorrelation decays faster (0.39 vs 0.46 at lag 100)
  - the i0 feature change share per sequence is 18% higher (ratio 1.18, CI 1.12–1.25)
  - i0 prices change on 28% of rows vs 21%, and i1 prices on 12% vs 10%
- **Tick mix:** fine-tick sequences (unit 0.125) are 21% of valid vs 10% of train, and unit 0.241 is 20% vs 14%.
- **Feature distributions:**
  - The largest level shifts are in the i1 volume features: standardised mean difference up to 0.79 between-sequence SDs (i1_v18,
    i1_v13), and per-sequence std up to 2× larger in valid.
  - i0 price levels shift by 0.4–0.5 SD (i0_p3, i0_p0, i0_p12, i0_p20).
  - Most other blocks shift by under 0.3 SD.
- **Signal strength:** single-feature correlations with the targets are about 1.6× stronger in valid than in train.
  The best |corr| for t0 is 0.30 vs 0.19. The ranking of the 448 candidates is similar (Spearman 0.81 for t0, 0.86 for t1).
- **Ridge:** the same model scores 0.425 on valid (all rows) but 0.341 on the train holdout fold (all rows).

### Interpretation
- The early single-sequence observation (valid std ≈ 1, train ≈ 0.6) was an unlucky pair. **Valid is not more
  volatile; it is busier:** more updates, more target changes, more fine-tick sequences.
- **Valid is also easier to predict from the current row than train.** This is probably a different market period or
  regime. The test set could resemble either.

### Implications for modelling
- **Compare like with like.** Holdout-fold scores run about 0.08 below valid-all scores for the same model, so
  never compare a holdout number with a valid number.
- Features that depend on activity rates or i1 volume levels are the most exposed to shift between periods.
  Normalising per sequence, or using running statistics, may make the model more robust.
- Good but different results on valid and on the holdout are a useful check that a model isn't tuned to one period.

---

## 3. Scored rows (`is_scored`, valid only)

Figures: [share, runs, position](eda/figures/scored_share_runs_position.png),
[what is selected](eda/figures/scored_what_is_selected.png). Data: `eda/scored.json`; placebo test in
`eda/linear.json` (`mask_diagnostic_weighted_model_valid`).

### Observations
- **Share of required rows scored** (all 1,873 valid sequences, from `valid_mask.parquet`):
  - mean **9.5%**, median 7.8%, IQR 4.6–12.3%, 5–95% range 1.7–23%, min 0.5%, max 60%
  - every sequence has some scored rows, and none are in the warm-up
- **Runs and gaps** (n = 200):
  - 457 runs per sequence on average, with a mean run length of 3.8 rows
  - 44% of runs are a single row, and 0.3% are 50 rows or longer
  - even so, 42% of scored rows sit in runs of 10 or more
  - gaps between runs: median 6 rows, 95th percentile 174
  - right after a run starts, the chance the next row is scored is 56%, vs 9% on average: scored rows come in **bursts of short runs**
- **Position:** the scored rate is flat between 7.6% and 9.7% across all 500-row bins of the sequence. The AUC of `step` is 0.51.
- **Size of the target:** the scored rate rises with |target|, from 7.1% of rows at 1 tick to 14.5% (t0) / 15.2% (t1) at 6+
  ticks. Scored rows hold 10.1% of the metric weight while being 8.7% of rows, 1.16× their share.
- **What distinguishes scored rows** (within-sequence AUC, median over 200 sequences; 0.5 means no separation):

  | candidate | AUC |
  |---|---:|
  | i1 trade activity, past 100 rows | 0.59 |
  | max(\|t0\|, \|t1\|) in ticks (not observable) | 0.56 |
  | \|t0\| in ticks (not observable) | 0.55 |
  | number of features changing now | 0.55 |
  | i0 book activity, past 100 rows | 0.42 |
  | i0 price movement, past 100 rows | 0.40 |

  Scored rows sit in *calmer* i0 periods over the past 100 rows, but at a local burst: just after run starts, i0 price
  moves and trades are 40–45% more frequent than 100 rows earlier (price moves 26% → 38% of rows, trades 35% → 50%).
- **Rules:** we flagged each sequence's top-share rows by one candidate and compared them with `is_scored`. The F1 score was
  **≤ 0.18** for every candidate, including the ones that use the target.
- **Placebo test** (weighted ridge, all 1,873 valid sequences). Each placebo keeps every sequence's number of scored rows:

  | mask | WP |
  |---|---:|
  | all required rows | 0.425 |
  | shifted (scored pattern moved by half a sequence) | 0.460 |
  | random (same count per sequence) | 0.453 |
  | **real scored rows** | **0.588** |

### Interpretation
- The early estimate of 0.7% came from a single unusual sequence. The real share is about 9.5% and varies 100-fold across sequences.
- **The selection is not by position, and no simple observable or target-based rule describes it.** It is
  moderately linked to large |target|, i1 activity and local bursts of i0 activity.
- About 20% of the scored-vs-all gap (0.425 → 0.46) comes from *which sequences* get weight, since sequences with
  more scored rows count more. About 80% (0.46 → 0.59) comes from *which rows* are picked inside each sequence:
  the selected rows are more predictable than random rows. The mechanism is unknown. It could involve information we
  don't have, for example future events or a reference model's confidence.

### Implications for modelling
- We can't imitate the hidden test mask from observables, so **optimise for all required rows** and use the
  valid-scored number as a secondary check. Expect scored scores to be about 0.15 above all-row scores.
- Some sequences have up to 60% of rows scored, so the pooled scored metric is dominated by a subset of
  sequences. Across 1,873 sequences that averages out on valid, but it makes the public leaderboard noisier.
- This supports choosing checkpoints on valid-all or the holdout, not on valid-scored alone.
  (Done: since 2026-10-01 checkpoints are selected on valid-all.)

---

## 4. Features

Figures: [per-feature properties](eda/figures/features_per_feature.png),
[change structure](eda/figures/features_change_structure.png), [a7 values](eda/figures/features_a7_values.png),
[i0/i1 lead-lag](eda/figures/features_leadlag_i0_i1.png). Data: `eda/features.json`.

### Observations (n = 200 train + 200 valid; structure uses all 400)

**Scale and sentinels**
- All values lie in [−5.1993, +5.1993]. The pooled |max| is exactly 5.19934 = Φ⁻¹(1 − 1e−7).
- Values at the lower bound −5.1993:

  | feature | train | valid |
  |---|---:|---:|
  | a7 | 36% | 44% |
  | a5 | 13% | 11% |
  | a6 | 13% | 17% |
  | a0–a4, and every book/trade feature | <0.01% | <0.01% |

  No feature has more than 0.01% of rows at the upper bound.
- **a7:**
  - distinct values per sequence: median 33 (train) / 28 (valid), 5–95% range 17–52 / 15–44
  - 191 distinct values pooled over train
  - 13 values occur in more than half of all sequences
  - −5.1993 occurs in every sequence
  - the other common values are shared across sequences (e.g. ±0.33533, 0.40311, −0.15251)

**Change frequency and discreteness** (share of rows where the value changes)

| block | train | valid | distinct values per sequence (median) | share of rows at the modal value |
|---|---:|---:|---:|---:|
| i0 price (22) | 21% | 28% | ~18 | 70% |
| i0 volume (22) | 67% | 72% | ~11,000 | ~1% |
| i0 trade price / volume (4+4) | 33% / 18% | 37% / 15% | 130 / 560 | 62% / 89% |
| i1 price (22) | 10% | 12% | ~32 | 68% |
| i1 volume (22) | 38% | 48% | – | ~2% |
| a0–a4 | ~100% | ~100% | 7,400–20,000 | <2% |

Within each block, **every feature changes on exactly the same rows**. For example, all 22 i0 price features have the same
change share.

**Structure of changes** (correlation of the sign of row-to-row changes, median over 400 sequences, clustered)
- **i0 prices:** all 22 features plus i0_dp1 and i0_dp2 form one cluster. Pairs are correlated at exactly +1 or −1
  (e.g. p3/p7 +1, p16/p21 −1). Mean off-diagonal correlation is 0.03, but mean |correlation| is 0.51 for changes and
  **0.71 for levels**.
- **i1 prices:** two clusters of 11 features each. They don't split along the documented index halves (0–10 / 11–21):
  {p0, p3, p4, p7, p8, p13, p16, p18–21} and the rest.
- **Volumes:** these do split along the documented halves. For i0 there is one cluster for v11–v21 and one for
  v0–v10 except v3/v4. For i1 the halves are v0–v10 and v11–v21.
- **Other clusters:** each instrument's trade price and trade volume features cluster together, and a0–a4 cluster with a7.
- **Bid vs ask:** the mean sign-change correlation between bid-index (0–10) and ask-index (11–21) price features is 0.02 for i0 and
  0.01 for i1. Within bid indices it is 0.10 and 0.07.

**Lead-lag between i0 and i1** (sign of changes, all 52×52 pairs, median over 400 sequences)
- The largest |corr| at any lag is 0.12, at lag 0. It is 0.10 at lag −1 and 0.09 at lag +1. It is below 0.01 at |lag| ≥ 3 and below 0.005 at
  |lag| ≥ 10.
- The strongest pairs are the trade features (i0_dv3 with i1_dv3 / i1_dp3). Counterpart pairs have median correlation below 0.01 at every lag.

### Interpretation
- **Each feature was mapped to a standard normal with its own quantile transform**, apparently with sklearn's
  `QuantileTransformer`, whose clip bounds are exactly ±5.1993. So −5.1993 is not a hand-made sentinel. It is where the
  transform puts every value at or below the lowest training quantile, most likely a common raw value such as 0 or
  "no event". a5, a6 and a7 have large masses there.
- Cross-feature comparisons of *levels* ("bid below ask") are meaningless after per-feature transforms, which
  explains the early observation. The monotone transforms preserve the sign of changes, so the ±1 structure is real.
- **The i0 prices behave like one quantity seen through 22 lenses.** They all change together, and each moves up or
  down with it. That fits prices expressed relative to a common reference, such as distance of each level from the
  mid, in ticks. For i0 the two sides aren't separable by index; for i1 they separate into two groups of 11, but the
  groups don't follow the documented index order.
- Price features take few distinct values (about 18 per sequence), so they are close to categorical in ticks.
- **i0 and i1 move at the same time at row resolution.** Neither leads the other enough to exploit.

### Implications for modelling
- **Normalisation:** the features are already about N(0, 1) and bounded, so the fitted mean/std changes little.
  Adding **"at lower bound" indicators** for a5, a6 and a7 would let the model treat that mass as a separate state
  instead of an extreme value.
- **Redundancy:** the 22 i0 price features carry very few degrees of freedom, so a small learned projection
  loses little. Don't rely on the documented bid/ask index order for prices.
- **i1:** don't spend capacity on lagged i1 → i0 effects beyond one or two rows.
- Features that count **how often things change** (activity) differ between train and valid (section 2), so handle
  them with care.

### Trade features (dp0–dp3, dv0–dv3)

Figure: [slot rank correlations](eda/figures/trades_slot_rank_corr.png). Data: `eda/trades.json`
(`python -m analysis.trades`, about 20 s). The script reads only the trade, book-price and target columns.

"Quiet" means all 4 dv columns sit at their modal value in that sequence; "active" means not quiet; a "burst" is a
run of active rows. Each column has its own quantile transform, so a raw value copied from one slot to another would
not be an equal transformed value. That is why the slot tests below use rank (Spearman) correlation, not equality.

#### Observations (n = 200 train + 200 valid; median [5–95%] across sequences; train and valid agree unless stated)

| | i0 | i1 |
|---|---:|---:|
| dv changes where all 4 dv change | 100% [100, 100] | 100% [100, 100] |
| dp changes where all 4 dp change | 100% [100, 100] | 100% [100, 100] |
| rows where dv changes (train) | 14% [3, 43] | 23% [2, 57] |
| rows where dp changes (train / valid) | 29% / 38% | 23% / 25% |
| rows quiet (train) | 89% [66, 97] | 80% [44, 98] |
| rows where the 4 dv disagree on quiet | 0% [0, 0] | 0% [0, 0] |
| dp changes with a dv **or** book-price change | 100% [99.98, 100] | 99.96% [99.8, 100] |
| … of which book-price change only, no dv change (train / valid) | 43% / 57% | 10% / 15% |
| dv changes that come with a dp change | 94% | 88% |
| burst length: mean (train) | 3.0 [2.4, 4.4] | 4.6 [2.6, 10.1] |
| share of bursts that are 1 row long | 0% [0, 0.08] | 0% [0, 0.09] |
| active dv values below / exactly at the quiet value | 53% / 0% | 55% / 0% |

- **Quiet values:**
  - Only three values occur: 0.0253 (222 of 400 sequences), 0.0380 (116) and 0.0760 (62), plus one i1 outlier.
  - In **399/400 sequences, i0 and i1 have the same quiet value**.
  - Against the target tick unit (open question 2):

    | quiet value | tick unit |
    |---|---|
    | 0.0380 | always 0.4685 (116/116) |
    | 0.0760 | always 0.1254 (62/62) |
    | 0.0253 | 0.6569 (155) or 0.2413 (67) |

    Knowing the quiet value gives the right unit for 83% of sequences, vs 39% for always guessing the most common unit.
- **Slots:**
  - On active rows, the 8 columns are only partly rank-correlated: |ρ| from about 0 to 0.74, with 12 of 28 pairs negative.
  - The pattern is almost identical for i0 and i1. For example dp3↔dv3 is 0.66 / 0.56, dp2↔dv1 0.73 / 0.72, dp0↔dp2 −0.73 / −0.74.
  - The "last 4 trades" test compares slot j+1 at t with slot j at t−1 on consecutive active rows. It gives ρ ≈ 0.04
    (i0) / 0.07 (i1); a shift register would give about 1. The same slot one row later gives ρ ≈ −0.30 (i0) / −0.19 (i1).
- **Signal** (|y|-weighted, same helper as §5):

  | candidate | train, t0 | valid, t0 | valid scored, t0 | valid, t1 |
  |---|---:|---:|---:|---:|
  | i0 traded this row | 0.04 | 0.07 | 0.03 | 0.04 |
  | i0 trade rate, past 100 rows | 0.10 | 0.16 | 0.08 | 0.09 |
  | i0 trade rate, past 1,000 rows | 0.10 | 0.19 | 0.12 | 0.10 |
  | i1 trade rate, past 1,000 rows | 0.10 | 0.09 | 0.14 | 0.10 |

  All correlations are positive. But in each sequence's own correlation, the sign agrees with the pooled sign in only
  **46–62%** of sequences.

**Early observations, checked:**

| Early observation | Verdict |
|---|---|
| 4 dv change together | Confirmed, 100% |
| 66–98% quiet | Confirmed for i0 (66–97%); lower and wider for i1 (44–98%) |
| quiet value differs between sequences | Confirmed: three values, shared by i0 and i1 |
| bursts ≥ 2 rows, mean ~2.5 | Confirmed; means are 2.7–3.0 (i0) and 4.1–4.6 (i1) |
| dp changes together | Confirmed |
| dp changes more often than dv | True for i0 (about 2–3×); about equal for i1 |
| every dp change comes with a dv or price change | Confirmed; ≤ 0.2% exceptions for i1 |
| not the last 4 trades | Confirmed |
| not 4 time windows | Confirmed: the 4 dv columns never disagree on quiet |
| partial rank correlations, some negative | Confirmed |

#### Interpretation
- **The 4 slots are 4 summaries of the same trading activity.** The evidence:
  - they switch on and off together
  - the slot-to-slot lag test rules out a shift register
  - common quiet rows rule out nested time windows
  - i0 and i1 share one construction
- **dv looks like a *signed* flow, not an unsigned volume.** Active values fall on both sides of "quiet" (53–56%
  below, none on it), so quiet is the middle of the range, not its minimum. This fits net buy-minus-sell volume, with
  quiet meaning no trade.
- **"Trades since the previous row" doesn't quite fit.** It would produce many 1-row bursts, and there are none. A trade seems to
  stay visible for at least 2 rows. Possible reasons: each trade is reported on two consecutive rows, or dv covers a
  2-row window.
- **dp is priced relative to the current book.** It only moves on a trade or a book-price move. For i0, about half
  of dp moves are book-price moves with no new trade.
- **The quiet value is a sequence-level regime label shared by both instruments.** It partly reveals the tick unit.
  A likely reason: the quantile transforms were fitted per regime, not globally, so "no trade" maps to a different
  value in each regime.
- **The trade-rate correlations come from differences between sequences, not from within them.** Busier sequences have
  higher (less negative) targets on average, but inside a sequence the relation has no consistent sign.

#### Implications for modelling
- **"Quiet" flag:** per instrument, add a "quiet" flag, and code dv as signed around the sequence's quiet value.
  The quiet value itself (three possible values) can serve as a regime/tick-unit input from the first row.
- **Redundancy:** the 4 dv columns share their on/off timing, so they need only one activity flag. The slots are still
  different summaries, so keep all 8 values.
- **Long-window trade rates** help the pooled metric through the sequence *level*, the same mechanism as in §1. They
  belong with the other sequence-level context a stateful model can learn. They carry little row-to-row timing
  information.

---

## 5. Where the signal is

Figures: [heatmap](eda/figures/signal_heatmap.png), [top candidates](eda/figures/signal_top_candidates.png).
Data: `eda/signal.json`, `eda/linear.json`.

### Observations
**Single-feature weighted correlation** (n = 200 train + 200 valid). The weights are |clip(t)| and the target is clipped to ±2, as in the
metric; the features are not clipped. The helper agrees with `utils.weighted_pearson` to 2e−16.

| max \|corr\| | level | Δ1 | Δ10 | Δ100 |
|---|---:|---:|---:|---:|
| t0, train all | 0.19 | 0.02 | 0.05 | 0.08 |
| t0, valid all | 0.30 | 0.04 | 0.08 | 0.13 |
| t0, valid scored | 0.41 | 0.04 | 0.14 | 0.25 |
| t1, train all | 0.16 | 0.03 | 0.06 | 0.10 |
| t1, valid all | 0.24 | 0.04 | 0.08 | 0.14 |

- **Best single candidates:**
  - t0: i0_p3 level (0.19 train / 0.31 valid / 0.41 scored), i0_v4, i0_p8, i0_p0, i0_dp0
  - t1: i0_p20, i0_v0, i0_p16, i0_p14, i0_p21
- **By block** (max |corr| on train): i0 price 0.19, i0 volume 0.15, i0 trade price 0.11, i1 price 0.10, extras 0.08.
- **Sign stability:** the top features have the same sign as the pooled correlation in 70–80% of sequences.
- **Sign relationship between targets:** across candidates, correlations with t0 and with t1 have the same sign on all rows (+0.41 / +0.39), but *opposite* sign on
  scored rows (−0.53).

**Ridge on the current row** (fit on 1,000 train sequences from folds 2–4; λ chosen on 200 fold-1 sequences; scored with the
official `GlobalAccumulator` on all 1,873 valid sequences and all 2,122 fold-0 sequences)

| model | valid scored | valid all | train holdout (fold 0, all) |
|---|---:|---:|---:|
| ridge, unweighted, λ = 1e−4 | 0.5878 (t0 0.584, t1 0.591) | 0.4030 | 0.3218 |
| **ridge, \|y\|-weighted, λ = 1e−4** | **0.5885** (t0 0.583, t1 0.595) | **0.4249** | **0.3406** |
| baseline GRU (organisers) | 0.6171 | 0.4402 | n/a |

- λ barely matters below 0.01. On fold 1, WP is 0.3328 at λ = 1e−4 and 0.3320 at λ = 1e−2. With about 20M rows, the fit is effectively unregularised.
- Weighting by |y| adds 0.02 on all rows and on the holdout, and nothing on scored rows.
- The largest standardised coefficients are on i0_p3 (+0.50) and i0_p0 (−0.29) for t0, and on i1_p3, i0_p0, i1_p0 and i0_p3 for t1.

### Interpretation
- **Almost all the easily available signal is in the current levels of the i0 book.** Short-term changes add
  little on their own.
- **A memory-less linear model gets 95% of the baseline GRU's score.** The baseline GRU seems to use history only a little.
  The target is persistent over hundreds of rows (section 1), so there should be more to gain from history:
  sequence-level context, the recent path, regime and tick size.
- On all rows, the features mostly predict the part t0 and t1 have in common (the "cost" or spread part). On scored rows they
  mostly predict the part where t0 and t1 are opposite (the "direction" part). That fits scored rows being moments
  where direction is more predictable, but it is not proven.

### Implications for modelling
- **Use the ridge as a floor and a sanity check.** Any trained model should beat 0.425 (valid all) and 0.341 (holdout) clearly.
  It is cheap enough to act as a first layer or a skip connection: learn the residual on top of a linear current-row term.
- **Use |y|-weighted losses.** They help on all rows and on the holdout. This agrees with the choice of `wpearson` / `wmse`.
- The room to improve is in **temporal modelling**, not in more single-row features. Longer context, per-sequence
  normalisation and regime inputs such as tick-size proxies and activity rates are the next things to test.

---

## Early observations (~13 sequences): verdicts

| Claim | Verdict | Evidence |
|---|---|---|
| corr(t0, t1) between −0.65 and −0.95 in every sequence | **Revised** | Median −0.85 / −0.83, but 14% (train) and 26% (valid) of sequences are above −0.65; the range reaches −0.22 (n = 400) |
| autocorrelation ≈ 0.93 at lag 1, 0.7 at lag 10, 0.2 at lag 100, ~0 at lag 1000 | **Revised** | More persistent: 0.97–0.98 / 0.86–0.89 / 0.39–0.46 / 0.00; below 0.05 after 370–460 rows (n = 400) |
| scored share 3–13% per sequence (early estimate: 0.7%) | **Mostly confirmed, estimate corrected** | Mean 9.5%, IQR 4.6–12.3%, 5–95% range 1.7–23%, max 60% (n = 1,873) |
| scored rows come in clumps | **Confirmed, with detail** | Bursts of short runs: mean run 3.8 rows, 44% single rows, median gap 6 (n = 200) |
| scored rows have larger \|target\| | **Confirmed, weak** | Scored rate 7% at 1 tick → 15% at 6+ ticks; AUC 0.55; 1.16× weight share (n = 200) |
| i0 "bid" prices are not all below "ask" prices | **Explained** | Per-feature quantile transforms make cross-feature level comparisons meaningless |
| the 22 i0 price features barely correlate (mean 0.03) | **Rejected** | The mean is ~0.03 because strong correlations of opposite sign cancel; mean \|corr\| is 0.71 for levels, and changes are exactly ±1 correlated (n = 400) |
| a7 has ~20–60 distinct values per sequence, −5.20 recurring | **Confirmed and explained** | Median 33 / 28, 5–95% range 15–52; −5.1993 is the quantile-transform floor, 36–44% of a7's rows (n = 400) |
| valid more volatile than train | **Rejected** | Valid std is lower (ratio 0.89, CI 0.84–0.97) but valid is more active (n = 400) |

## Open questions
1. What does `is_scored` select? It picks more predictable rows (placebo test), but no observable rule describes it.
   Worth checking with a trained model: are scored rows the ones where *its* errors are small?
2. Is the tick unit observable from the features? **Partly answered** (§4, Trade features): the quiet value of dv
   gives the unit for 2 of its 3 values (83% of sequences). What separates units 0.657 and 0.241, which share
   quiet value 0.0253? Candidates: how often prices change, or how many distinct price values occur.
   **Answered (`eda/structure.md` §c):** the number of distinct values of price feature 0 separates them; the unit
   is right for 93% of sequences after the 99 warm-up rows and 99% after 1,000 rows. The model already uses it.
3. Does the "buy now / sell now" reading of t0 and t1 hold up? One test: does the (t0 + t1) component track a
   spread-like feature?
   **Checked (`eda/structure.md` §c):** not in its strict form (t0 + t1 ≥ 0 on 14% of rows), and it can't be tested
   against prices: the features carry no price level. New: the targets change only on rows where the i0 book prices move.
4. Why do valid rows correlate more strongly with features than train rows, and which does the test set resemble?
5. How much does history add beyond the current row? **Answered for linear models (A2, 2026-10-26,
   `analysis/history.py`, `eda/history.json`):** 17 causal history columns lift the ridge by only +0.0013 on valid-all
   and +0.0016 on the fold 0 holdout (both real by a bootstrap over sequences). Most of that comes from the 1,000-row
   averages. The GRU's larger lead (0.440 vs 0.426 valid-all) must come from history used non-linearly. See
   `experiment_log.md`.
