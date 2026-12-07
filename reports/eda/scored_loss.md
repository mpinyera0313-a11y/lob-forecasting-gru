# Scored-rows loss test

> **Reproduce:** `python -m validation.scored_loss setup --dir training/runs/laptop_20261102_scoredloss`, then that folder's
> `run.sh` (six runs, one at a time, then `validation.scored_loss evaluate`). Laptop M2 (MPS), 2026-11-02 18:50–21:41,
> commits `c5f4d89` / `0c98a5b`. Numbers: `reports/eda/scored_loss.json`.
>
> **Question.** The metric counts only `is_scored` rows, so the best prediction there is E[y | x, scored], not E[y | x].
> If the loss counts scored rows more, does the model get better on them? The GRU still reads every row; only the loss
> weights change.

## Design

- **Data:** only valid has the mask. Valid is split by sequence (seed 0) into **half A, 936 sequences, trained on**, and
  **half B, 937 sequences, judged on** (`halves.json` in the run folder).
- **Recipe:** A3's (`gru_small`: GRU 2×128, wpearson, 3 epochs, cosine 1e-3 → 1e-5, batch 64, 2,000-row windows) on all of
  half A: **441 steps**. Check-ups ran on 100 train sequences, as a curve only; the export is the final weights
  (`eval.select: last`), so nothing was selected on half B.
- **Variants** differ only in `train.unscored_weight`, the loss weight of required rows that are not scored (scored rows
  keep weight 1, multiplied into wpearson's |y| weights). Each ran with seeds 42 and 43:
  - **(i) control:** 1.0;
  - **(ii) scored only:** 0.0;
  - **(iii) 0.25.**
- **Checks before running:**
  - The variants read identical windows, features and targets.
  - w = 1.0 is bit-identical to the option unset (same `model.onnx`, weights and optimiser state after 5 steps).
  - The default code path is unchanged.
  - Windows without scored rows add only zero weight; an all-zero batch gives loss 0 with finite gradients.
- **Decision rule (recorded before running):** worth a full-scale test only if (ii) or (iii) beats the
  control on half B's scored rows by **≥ +0.005 in both seeds, with the bootstrap interval above 0**, and loses **no more
  than 0.01** on all required rows. A3-scale seed noise is ≈ 0.002.

## Results (half B, 937 sequences)

| run | WP scored rows | WP all required rows | training time |
|---|---:|---:|---:|
| control, seed 42 | 0.6297 | 0.4718 | 46 min |
| control, seed 43 | 0.6343 | 0.4751 | 20 min |
| scored only, seed 42 | 0.6507 | 0.4298 | 30 min |
| scored only, seed 43 | 0.6504 | 0.4292 | 22 min |
| **0.25, seed 42** | **0.6435** | **0.4722** | 21 min |
| **0.25, seed 43** | **0.6480** | **0.4760** | 20 min |

The first run's 46 min includes MPS warm-up and a check of the evaluation code running alongside it; the others took
20–30 min.

Differences vs the control of the same seed (paired bootstrap over half-B sequences, 2,000 resamples; seed mean = both
seeds' differences on the same resample):

| variant | scored rows, seed 42 | seed 43 | seed mean | all rows, seed mean | rule |
|---|---|---|---|---|---|
| (ii) scored only | +0.0210 [+0.0178, +0.0241] | +0.0161 [+0.0130, +0.0191] | +0.0185 [+0.0155, +0.0216] | **−0.0439** [−0.0478, −0.0403] | ✗ (all rows −0.044) |
| **(iii) 0.25** | **+0.0137 [+0.0124, +0.0151]** | **+0.0137 [+0.0123, +0.0151]** | **+0.0137 [+0.0124, +0.0151]** | **+0.0006** [−0.0001, +0.0013] | **✓** |

On the training check-ups (100 unseen train sequences, all rows), the 0.25 runs end level with or slightly above the
controls (0.354 / 0.364 vs 0.352 / 0.361). Scored-only falls to 0.314 / 0.315.

**Which rows are scored (half B):** 9.45% of required rows. Rows with |y| > 1 (either target) are **35.4% of scored rows
vs 27.0% of the other required rows**. Scored rows lean toward large moves, which the |y| weights already favour, but
the gain is much larger than that alone would suggest.

## Verdict: **worth a full-scale run** (variant iii, weight 0.25)

- (iii) clears the rule with a wide margin. +0.0137 on scored rows in both seeds, intervals far above 0, is about 7× the
  A3-scale seed noise. All required rows don't lose anything (+0.0006).
- (ii) gains more on scored rows (+0.0185) but gives up 0.044 on all rows: it fails the rule. Fitting only to scored rows
  over-specialises; a quarter weight on the rest keeps the general fit.
- For scale: the public score has tracked valid scored − 0.027 for every model so far (B2, ep6, A3). A gain of this size
  on scored rows would be the largest single step since training on valid, if it carries over.

**Caveat.** Only valid has the mask, and the FAQ warns that the hidden test mask may be selected differently. This shows
the effect on valid's mask, not on the test's; only the leaderboard can show the latter. One encouraging sign: the
"valid scored − 0.027 ≈ public" rule held for every model where it could be checked (A3, B2, ep6: models not trained
on valid), which suggests the test mask is not very different in how it relates to the models.

**What a full-scale test needs (not done):**
- Train has no mask, so only the valid rows can be reweighted. In the train + valid recipes valid is ≈ 18% of the
  sequences, so the effect may be diluted.
- `train.unscored_weight` currently refuses mixed train + valid data. A full-scale version needs a small change: weight
  only rows that have a mask, and leave train rows at 1.
- Two possible designs:
  - **(a)** plusvalid_ep6 with 0.25 on valid's unscored rows, judged only by the leaderboard against 0.65381.
  - **(b)** train folds 1–4 + valid half A, weighted, against the same recipe unweighted, judged on half B's scored rows
    locally before any upload.
