# Ensemble partners: different models vs a second seed, and per-regime choice

> **Reproduce:** `python -m analysis.partners` (2026-11-02; ≈ 25 min on the M2 the first time,
> predictions cached in `reports/eda/partners_cache/`, git-ignored, 1.5 GB). Numbers: `reports/eda/partners.json`.
> Nothing was trained.
>
> **Sample:** the 300 valid sequences of `analysis.structure` (seed 0). Each run's `best.pt` was picked on 300 seed-42
> valid check-up sequences, ≈ 50 of which are in this sample: the same slight optimism for every model.
>
> **Groups:**
> - **F** (full scale, train folds 1–4): 13 models, anchor `gru_h128_ep6`, seed partner `gru_h128_ep6_seed43`.
> - **A** (A3 scale, the same 1,000 train sequences): 9 models, anchor A3 (`gru_small`), seed partner `gru_small_seed43`.
>
> Every model is scored on valid, which none of them trained on. plusvalid / alldata runs only appear in the fold-0
> check (last section).
>
> **Statistics:** pairs are equal-weight averages. Bootstraps are paired over sequences, 2,000 resamples, as in
> `validation.compare`. Combinations and oracles are scored through per-sequence cross moments, which are exact up to the
> metric's clipping (≤ 5e-5 here); every step-1 and best-subset number is recomputed exactly.

## Verdict: **nothing**

**No existing model is a better partner than a second seed, and no regime-based choice helps.**
- The best partner, the LSTM, adds +0.0002 [−0.0017, +0.0022] over ep6 + its second seed, and costs ≈ 49 min on the
  server against 44.7 min.
- The TCN matches the earlier TCN screen: +0.0005 [−0.0018, +0.0029] vs A3, against +0.0041 for A3's second seed.
- Per-regime oracles reach at most +0.0003 (F) / +0.0007 (A) over the best equal-weight pair. The only large ceiling,
  picking the better model per sequence (+0.005), is just as large for a second seed. It is noise, not structure, and no
  observable gate captures any of it (step 3: −0.0004 to +0.0003, one inconsistent +0.0013).
- **Next to the real final model** (plusvalid_ep6, fold 0): its own second seed adds +0.0051; the best existing
  partners add −0.0005 to +0.0014.

**Recommendation:** the ensemble lever is two seeds of the best recipe. That is already built:
`dist/submission_ensemble_plusvalid_ep6_s42_s43_fastsol.zip`, public 0.65487 (as `1WM3MV8V`), ≈ 45 min with the faster
loop. Don't spend Kaggle quota on a different-architecture partner. No final candidate came out of the sample, so
nothing was extended to the full valid set.

## Step 1: partner values (valid, all required rows)

**Group F**: ep6 alone **0.5098**; ep6 + ep6_seed43 **0.5122** (+0.0024 [+0.0008, +0.0040]).

| partner M | M alone | ep6 + M | vs ep6 | vs ep6 + seed 43 | corr(ep6, M) | server, pair |
|---|---:|---:|---|---|---:|---:|
| `lstm` (LSTM 2×128, 3 ep) | 0.4996 | **0.5125** | +0.0026 [+0.0009, +0.0043] | **+0.0002 [−0.0017, +0.0022]** | **0.937** | ≈ 49 min |
| `ep6_seed43` (seed partner) | 0.5075 | 0.5122 | +0.0024 [+0.0008, +0.0040] | – | 0.966 | 44.7 (measured) |
| `timing` (+event_timing) | 0.5067 | 0.5119 | +0.0021 [+0.0006, +0.0036] | −0.0003 [−0.0019, +0.0013] | 0.965 | ≈ 54 |
| `h160` (2×160) | 0.5074 | 0.5119 | +0.0020 [+0.0005, +0.0034] | −0.0004 [−0.0020, +0.0011] | 0.968 | ≈ 49 |
| `tick` (+tick_hint) | 0.5057 | 0.5115 | +0.0017 [+0.0002, +0.0031] | −0.0007 [−0.0023, +0.0009] | 0.965 | ≈ 49 |
| `l3` (3×128) | 0.5063 | 0.5113 | +0.0015 [−0.0002, +0.0031] | −0.0009 [−0.0025, +0.0007] | 0.969 | ≈ 51 |
| `seed43` (3 ep) | 0.5052 | 0.5112 | +0.0014 [−0.0004, +0.0030] | −0.0010 [−0.0024, +0.0003] | 0.965 | 44.7 |
| `wmse` | 0.5041 | 0.5106 | +0.0008 [−0.0007, +0.0021] | −0.0017 [−0.0031, −0.0002] | 0.969 | 44.7 |
| `ep6_drop01` | 0.5095 | 0.5105 | +0.0007 [+0.0001, +0.0012] | −0.0017 [−0.0033, −0.0001] | 0.992 | 44.7 |
| `drop01` | 0.5065 | 0.5105 | +0.0006 [−0.0008, +0.0019] | −0.0018 [−0.0034, −0.0002] | 0.979 | 44.7 |
| `b2` (B2) | 0.5065 | 0.5101 | +0.0003 [−0.0011, +0.0015] | −0.0022 [−0.0037, −0.0006] | 0.982 | 44.7 |
| `b256` | 0.4990 | 0.5097 | −0.0001 [−0.0021, +0.0017] | −0.0025 [−0.0046, −0.0005] | 0.957 | 44.7 |

On scored rows: ep6 0.6762, + seed 43 0.6782. LSTM +0.0004 [−0.0023, +0.0037] and timing +0.0001 vs the seed pair;
the rest are below it.

- **Diversity pays only with quality.** The LSTM is the most different model (corr 0.937) and is 0.010 weaker alone. The
  two effects cancel, leaving it level with a second seed. Same-seed variants (ep6_drop01, corr 0.992) add almost
  nothing, as the same-seed ensemble showed.
- **Server time** (≈ 44.7 min × (1 + r) / 2, r = the member's bench ratio to a GRU-128; rough): only GRU-128 partners
  stay at the ≈ 45-min gate; LSTM / h160 / tick ≈ 49, l3 ≈ 51, timing ≈ 54.
- **Three and four members** (equal weights): best 3 = ep6 + ep6_seed43 + lstm **0.5136** (+0.0014 over the seed pair),
  ≈ 71 min; best 4 = + ep6_drop01, 0.5136, ≈ 94 min. Neither fits the 60-min limit, and the third member adds little.

**Group A**: A3 alone **0.4681**; A3 + seed 43 **0.4722** (+0.0041 [+0.0020, +0.0065]).

| partner M | M alone | A3 + M | vs A3 | vs A3 + seed 43 | corr(A3, M) | server, pair |
|---|---:|---:|---|---|---:|---:|
| `a3_seed43` (seed partner) | 0.4688 | **0.4722** | +0.0041 [+0.0020, +0.0065] | – | 0.963 | 44.7 |
| `flow` (+trade_flow) | 0.4703 | 0.4714 | +0.0033 [+0.0022, +0.0045] | −0.0008 [−0.0030, +0.0013] | 0.978 | ≈ 56 |
| `activity` | 0.4683 | 0.4698 | +0.0017 [+0.0010, +0.0025] | −0.0024 [−0.0047, −0.0003] | 0.983 | ≈ 53 |
| `tick` | 0.4673 | 0.4696 | +0.0015 [+0.0007, +0.0022] | −0.0027 [−0.0054, −0.0003] | 0.981 | ≈ 49 |
| `imbalance` | 0.4672 | 0.4692 | +0.0011 [+0.0004, +0.0019] | −0.0030 [−0.0051, −0.0010] | 0.984 | 44.7 |
| **`tcn`** (64 ch) | 0.4577 | 0.4686 | **+0.0005 [−0.0018, +0.0029]** | −0.0037 [−0.0059, −0.0015] | 0.929 | ≈ 52 |
| `tcn_c32` | 0.4493 | 0.4646 | −0.0035 [−0.0063, −0.0008] | −0.0077 [−0.0103, −0.0051] | 0.911 | ≈ 46 |
| `tcn_rf2k` (half-trained) | 0.4457 | 0.4638 | −0.0043 [−0.0071, −0.0013] | −0.0084 [−0.0111, −0.0058] | 0.903 | ≈ 58 |

- **The TCN matches the earlier TCN screen** (+0.0005 vs A3 there too, on full valid [−0.0006, +0.0017]). It is the most different
  model (corr 0.90–0.93) but far weaker alone, so a second seed is ≈ 8× more useful.
- Best 3 = a3_seed43 + tick + flow, 0.4738 (+0.0016 over the seed pair), ≈ 83 min. Best 4 = + tcn, 0.4739. Neither fits.

## Step 2: ceilings (oracles: they use the targets)

Pooled WP (unclipped moments) for the anchor + top-3 partners and the seed partner. "pick" = the better model per
regime; "weights" = the best weight per regime (grid 0.05).

| Group F, partner | equal pair | best of two per sequence | pick per tick unit | weights per tick unit | weights per activity q. | weights per volatility q. | weights per time (< 1,000 rows / rest) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lstm` | 0.5125 | 0.5112 | 0.5098 | **0.5128** | 0.5128 | 0.5125 | 0.5125 |
| `timing` | 0.5119 | 0.5172 | 0.5104 | 0.5125 | 0.5123 | 0.5122 | 0.5121 |
| `h160` | 0.5119 | 0.5170 | 0.5100 | 0.5122 | 0.5122 | 0.5122 | 0.5120 |
| `ep6_seed43` | 0.5123 | **0.5175** | 0.5102 | 0.5125 | 0.5127 | 0.5125 | 0.5124 |

| Group A, partner | equal pair | best of two per sequence | pick per tick unit | weights per tick unit | weights per activity q. | weights per volatility q. | weights per time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `flow` | 0.4714 | 0.4776 | 0.4703 | 0.4720 | 0.4721 | 0.4715 | 0.4715 |
| `activity` | 0.4698 | 0.4735 | 0.4691 | 0.4702 | 0.4704 | 0.4705 | 0.4698 |
| `tick` | 0.4695 | 0.4785 | 0.4694 | 0.4707 | 0.4700 | 0.4697 | 0.4696 |
| `a3_seed43` | 0.4722 | **0.4793** | 0.4713 | **0.4729** | 0.4729 | 0.4726 | 0.4722 |

- **Per-regime ceilings are tiny.** Over the best equal-weight pair (F: ep6 + lstm 0.5125; A: A3 + seed 43 0.4722), the
  best per-regime weights add **+0.0003 (F)** and **+0.0007 (A)**. The best weights stay near 0.5 in almost every
  regime. Picking one model per regime is always worse than averaging.
- **Picking per sequence** reaches +0.005 (F) / +0.007 (A) over the best pair. But it is **as large for the second seed
  as for any other model** (F: 0.5175 vs 0.5172 for timing; A: 0.4793 vs 0.4785 for tick). Choosing per sequence
  between two runs of the same recipe exploits which run happens to be right on that sequence. That is noise, not a
  regime a gate could learn.

## Step 3: a gate on observable regimes

Run because the per-sequence ceiling exceeds +0.003 (for the partner with the largest ceiling over its pair). One
weight per regime is chosen on one half of the sequences and tested on the other, vs the equal-weight pair:

| | time (< 1,000 rows / rest) | activity quartile | tick unit |
|---|---|---|---|
| F, ep6 + timing | −0.0000 [−0.0006, +0.0005] / +0.0002 [−0.0001, +0.0004] | +0.0000 [−0.0010, +0.0010] / +0.0003 [−0.0005, +0.0012] | −0.0001 [−0.0007, +0.0006] / −0.0001 [−0.0011, +0.0012] |
| A, A3 + tick | −0.0004 [−0.0009, +0.0001] / −0.0003 [−0.0006, +0.0001] | +0.0004 [−0.0005, +0.0014] / −0.0002 [−0.0014, +0.0009] | +0.0013 [+0.0005, +0.0022] / −0.0003 [−0.0019, +0.0012] |

The activity and tick-unit labels here use the whole sequence (the tick unit is 93–99% recoverable early), so
these gates are if anything optimistic. Everything is zero, except one half of A's tick-unit gate, and the other half
reverses it (the chosen weights differ completely between halves). **Nothing.**

## Fold-0 check: next to the real final model

plusvalid_ep6 (train folds 1–4 + valid, 6 epochs) as the anchor on 300 fold-0 sequences outside its check-ups (the
sample of `analysis.structure`). Group F never saw fold 0.

| | WP | vs plusvalid_ep6 | vs plusvalid_ep6 + its seed 43 |
|---|---:|---|---|
| plusvalid_ep6 alone | 0.4506 | | |
| + its seed 43 | **0.4557** | +0.0051 | |
| + `timing` | 0.4520 | +0.0014 [−0.0005, +0.0032] | −0.0037 [−0.0056, −0.0016] |
| + `h160` | 0.4510 | +0.0004 [−0.0015, +0.0022] | −0.0046 [−0.0066, −0.0027] |
| + `lstm` | 0.4501 | −0.0005 [−0.0026, +0.0014] | −0.0056 [−0.0082, −0.0033] |

The existing partners trained on less data (no valid, 3 epochs), so this is unfair to them. But it is the real choice
with the models that exist, and the second seed wins by 0.004–0.006.
