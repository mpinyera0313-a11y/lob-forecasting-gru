# Full-scale scored-rows loss test

> **Question.** At A3 scale on valid only, weight 0.25 on unscored rows gained +0.0137 on scored rows in both seeds,
> with nothing lost on all rows (`scored_loss.md`). Does it still help when most training sequences (train, no
> mask) keep weight 1?
>
> **Judge:** valid half B (937 sequences, the halves: `validation/splits/valid_halves.json`; no run trained on it), on
> scored rows and on all required rows. Plus all of fold 0 (2,122 train sequences, all rows), which no run trained on;
> design (b)'s check-ups there select nothing (`eval.select: last`).
>
> **Statistics:** paired bootstrap over sequences, 2,000 resamples. **Rule:** continue only if scored rows beat the
> control by ≥ +0.005 with the interval above 0, and all rows lose ≤ 0.01.
>
> **Reproduce:** `python -m validation.scored_loss fullscale --name design_b --control <ctrl> --runs <w025>` (and
> `--reference training/runs/gru_h128_ep6_seed43_20261028_231936`). Numbers: `reports/eda/scored_loss_fullscale.json`.

## Design (b): train folds 1–4 + valid half A from scratch (Kaggle versions 26–27)

Recipe = `gru_h128_ep6` on 8,485 train + 936 half-A sequences, 8,832 steps, seed 42, final weights. Runs:
`gru_h128_ep6_vA_ctrl_20261103_091529` (weight 1) and `gru_h128_ep6_vA_w025_20261103_085026` (0.25 on unscored valid
rows). Kaggle sessions 1.16 / 1.23 h (0.29 s/step; warm-up 27.1 GB at 68–80 MB/s).

| model | half B scored | half B all | fold 0 all |
|---|---:|---:|---:|
| `gru_h128_ep6` (reference, train only) | 0.6704 | 0.5035 | 0.4386 |
| `gru_h128_ep6_vA_ctrl` | **0.6727** | **0.5069** | **0.4410** |
| `gru_h128_ep6_vA_w025` | 0.6716 | 0.5041 | 0.4397 |

| comparison | half B scored | half B all | fold 0 all |
|---|---|---|---|
| **w025 vs control** | **−0.0011 [−0.0018, −0.0003]** | −0.0028 [−0.0037, −0.0018] | −0.0013 [−0.0023, −0.0002] |
| control vs ep6 | +0.0022 [+0.0007, +0.0038] | +0.0034 [+0.0016, +0.0053] | +0.0024 [+0.0008, +0.0040] |
| control vs ep6_seed43 | +0.0007 [−0.0013, +0.0026] | +0.0034 [+0.0015, +0.0053] | −0.0004 [−0.0023, +0.0015] |
| w025 vs ep6 | +0.0012 [−0.0003, +0.0025] | +0.0007 [−0.0011, +0.0026] | +0.0011 [−0.0005, +0.0027] |
| w025 vs ep6_seed43 | −0.0003 [−0.0022, +0.0015] | +0.0006 [−0.0010, +0.0022] | −0.0017 [−0.0041, +0.0006] |

**Verdict (b): fails the rule; nothing.**
- At full scale the 0.25 weight **loses a little on every view**, scored rows included (−0.0011, interval below 0). The
  +0.0137 from A3 scale does not carry over.
- Adding half A as ordinary data helps instead: +0.0022 to +0.0034 vs ep6 on all three views. That is the train-on-valid effect of
  training on valid, again.
- **Why the A3-scale gain may vanish (untested):** at A3 scale all the training data had a mask. Here 90% of the
  training sequences (train) have none and keep weight 1. The weighting then only removes three quarters of the weight
  on 90% of half A's rows: it shrinks the model's exposure to the valid distribution without telling it which train rows
  are "scorable". At A3 scale, the control (a GRU on 936 sequences) was also much weaker on scored rows (0.63 vs 0.67
  here), leaving more room to gain.
- **Limits:** one seed per arm. The two runs share seed, initial weights and data order, so the paired intervals are
  tight, but run-to-run divergence at full scale is ≈ 0.001–0.003. −0.0011 on scored rows is within that, so
  read it as "no gain" rather than a firm loss. It is far from the +0.005 the rule needs.
- **`gru_h128_ep6_vA_w010`** (weight 0.10) would push further in the direction that lost here; not worth its ≈ 1.2 h.

## Design (c): fine-tune ep6 on half A (Kaggle versions 28–29)

Start = ep6's weights and normaliser (`cloud/init/gru_h128_ep6.pt`, sha256 `5413f50b…`, recorded in each run's
`run_info.json`). The runs train on valid half A only: 3 epochs, 441 steps, lr 3e-4 cosine to 1e-5, fresh optimiser,
seed 42, final weights:
- `gru_h128_ft_vA_ctrl_20261103_125219`: weight 1;
- `gru_h128_ft_vA_w025_20261103_125415`: weight 0.25.

Sessions 10–12 min. Here the mask covers all of the fine-tuning data, as at A3 scale.

| model | half B scored | half B all | fold 0 all |
|---|---:|---:|---:|
| `gru_h128_ep6` (start point) | 0.6704 | 0.5035 | 0.4386 |
| `gru_h128_ft_vA_ctrl` | 0.6707 | 0.5072 | 0.4381 |
| `gru_h128_ft_vA_w025` | **0.6725** | 0.5072 | 0.4381 |
| `gru_h128_ep6_vA_ctrl` (design b's control) | 0.6727 | 0.5069 | 0.4410 |

| comparison | half B scored | half B all | fold 0 all |
|---|---|---|---|
| **ft w025 vs ft control** | **+0.0018 [+0.0013, +0.0023]** | +0.0000 [−0.0003, +0.0004] | +0.0000 [−0.0002, +0.0003] |
| ft control vs ep6 | +0.0003 [−0.0016, +0.0023] | +0.0037 [+0.0021, +0.0054] | −0.0005 [−0.0019, +0.0009] |
| ft w025 vs ep6 | +0.0020 [+0.0003, +0.0038] | +0.0037 [+0.0021, +0.0053] | −0.0005 [−0.0019, +0.0009] |
| ft control vs ep6_seed43 | −0.0012 [−0.0036, +0.0011] | +0.0037 [+0.0013, +0.0060] | −0.0033 [−0.0053, −0.0011] |
| ft w025 vs ep6_seed43 | +0.0005 [−0.0016, +0.0027] | +0.0037 [+0.0014, +0.0059] | −0.0032 [−0.0053, −0.0012] |
| ft control vs design (b) control | −0.0020 [−0.0036, −0.0003] | +0.0003 [−0.0015, +0.0020] | −0.0029 [−0.0046, −0.0010] |
| ft w025 vs design (b) control | −0.0002 [−0.0018, +0.0013] | +0.0003 [−0.0014, +0.0020] | −0.0028 [−0.0046, −0.0010] |

**Verdict (c): the weight works, but small: fails the rule.** With the mask on all the fine-tuning data, 0.25 gains
**+0.0018 on scored rows** with a tight interval, and costs nothing on all rows or fold 0. The mechanism is real, but it
is ≈ 1/8 of the A3-scale effect and well under +0.005. A model that already sees every row of 8,485 sequences has
little left to re-fit toward scored rows.

**Fine-tuning itself:** it improves all rows of half B (+0.0037, the valid distribution) but not its scored rows
(+0.0003), and not fold 0 (−0.0005 vs ep6, −0.0033 vs ep6_seed43). It adapts to valid without generalising. It is
also **worse than simply training on train + half A from scratch** (design b's control): −0.0020 on scored rows and
−0.0029 on fold 0. The weighted fine-tune only catches up with that control on scored rows (−0.0002) and stays behind
on fold 0 (−0.0028).

## Conclusions

1. **The scored-rows weighting is real but small at full scale; the lever is closed.** It gives +0.0018 on scored rows
   when the weighted data is all masked (fine-tune), and −0.0011 when mixed with train data from scratch. Both fail the pre-set
   +0.005 rule. The +0.0137 at A3 scale was mostly a small, weak model's room to improve.
2. **The best use of valid stays what we have:** train on it as ordinary data, from scratch, with the rest
   (plusvalid / alldata). Fine-tuning on it is worse than that.
3. **Nothing new to ship.** The final candidates stay the plusvalid_ep6 two-seed ensemble (public 0.65487) and its
   all-data twin (0.65472).
4. **The one cheap option left (not recommended):** fine-tune plusvalid_ep6 on all of valid with weight 0.25 (≈ 0.2 h on
   Kaggle). At best ≈ +0.002 on valid scored rows by (c). It cannot be judged locally, since that model trained on all of
   valid, so only an upload could judge it, and the test mask may be selected differently (FAQ). Fine-tuning also lost
   on fold 0 here.
5. **Caveat:** one seed per arm. In both designs the two arms share seed and data order, so the paired intervals are
   tight, but full-scale run-to-run noise is ≈ 0.001–0.003.
