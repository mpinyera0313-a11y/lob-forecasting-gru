# Where a server row's time goes, and what a leaner loop could fit

> **Reproduce:** `python -m analysis.inference_profile build`, then `python -m analysis.inference_profile profile`
> (2026-11-04, M2 laptop, 15 valid sequences = 300,000 rows, ≈ 3 min; numbers in `reports/eda/inference_profile.json`), then
> the `validation.bench --against` and `validation.parity` commands below. The shipping `submission/solution.py` was not
> changed. Prototypes live in `analysis/inference_proto/` and build to `dist/proto_*` (git-ignored).

## Verdict: **small**

| Option | Time vs today | Predictions | What it fits in ≤ 45 min | Call |
|---|---:|---|---|---|
| Slim ONNX graph (same kernels, fewer nodes) | **0.88×** | **bit-identical** | still 2 GRU-128, ≈ 40 min instead of ≈ 45 | free: use it in the next ZIP build |
| Hand-written C GRU step | **0.58×** | differs by ≤ 1.7e-6 | **3 GRU-128 (≈ 40 min)**, or one h256 (≈ 44 min) | real but small gain, needs a compiler or an x86 binary on the server: do not build yet |
| numpy / numba step | 1.78× / 1.50× | – | – | no: slower than today |
| Parallel threads | – | – | – | no: 1 vCPU, and only −8% even on two real cores |

The question was whether most of the 24 minutes is overhead. It partly is, but not Python: **36% network, 48%
onnxruntime's per-call machinery, 15% Python and scorer loop.** Python has little left to give; the machinery can only be
removed by leaving onnxruntime. Doing that buys one more member. By the seed-averaging curve a third seed is worth
**≈ +0.0008 on valid-all**, ≈ +0.0004 public (extrapolated; the partner analysis's optimistic best 3: +0.0014; see "What it buys"). We need ≈ +0.017.

## What the harness allows

**Per row.** `PredictionModel()` is built once with no arguments; then `predict(data_point)` is called once per row, every
row, in order, sequence after sequence: 39.4M calls. `data_point` has `seq_ix`, `step_in_seq`, `need_prediction`, `state`
(112 float32). Return `None` on steps 0–98, otherwise two finite values, shape `(2,)`, `[t0, t1]`. State is updated on every
row and reset when `seq_ix` changes. A row must be answered before the next arrives, so **no batching over time**.

| Item | Status | Source |
|---|---|---|
| numpy, onnxruntime, pyarrow | **guaranteed**, pinned in the starter pack | `requirements.txt` |
| Python threads, ORT threads | not forbidden; useless on **1 vCPU** | `docs/submission_guide.md` |
| Helper modules and weight files in the ZIP | **explicitly allowed**, ≤ 20 MB, relative paths | `docs/submission_guide.md` |
| Compiled code (a `.so` in the ZIP, or compiling at start-up) | **not mentioned**, so not forbidden; not promised to work either | no rule names it |
| gcc on the server | **likely**: the published Dockerfile installs `build-essential`, but the file is cut off (`REST IS CENSORED`) | `docs/submission_guide.md` |
| numba | **unknown**: `NUMBA_CACHE_DIR` is set, which hints at it, but the scorer's real package list is not published | `docs/submission_guide.md` |
| Other packages | no internet, so no `pip install`; organisers add packages on request (Discord / email) | `docs/submission_guide.md` |
| Forbidden | internet, GPU, external data, sharing code, "messing with the infra" | `docs/rules.md` |
| Required | deterministic: same input, same output | `docs/faq.md` |

The real server harness is not public; `utils.ScorerStepByStep` is the organisers' published equivalent and is what was
timed. If compiled code is ever used, ask the organisers first: the docs neither allow nor forbid it, and it would come up in
the prize code review.

## Where the time goes (µs/row, laptop, 300,000 rows, scorer loop)

| Stage | GRU-128 | Two-seed pair | Measured by |
|---|---:|---:|---|
| Row parsing: building `DataPoint` (scorer) | 0.47 | 0.47 | no-op model |
| Scorer's checks on the returned value | 1.03 | 1.03 | no-op model |
| `predict()`: reading ids, order checks | 0.10 | 0.09 | timers |
| `predict()`: `np.asarray`, copying 112 features | 0.72 | 2.35 | timers |
| **`run_with_iobinding`** | **21.32** | **40.12** | timers |
| – of which the kernels (normalise, GRU, head) | 9.15 | 18.79 | one batched call |
| – of which per-call machinery | 12.17 | 21.33 | difference |
| State handling in Python (swapping the binding) | 0.03 | 0.03 | timers |
| Output: copy, finite check | 0.45 | 0.45 | timers |
| Not attributed (call frames, loop) | 1.11 | −0.51 | difference |
| **Total** | **25.23** | **44.03** | scorer loop, 3 runs, median |

Timer cost (33 ns per read) is subtracted; the pair's negative remainder shows the stage numbers are good to about ±1 µs.
Reading the parquet file adds 0.91 µs/row on the laptop.

- **Lower bound with no Python around it: 9.15 µs/row** (18.79 for the pair), the same graph over whole sequences in one
  call. A tight Python loop around `run_with_iobinding` gives 21.78, so Python accounts for almost nothing of the gap.
- **Normalisation and state inside the graph.** onnxruntime's profiler reports 1.0 µs for each of Sub, Div, Clip, Split,
  Concat, and 2.0 for the two Squeezes, against 19.0 for the two GRU nodes. The profiler rounds to whole µs: removing six
  small nodes really saves 2.9 µs, so ≈ 0.5 µs each, half what it reports (and half the earlier "≈ 1 µs per small node").
- **The GRU nodes cost 19 µs in streaming but under 9 in a batched call.** Each one-row call repeats its setup. No session
  option reaches that; it is inside the kernel.
- **On the server**, single 24m21s = 37.1 µs/row and pair 44m42s = 68.1 µs/row give **31 µs per member + 6 µs for everything
  else**. So the loop outside the model is only ≈ 4 minutes of the 24.

## What a leaner loop gives (measured)

Interleaved bench: 40,000 rows, 5 rounds, turns of 2,000 rows, in groups of five with today's single ZIP first and last. The
two ends agree within 2%. A first attempt with 14 models in one group read 39.6 µs for the reference (cold caches): do not
interleave that many. Server time = ratio × the measured 24m21s, which **reproduces two known values**: pair 45.2 min
(measured 44m42s), h256 61.1 min (screen estimate: 61).

| Model | Kernel | µs/row | × today | Server (min) | ≤ 45 min? |
|---|---|---:|---:|---:|:-:|
| GRU-128 | today | 22.5 | 1.000 | 24.4 | yes |
| | slim | 21.0 | 0.878 | 21.4 | yes |
| | C | 13.7 | 0.575 | 14.0 | yes |
| Pair | today | 41.9 | 1.855 | 45.2 | at the limit |
| | slim | 36.9 | 1.631 | 39.7 | yes |
| | C | 24.7 | 1.092 | 26.6 | yes |
| 3 members | C | 37.0 | 1.648 | **40.1** | **yes** |
| 4 members | C | 48.7 | 2.165 | 52.7 | no (under 60) |
| 6 members | C | 72.6 | 3.229 | 78.6 | no |
| h160 | today / slim / C | 29.2 / 26.4 / 18.3 | 1.285 / 1.161 / 0.805 | 31.3 / 28.3 / 19.6 | yes |
| h256 | today / slim / C | 56.4 / 54.0 / 40.7 | 2.508 / 2.399 / 1.810 | 61.1 / 58.4 / **44.1** | C only, just |

Each C member costs ≈ 12 µs on the laptop. numpy measured 40.9 µs/row (1.785×), numba 35.5 (1.50×, jitted loops, not tuned;
it would need a package we cannot confirm). Two sessions on two Python threads took 41.4 µs/row against 45.0 in series on the
laptop, with real spare cores; one vCPU has none.

**Prediction identity (parity tool).**
- **Slim:** `validation.parity --against` the shipped ZIPs, 5 × 20,000 rows, single and pair, and h256: **bit-identical**.
  It works with the unchanged faster `solution.py`.
- **C:** not bit-identical, because the sums run in another order. Max difference to the ONNX batched predictions:
  **1.61e-6** (single, 5 sequences), **1.31e-6** (pair, 5), **1.49e-6** (pair, **30 sequences**), **1.67e-6** (h256, 3).
  It does not grow along the sequence. Against predictions of size ≈ 0.5 that is under a millionth of the metric, and it
  is deterministic. **PASS at tolerance 1e-3** (and under the tool's default 1e-4).

## Why the C kernel stops at 0.58×

Its step takes 12 µs and it reads all 760 KB of weights on every row. A separate test with the same multiply-accumulate count
gives ≈ 7 µs while the weights fit in L1 (128 KB) and **≈ 11.4 µs from 256 KB up to 4 MB, whatever the loop**: that is the
laptop's L2 read rate, ≈ 66 GB/s, and the kernel is already at it. Tuning the C has nothing left.

**Risks the laptop cannot show:**
- **Cache on the server.** This M2 has 16 MB of L2. Three members are 2.3 MB of weights, h256 is 2.9 MB. A server vCPU usually
  has 1–2 MB of L2 and a slower, shared L3, so the 3-member and h256 figures are **best cases**.
- **x86.** All C numbers are NEON on ARM, projected with a factor measured on onnxruntime. The server's AVX2 / AVX-512 kernels
  could be faster or slower than the factor suggests.
- **Getting the code there.** It needs gcc at run time, or a Linux x86-64 binary, which this laptop cannot build (no Docker).
  A fallback to onnxruntime would take ≈ 66 min for 3 members and fail the run, so one probe upload would have to come first.

## What it buys

Averaging n seeds follows gain(n) = g × (1 − 1/n). Two seeds gave +0.0024 valid-all, so g ≈ +0.0048 and a **third seed
adds ≈ +0.0008**; a fourth, which does not fit, +0.0004. On the leaderboard two seeds gave +0.0011, so a third would
give ≈ +0.0004. This is an extrapolation, not a measurement; the one measured three-model figure is the partner analysis's best 3 at +0.0014
over the seed pair on 300 valid sequences, but those members were picked after the fact, so that is optimistic. h256 alone (≈ 44 min, best case) is a "possible" +0.0014 / +0.0029, about what the current pair already gives. Neither closes a gap of +0.017.

**Recommendation.** Use the slim graph when the next ZIP is built: no risk, ≈ 5 minutes of margin on a pair. Keep the C kernel
in reserve; revisit it only if a new recipe makes a third member clearly worth more than ≈ +0.0008.

Commands:

```bash
python -m validation.bench --submission dist/submission_gru_h128_plusvalid_ep6_20261028_224205_fastsol.zip \
    --against dist/proto_k3_c dist/proto_k4_c dist/proto_k6_c dist/proto_single_ort --rows 40000 --rounds 5
python -m validation.parity --submission dist/proto_pair_c --sequences 30 --tolerance 1e-3
python -m validation.parity --submission dist/proto_pair_slim --against dist/submission_ensemble_plusvalid_ep6_s42_s43_fastsol.zip --sequences 5
```
