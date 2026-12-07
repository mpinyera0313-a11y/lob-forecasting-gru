# Training on Kaggle: checklist

The notebook is one cell, [`kaggle_notebook.py`](kaggle_notebook.py). It fetches [`kaggle_setup.py`](kaggle_setup.py)
from the repo and runs it. That script clones the repo, finds the data, installs the pinned packages, checks
the GPU, warms the page cache with the run's data (stages `timed`, `full`, `resume`), runs one training stage and checks `run_info.json`. Every step prints how long it took. No model code lives in
the notebook, so a new commit needs no notebook edit: `REF` picks what runs.

**One-time setup:** a Kaggle account with phone verification; a fine-grained, read-only GitHub token saved as the
Kaggle Secret `GITHUB_TOKEN`; a private Kaggle dataset named `wnn-connectome-data` holding the organisers'
`train.parquet` and `valid.parquet`; a Kaggle API token in `~/.kaggle/access_token` to download run outputs.

## Stages, in order

| `STAGE` | What it does | Expect | Check before moving on |
|---|---|---|---|
| `smoke` | `smoke.yaml` on the GPU | ~5–10 min, mostly installing | the log ends with `run_info: {... "environment": "kaggle", "device": "cuda" ...}` |
| `timed` | cache warm-up (≈ 24 GB, ≈ 9 min at 46 MB/s), then the `CONFIG` recipe for 60 steps with two check-ups | ≈ 20 min | the `config:` line, the `warm-up` lines (complete, warm vs cold ms per sequence), and the `timing` / `projected full session` lines |
| `full` | cache warm-up, then the full `CONFIG` recipe; stops cleanly after 11 h minus setup and warm-up | ≈ 45–60 min for `gru_h128`-sized recipes (B2 without warm-up: 2.1 h) | `"finished": true`; if not, use `resume` |
| `timed` / `full` with `CONFIG2` | both recipes at once, `CONFIG` on GPU 0 and `CONFIG2` on GPU 1, after one shared warm-up | a little more than one run (both share the CPUs) | the `second GPU:` line, then per run the lines prefixed `[A ...]` / `[B ...]`: `run_info`, `speed`, and at the end `cache after training: ... still warm` |
| `resume` | cache warm-up, then continues the run in an attached earlier version's output | rest of the run | the same as `full` |

**Train + valid recipes** (`*plusvalid*`, 29.9 GB of data; `*alldata*`, 34.9 GB) don't fit the warm-up budget (≈ 29.3 GB). For them the setup
first copies `train.parquet` and `valid.parquet` to `/tmp` (≈ 35 GB, checked against the originals) and trains from the
copy, so evicted data is re-read from local disk instead of `/kaggle/input`. Look for the `local copy:`
line; train-only recipes print `local copy: not needed` and run exactly as before.
| `setup` | setup only, no training | a few minutes | quick check after changing the environment |

## Steps for each run

1. **Create the notebook** (first time only): kaggle.com → *Create* → *New Notebook*. Delete the example cell.
2. **Session options** (right-hand panel):
   - *Accelerator*: **GPU T4 x2**. The code uses one of the two GPUs.
   - *Internet*: **On**. It is needed for `git clone` and `pip`.
3. **Attach the data**: *Add Input* → *Your Datasets* → **wnn-connectome-data** → *Add*. You don't need its path:
   the script finds the folder that contains `train.parquet` and `valid.parquet`.
4. **Secret**: *Add-ons* → *Secrets* → tick **GITHUB_TOKEN** for this notebook.
5. **Paste the launcher**: the whole of `cloud/kaggle_notebook.py` into the single code cell. The first time only;
   it stays.
6. **Choose the stage and the recipe**: edit the first lines of the cell: `STAGE = "smoke"` (then `"timed"`, `"full"`),
   and `CONFIG = "gru_h128.yaml"`, a file in `training/configs/` (for example `"gru_h128_wmse.yaml"`). `CONFIG` is used
   by `timed` and `full`; `resume` ignores it and continues with the attached run's own config. A wrong name stops
   the run within seconds with the list of available recipes. `REF` stays `"main"` unless you want to run another
   branch or commit. Push the commit you want to train first. (Cells without a `CONFIG` / `CONFIG2` line are older:
   re-paste the cell once.)
   - **Two runs in one session:** also set `CONFIG2 = "<another recipe>.yaml"` (needs *GPU T4 x2*). `CONFIG2 = ""`
     means one run. Both run folders appear in the output.
   - **Resume after a paired session:** one run per resume session. If the attached output holds two runs, set
     `CONFIG` to the recipe of the one to continue.
   - **For `resume` only:** *Add Input* → *Your Work* → this notebook → choose the version that stopped. Its output
     contains `runs/<run>/last.pt`. Attach only one version's output.
7. **Run in the background**: *Save Version* (top right) → **Save & Run All (Commit)** → *Save*. This runs on Kaggle
   with the laptop closed. Don't use the interactive session for long runs.
8. **Status**: the notebook page → *Versions*, or from the Mac:
   `~/.kaggle-cli/bin/kaggle kernels status <user>/<notebook-slug>`. The version's *Logs* tab shows the `[setup]` lines
   while it runs. `<user>` and `<notebook-slug>` are the two parts of the notebook URL,
   `kaggle.com/code/<user>/<notebook-slug>`.
9. **Download the run** to `training/runs/` on the Mac (from the project folder). Replace `<version>` with the version
   number shown under *Versions*:

   ```bash
   rm -rf /tmp/kaggle_out
   ~/.kaggle-cli/bin/kaggle kernels output <user>/<notebook-slug>/<version> -p /tmp/kaggle_out --file-pattern '^(runs/|setup_info\.json$)'
   RUN=$(ls /tmp/kaggle_out/runs) && mv /tmp/kaggle_out/setup_info.json /tmp/kaggle_out/runs/$RUN/ && mv /tmp/kaggle_out/*.log /tmp/kaggle_out/runs/$RUN/kaggle.log && mv /tmp/kaggle_out/runs/$RUN training/runs/
   ```

   The CLI reads `~/.kaggle/access_token` by itself. If `training/runs/$RUN` already exists (for example an earlier
   download of the same run before a resume), move or delete the old copy first. `setup_info.json` (timings, torch
   build, GPU, commit) and the notebook's log (the CLI always downloads it; saved as `kaggle.log`) are moved into the
   run folder. Check the folder name the CLI printed: it should be the run you expect.

   One-time install of the CLI, kept out of the project's `.venv`:
   `/opt/anaconda3/bin/python3.11 -m venv ~/.kaggle-cli && ~/.kaggle-cli/bin/pip install kaggle==2.2.5`
10. **Afterwards, as usual**: `validation.compare --run <new> --baseline <current best>` (Phase C verdict; it also
    gives the full-valid and fold 0 scores), `scripts.build_submission`, `validation.parity`, `validation.bench`, and
    a row in `reports/experiment_log.md`.
    **All-data runs** (`*alldata*`) trained on every sequence with targets, so `validation.compare` refuses
    them: check them with `validation.agreement --run <new> --reference <plusvalid_ep6 run> --control <its seed 43>`
    (prediction agreement vs the two plusvalid_ep6 seeds' own agreement, and the loss / check-up curves), then build,
    parity, bench. The leaderboard is their only judge.

## When something fails

| Message | Fix |
|---|---|
| `urlopen error` / `HTTP Error 401/404` in the cell | Internet off, the secret not ticked, the token expired or lacking read access, or `REF` not pushed |
| `GITHUB_TOKEN is not set` | step 4 |
| `No folder with train.parquet and valid.parquet` | step 3 |
| `could not install a torch ... that runs on this GPU` | set `TORCH = "kaggle"` and start a new version. This keeps Kaggle's own torch, and its version is recorded in `run_info.json` |
| `no CUDA GPU visible` | the accelerator is not set to GPU (step 2) |
| pip warnings about conflicts with other Kaggle packages | harmless: only our packages are used |
| `WARNING: the run reads ... GB but only ... GB fit the cache budget` | the session has less free RAM than the run's data. Training still works, but the part that didn't fit is read slowly. Compare it with the `RAM ...` line at the top of the log |

The token is never printed or written to disk: git gets it through `GIT_ASKPASS`, and it is removed from the
environment before anything else starts. The code is cloned into `/tmp`, so it isn't saved with the output.
