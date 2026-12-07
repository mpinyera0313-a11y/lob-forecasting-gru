"""Set up a Kaggle notebook session and run one training stage.

    python kaggle_setup.py --stage smoke|timed|full|resume|setup [--ref main] [--torch auto|kaggle]

Started by the notebook cell in cloud/kaggle_notebook.py, which fetches this file from GitHub and runs it with
GITHUB_TOKEN in the environment. Checklist for the manual steps: cloud/KAGGLE.md. Every step is timed, because the
GPU quota counts the whole session:
  memory  print total / available RAM and free disk in /kaggle/working and /tmp (every session)
  clone   clone the repo into /tmp (not /kaggle/working, so the code is not saved as output). The token
          reaches git through GIT_ASKPASS, so it never appears in a command line, a file or the output, and it is
          removed from the environment before anything else runs
  data    find the attached dataset: the folder under /kaggle/input with train.parquet and valid.parquet
  torch   keep Kaggle's torch if it is the version pinned in requirements-dev.txt, else install that version from
          the PyTorch index for a CUDA the driver supports; then prove it runs on the GPU (a GRU forward/backward)
  deps    pip install -r requirements-dev.txt (torch already satisfies its pin, so Kaggle's CUDA setup is untouched)
  copy    (timed / full / resume, only when the runs read more than the warm-up budget, e.g. train + valid runs)
          copy train.parquet and valid.parquet to the local disk (/tmp) and train from the copy: whatever falls out
          of the page cache is then re-read from local disk, not from /kaggle/input. Same bytes, same results
  warm    (timed / full / resume) read the run's parquet bytes once, sequentially, so the page cache holds them
          and training never waits for /kaggle/input (cloud/warm_cache.py; prints MB/s and cold vs warm reads)
  stage   run training.train with CONNECTOME_DATA_DIR set, runs in /kaggle/working/runs, one GPU only
  check   read run_info.json: environment "kaggle", a CUDA device, and the cloned commit
A summary goes to /kaggle/working/setup_info.json.

Stages:
  setup   the steps above without training (quick environment check)
  smoke   training/configs/smoke.yaml on the GPU, about a minute: does the pipeline work here?
  timed   the chosen config (--config, default gru_h128.yaml) for 60 steps with two check-ups; prints s/step,
          s/check-up, the data-reading share and the projected time of the full run and session
  full    the chosen config with --stop-after-hours (default: 11 h minus setup and warm-up)
          With --config2 (notebook CONFIG2), timed and full train both recipes at once, one per GPU, as two
          independent processes after one shared warm-up; log lines are prefixed [A <name>] / [B <name>]
  resume  continue the run in an attached notebook output (a folder with last.pt), same time limit. One run per
          session: if the output holds two runs (a paired session), CONFIG picks which one

Local rehearsal without Kaggle: --repo-url <git repo> --input-root <dir> --working <dir> --torch current --allow-cpu
Options the notebook doesn't pass have defaults here, so the notebook cell never needs re-pasting.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import median

REPO_URL = "https://github.com/mpinyera0313-a11y/lob-forecasting-gru.git"
TORCH_INDEXES = [("cu130", (13, 0)), ("cu128", (12, 8)), ("cu126", (12, 6))]   # PyTorch wheel indexes, newest first
SESSION_HOURS = 11.0                     # Kaggle stops a session at 12 h; keep about an hour for eval, export, saving
TIMED_STEPS, TIMED_EVAL_EVERY = 60, 30      # two check-ups: the first is slow once, the second is typical
WARM_STAGES = ("timed", "full", "resume")
WARM_RESERVE_GB = 3.0                    # RAM left per training process when sizing the cache warm-up
COPY_DIR = "/tmp/connectome_data"        # local copy of the data when the runs' bytes exceed the warm-up budget
COPY_FILES = ("train.parquet", "valid.parquet")
COPY_MARGIN_GB = 10.0                    # disk space left free next to the copy

TORCH_CHECK = r"""
import json, torch
info = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
if torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability(0)
    info.update(gpu=torch.cuda.get_device_name(0), visible_gpus=torch.cuda.device_count(),
                capability=f"sm_{major}{minor}", arch_list=torch.cuda.get_arch_list(),
                cudnn=torch.backends.cudnn.version())
    gru = torch.nn.GRU(112, 128, 2, batch_first=True).cuda()
    out, _ = gru(torch.randn(8, 200, 112, device="cuda"))
    out.square().mean().backward()
    torch.cuda.synchronize()
    info["gru_runs"] = bool(torch.isfinite(out).all())
print("RESULT " + json.dumps(info))
"""
PLAN = r"""
import json, sys, yaml
from training.train import select_sequences, total_steps
cfg = yaml.safe_load(open(sys.argv[1]))
f, idx, *_ = select_sequences(cfg)
n, every = total_steps(idx, cfg["train"], cfg["seed"]), cfg["train"]["eval_every"]
print("RESULT " + json.dumps({"steps": n, "checkups": n // every + (1 if n % every else 0)}))
"""
VERIFY_COPY = r"""
import json, random, sys
from pathlib import Path
import pyarrow.parquet as pq
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
checks = {}
for name in sys.argv[3:]:
    a, b = src / name, dst / name
    ma, mb = pq.ParquetFile(a).metadata, pq.ParquetFile(b).metadata
    ok = a.stat().st_size == b.stat().st_size and ma.num_row_groups == mb.num_row_groups and ma.equals(mb)
    tail = ma.serialized_size + 8                       # the footer, then 5 random 16 MB blocks, byte for byte
    spans = [(a.stat().st_size - tail, tail)] + [(random.Random(k).randrange(0, a.stat().st_size - (16 << 20)), 16 << 20)
                                                 for k in range(5)]
    with open(a, "rb") as fa, open(b, "rb") as fb:
        for start, n in spans:
            fa.seek(start); fb.seek(start)
            ok = ok and fa.read(n) == fb.read(n)
    checks[name] = bool(ok)
print("RESULT " + json.dumps(checks))
"""
READ_SPEED = r"""
import json, sys, time, yaml
from training.train import select_sequences, iter_batches, epoch_rng
cfg = yaml.safe_load(open(sys.argv[1]))
f, idx, *_ = select_sequences(cfg)
start, n = time.time(), 0
for _ in iter_batches(f, idx, cfg["train"], epoch_rng(cfg["seed"], 1)):   # epoch 1: not in the page cache yet
    n += 1
    if n == 40:
        break
print("RESULT " + json.dumps({"seconds_per_batch": (time.time() - start) / n, "batches": n}))
"""

timings: dict[str, float] = {}
info: dict = {}


@contextmanager
def timed(name: str):
    print(f"[setup] {name} ...", flush=True)
    start = time.time()
    yield
    timings[name] = round(time.time() - start, 1)
    print(f"[setup] {name} done in {timings[name]:.1f} s", flush=True)


def python_result(code: str, cwd: Path | None = None, env: dict | None = None, args: list[str] = ()) -> dict:
    """Run a Python snippet in a fresh interpreter (so it sees freshly installed packages) and parse its RESULT line."""
    out = subprocess.run([sys.executable, "-c", code, *args], cwd=cwd, env=env, capture_output=True, text=True)
    lines = [line for line in out.stdout.splitlines() if line.startswith("RESULT ")]
    if out.returncode or not lines:
        raise RuntimeError(f"snippet failed (exit {out.returncode}):\n{out.stdout[-2000:]}{out.stderr[-3000:]}")
    return json.loads(lines[-1][len("RESULT "):])


def pip(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--progress-bar", "off", *args], check=True)


def clone(url: str, ref: str, dest: Path) -> str:
    token = os.environ.pop("GITHUB_TOKEN", None)          # nothing started after this point can see it
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    askpass_dir = None
    if url.startswith("https://"):
        if not token:
            raise SystemExit("GITHUB_TOKEN is not set: tick the GITHUB_TOKEN secret (Add-ons -> Secrets) and rerun")
        askpass_dir = Path(tempfile.mkdtemp())
        askpass = askpass_dir / "askpass.sh"            # prints the token from the environment; holds no secret itself
        askpass.write_text('#!/bin/sh\nprintf "%s" "$GITHUB_TOKEN"\n')
        askpass.chmod(0o700)
        env.update(GIT_ASKPASS=str(askpass), GITHUB_TOKEN=token)
        auth_url = url.replace("https://", "https://x-access-token@", 1)
    else:
        auth_url = url                                  # local rehearsal: a path to a git repository
    if dest.exists():
        shutil.rmtree(dest)
    try:
        subprocess.run(["git", "clone", "--quiet", auth_url, str(dest)], env=env, check=True)
    except subprocess.CalledProcessError:
        raise SystemExit("git clone failed: is Internet on (Settings -> Internet), and does the token have read "
                         "access to this repository?") from None
    finally:
        if askpass_dir:
            shutil.rmtree(askpass_dir)
    git = ["git", "-C", str(dest)]
    subprocess.run(git + ["remote", "set-url", "origin", url], check=True)
    subprocess.run(git + ["checkout", "--quiet", ref], check=True)
    commit = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    subject = subprocess.run(git + ["log", "-1", "--format=%s"], capture_output=True, text=True).stdout.strip()
    print(f"[setup] repo at {ref} = commit {commit} ({subject})")
    return commit


def find_data(root: Path) -> Path:
    found = sorted({p.parent for p in root.rglob("train.parquet") if (p.parent / "valid.parquet").exists()})
    if not found:
        raise SystemExit(f"No folder with train.parquet and valid.parquet under {root}. Attach the dataset: "
                         "Add Input -> Your Datasets -> wnn-connectome-data, then rerun.")
    preferred = [p for p in found if "wnn-connectome-data" in str(p)]
    data = (preferred or found)[0]
    if len(found) > 1:
        print(f"[setup] several data folders found, using {data}: {[str(p) for p in found]}")
    files = {p.name: round(p.stat().st_size / 1e9, 2) for p in sorted(data.glob("*.parquet"))}
    print(f"[setup] data: {data}  files (GB): {files}")
    info["data"] = {"dir": str(data), "files_gb": files}
    return data


def driver_cuda() -> tuple[int, int] | None:
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return None
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    print(f"[setup] GPUs: {gpus or 'none'}")
    info["nvidia_smi"] = {"gpus": gpus.splitlines(), "driver_cuda": match.group(0) if match else None}
    return (int(match.group(1)), int(match.group(2))) if match else None


def setup_torch(repo: Path, mode: str, allow_cpu: bool, gpu_env: dict) -> dict:
    pinned = re.search(r"^torch==([\w.]+)", (repo / "requirements-dev.txt").read_text(), re.M).group(1)

    def check() -> dict:
        result = python_result(TORCH_CHECK, env=gpu_env)
        result["works_on_gpu"] = bool(result.get("gru_runs"))
        print(f"[setup] torch {result['torch']} (CUDA build {result['cuda_build']}): "
              + (f"{result['gpu']} {result['capability']}, runs a GRU: {result['works_on_gpu']}"
                 + ("" if result["capability"] in result["arch_list"] else "  WARNING: GPU arch not in build")
                 if result["cuda_available"] else "no CUDA GPU visible"))
        return result

    def acceptable(result: dict) -> bool:
        return result["works_on_gpu"] or allow_cpu

    cuda = driver_cuda()
    current = check()
    if mode in ("current", "kaggle"):
        if not acceptable(current):
            raise SystemExit("this torch does not run on the GPU: is the accelerator set to GPU T4 x2?")
        if current["torch"].split("+")[0] != pinned:
            print(f"[setup] WARNING: using torch {current['torch']}, not the pinned {pinned} (recorded in run_info)")
        return current
    if current["torch"].split("+")[0] == pinned and acceptable(current):
        print(f"[setup] Kaggle's torch is the pinned {pinned}: keeping it")
        return current
    for tag, needs in TORCH_INDEXES:
        if cuda is None or cuda < needs:
            continue
        print(f"[setup] installing torch=={pinned} from the PyTorch {tag} index (driver supports CUDA "
              f"{cuda[0]}.{cuda[1]})", flush=True)
        try:
            pip(f"torch=={pinned}", "--index-url", f"https://download.pytorch.org/whl/{tag}")
        except subprocess.CalledProcessError:
            print(f"[setup] no torch {pinned} wheel for {tag}, trying the next one")
            continue
        result = check()
        if result["works_on_gpu"]:
            return result
    raise SystemExit(f"could not install a torch {pinned} that runs on this GPU (driver CUDA {cuda}). Set "
                     "TORCH = \"kaggle\" in the notebook to keep Kaggle's own torch, and start a new session.")


def memory_gb() -> tuple[float, float | None]:
    """(total, available) RAM in GB. Linux: /proc/meminfo; macOS (local rehearsal): sysctl and vm_stat."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in meminfo.read_text().splitlines()}
        return values["MemTotal"] / 1e9, values.get("MemAvailable", 0) / 1e9
    total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout or 0)
    stat = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", stat).group(1)) if "page size" in stat else 4096
    pages = sum(int(n) for k, n in re.findall(r"Pages (free|inactive|speculative):\s+(\d+)", stat))
    return total / 1e9, pages * page / 1e9 if stat else None


def report_resources(working: Path) -> None:
    total, available = memory_gb()
    disks = {str(d): round(shutil.disk_usage(d).free / 1e9, 1) for d in (working, Path("/tmp"))}
    info["resources"] = {"ram_total_gb": round(total, 1), "ram_available_gb": available and round(available, 1),
                         "disk_free_gb": disks}
    print(f"[setup] RAM {total:.1f} GB total, {available or float('nan'):.1f} GB available; disk free (GB): {disks}")


def warm_cache(repo: Path, env: dict, configs: list[Path], reserve_gb: float) -> dict:
    """Run cloud/warm_cache.py for the union of these configs' data, with a budget of available RAM minus a reserve
    per training process; print its report."""
    _, available = memory_gb()
    budget = max(0.0, (available or 0.0) - reserve_gb * len(configs))
    config_args = [a for c in configs for a in ("--config", str(c))]
    out = subprocess.run([sys.executable, "-m", "cloud.warm_cache", *config_args, "--budget-gb", f"{budget:.2f}"],
                         cwd=repo, env=env, capture_output=True, text=True)
    for line in out.stdout.splitlines():
        if not line.startswith("RESULT "):
            print(f"[setup]   {line}")
    if out.returncode:
        raise RuntimeError(f"cache warm-up failed (exit {out.returncode}):\n{out.stderr[-3000:]}")
    result = json.loads(next(l for l in out.stdout.splitlines() if l.startswith("RESULT "))[len("RESULT "):])
    print(f"[setup] warm-up: read {result['read_gb']:.1f} GB in {result['seconds']:.0f} s = {result['mb_per_s']:.0f} MB/s "
          f"(run needs {result['needed_gb']:.1f} GB, budget {result['budget_gb']:.1f} GB"
          + (")" if result["complete"] else ", INCOMPLETE: the rest will be read cold)"))
    print(f"[setup] random reads after warm-up: {result['warm_ms_per_sequence']} ms per warmed sequence, "
          f"{result['cold_ms_per_sequence']} ms per cold one")
    return result


def local_copy(repo: Path, env: dict, data: Path, configs: list[Path], reserve_gb: float, mode: str, dest: Path) -> dict:
    """Copy the data to the local disk if the runs read more than the warm-up budget; return what was done.

    The page cache then still serves most reads, and what falls out of it is re-read from local disk instead of
    /kaggle/input (6-35 MB/s random). Runs that fit the budget (every train-only recipe, 24.3 GB) skip this step and
    run exactly as before. The copy is checked (sizes, parquet metadata, footer and sampled blocks byte for byte).
    """
    _, available = memory_gb()
    budget = max(0.0, (available or 0.0) - reserve_gb * len(configs))
    config_args = [a for c in configs for a in ("--config", str(c))]
    out = subprocess.run([sys.executable, "-m", "cloud.warm_cache", *config_args, "--plan-only"],
                         cwd=repo, env=env, capture_output=True, text=True, check=True)
    needed = json.loads(next(l for l in out.stdout.splitlines() if l.startswith("RESULT "))[len("RESULT "):])["needed_gb"]
    size = sum((data / f).stat().st_size for f in COPY_FILES) / 1e9
    free = shutil.disk_usage(dest.parent).free / 1e9
    result = {"mode": mode, "needed_gb": needed, "budget_gb": round(budget, 2), "files_gb": round(size, 2),
              "disk_free_gb": round(free, 1), "copied": False}
    if mode == "off" or (mode == "auto" and needed <= budget):
        print(f"[setup] local copy: not needed (runs read {needed:.1f} GB, warm-up budget {budget:.1f} GB)")
        return result
    if free < size + COPY_MARGIN_GB:
        print(f"[setup] WARNING local copy skipped: {free:.0f} GB free on {dest.parent}, the copy needs {size:.1f} GB "
              f"+ {COPY_MARGIN_GB:.0f} GB margin; training reads /kaggle/input as before")
        return result
    print(f"[setup] local copy: runs read {needed:.1f} GB, warm-up budget {budget:.1f} GB -> copying "
          f"{', '.join(COPY_FILES)} ({size:.1f} GB) to {dest}", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for name in COPY_FILES:
        shutil.copyfile(data / name, dest / name)
    seconds = time.time() - start
    checks = python_result(VERIFY_COPY, cwd=repo, env=env, args=[str(data), str(dest), *COPY_FILES])
    if not all(checks.values()):
        raise RuntimeError(f"local copy differs from the original: {checks}")
    result.update(copied=True, dir=str(dest), seconds=round(seconds, 1), mb_per_s=round(size * 1e3 / max(seconds, 1e-9), 1),
                  verified=checks)
    print(f"[setup] local copy: {size:.1f} GB in {seconds:.0f} s = {result['mb_per_s']:.0f} MB/s, verified; "
          f"training reads {dest}")
    return result


def write_config(repo: Path, base: str, working: Path, name: str, device: str, **train) -> Path:
    import yaml                                         # PyYAML is in Kaggle's image and in requirements-dev.txt
    cfg = yaml.safe_load((repo / "training" / "configs" / base).read_text())
    cfg["name"], cfg["device"] = name, device
    cfg["train"].update(train)
    path = working / "configs" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# generated by cloud/kaggle_setup.py from training/configs/{base}\n" + yaml.safe_dump(cfg, sort_keys=False))
    return path


def find_resumable(root: Path, prefer: str | None) -> Path:
    """The run folder (with last.pt) in the attached output; with several (a paired session), the one named `prefer`."""
    import yaml
    found = sorted(p.parent for p in root.rglob("last.pt") if (p.parent / "config.yaml").exists())
    if not found:
        raise SystemExit(f"No run folder with last.pt under {root}. Attach the previous version's output: Add Input "
                         "-> Your Work -> this notebook -> pick the version, then rerun.")
    if len(found) > 1:
        named = [p for p in found if yaml.safe_load((p / "config.yaml").read_text())["name"] == prefer]
        if len(named) != 1:
            raise SystemExit(f"Several runs to resume: {[p.name for p in found]}. Set CONFIG to the recipe of the "
                             "one to continue (one run per resume session), or attach only one version's output.")
        found = named
    return found[0]


def train_jobs(repo: Path, env: dict, jobs: list[dict]) -> list[float]:
    """Run training.train for each job, all at once, each on its own GPU; returns the wall time of each.

    One job: the process writes straight to this log. Several: independent processes whose lines are prefixed with
    the job's label; if one fails, the others still finish, then the stage fails.
    """
    if len(jobs) == 1:
        print("[setup] $ python -m training.train " + " ".join(jobs[0]["args"]), flush=True)
        start = time.time()
        subprocess.run([sys.executable, "-m", "training.train", *jobs[0]["args"]], cwd=repo, env=env, check=True)
        return [time.time() - start]
    lock, procs, readers = threading.Lock(), [], []

    def relay(proc: subprocess.Popen, prefix: str) -> None:
        for line in proc.stdout:
            with lock:
                print(prefix + line, end="", flush=True)

    for job in jobs:
        print(f"[setup] [{job['label']}] $ python -m training.train {' '.join(job['args'])}  (GPU {job['gpu']})",
              flush=True)
        proc = subprocess.Popen([sys.executable, "-m", "training.train", *job["args"]], cwd=repo,
                                env=dict(env, CUDA_VISIBLE_DEVICES=job["gpu"]), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        readers.append(threading.Thread(target=relay, args=(proc, f"[{job['label']}] "), daemon=True))
        readers[-1].start()
        procs.append((proc, time.time()))
    walls, failed = [], []
    for (proc, start), reader, job in zip(procs, readers, jobs):
        code = proc.wait()
        walls.append(time.time() - start)
        reader.join()
        if code:
            failed.append(f"{job['label']} (exit {code})")
    if failed:
        raise SystemExit(f"training failed: {', '.join(failed)}; see the lines with that prefix")
    return walls


def summarize_run(run_dir: Path, prefix: str) -> dict:
    """s/step between check-ups and check-up times from metrics.jsonl (the first check-up is slow once)."""
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    segments = [((b["elapsed"] - a["elapsed"] - b["eval_seconds"]) / (b["step"] - a["step"]))
                for a, b in zip(rows, rows[1:]) if b["step"] > a["step"]]
    summary = {"checkups": len(rows), "first_checkup_seconds": rows[0]["eval_seconds"],
               "median_checkup_seconds": median(r["eval_seconds"] for r in rows[1:]) if len(rows) > 1 else None,
               "median_seconds_per_step": median(segments) if segments else None,
               "last_valid_all": rows[-1]["all_weighted_pearson"]}
    print(f"[setup] {prefix}speed: {summary['median_seconds_per_step'] or float('nan'):.3f} s/step (median between "
          f"check-ups), check-ups {summary['first_checkup_seconds']:.0f} s the first, then "
          f"{summary['median_checkup_seconds'] or float('nan'):.0f} s (median); last check-up all-rows WP "
          f"{summary['last_valid_all']:.4f}")
    return summary


def cache_check(repo: Path, env: dict, configs: list[Path]) -> dict:
    """After training: random decoded reads of the runs' data vs cold holdout reads. Did the cache stay warm?"""
    config_args = [a for c in configs for a in ("--config", str(c))]
    out = subprocess.run([sys.executable, "-m", "cloud.warm_cache", *config_args, "--check-only"], cwd=repo, env=env,
                         capture_output=True, text=True)
    lines = [line for line in out.stdout.splitlines() if line.startswith("RESULT ")]
    if out.returncode or not lines:
        print(f"[setup] cache check failed (exit {out.returncode}): {out.stderr[-500:]}")
        return {}
    result = json.loads(lines[-1][len("RESULT "):])
    warm, cold = result["warm_ms_per_sequence"], result["cold_ms_per_sequence"]
    if warm is None or not cold:
        verdict = "no samples"
    elif cold < 100:
        verdict = "can't tell here: cold reads are fast on this machine"
    else:
        verdict = "still warm" if warm < cold / 4 else "NOT warm any more (reads cost about as much as cold ones)"
    print(f"[setup] cache after training: {warm} ms per sequence of the runs' data vs {cold} ms cold -> {verdict}")
    return result


def check_run(run_dir: Path, commit: str, allow_cpu: bool, on_kaggle: bool, prefix: str = "") -> dict:
    run = json.loads((run_dir / "run_info.json").read_text())
    summary = {k: run.get(k) for k in ("run", "environment", "device", "device_name", "git_commit", "torch",
                                       "finished", "steps", "best_step", "best_eval")}
    problems = []
    if on_kaggle and run["environment"] != "kaggle":
        problems.append(f"environment is {run['environment']!r}, expected 'kaggle'")
    if not allow_cpu and not run["device"].startswith("cuda"):
        problems.append(f"device is {run['device']!r}, expected cuda")
    if run["sessions"][-1]["git_commit"] != commit:
        problems.append(f"last session ran on commit {run['sessions'][-1]['git_commit']}, expected {commit}")
    print(f"[setup] {prefix}run_info: {json.dumps(summary)}")
    if problems:
        raise SystemExit(f"{prefix}run_info.json check failed: " + "; ".join(problems))
    return summary


def report_timing(repo: Path, run_dir: Path, wall: float, env: dict, config: Path, prefix: str = "") -> dict:
    """Project the full run of `config` from the timed run's two check-ups.

    The first check-up is slow once (GPU warm-up; B2: 163 s, then ~11 s each), so it counts once and the second
    check-up's time counts for all the others. Steps are timed between the two check-ups, after the warm-up steps.
    """
    first, second = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()][-2:]
    early = (first["elapsed"] - first["eval_seconds"]) / first["step"]
    steady = (second["elapsed"] - first["elapsed"] - second["eval_seconds"]) / (second["step"] - first["step"])
    reading = python_result(READ_SPEED, cwd=repo, env=env, args=[str(config)])["seconds_per_batch"]
    plan = python_result(PLAN, cwd=repo, env=env, args=[str(config)])
    startup = wall - second["elapsed"]                  # process start, data stats, export
    checkups = first["eval_seconds"] + (plan["checkups"] - 1) * second["eval_seconds"]
    run_hours = (plan["steps"] * steady + checkups + startup) / 3600
    setup = info["setup_seconds"]
    warm = info.get("warm", {}).get("seconds", 0.0) + info.get("copy", {}).get("seconds", 0.0)   # warm-up + local copy
    session_hours = run_hours + (setup + warm) / 3600
    result = {"seconds_per_step": round(steady, 3), "seconds_per_step_first_steps": round(early, 3),
              "first_checkup_seconds": first["eval_seconds"], "checkup_seconds": second["eval_seconds"],
              "data_reading_seconds_per_step": round(reading, 3),
              "data_reading_share": round(reading / steady, 3), "startup_seconds": round(startup, 1),
              "full_run": {**plan, "projected_training_hours": round(run_hours, 2),
                           "projected_session_hours": round(session_hours, 2),
                           "setup_seconds": round(setup, 1), "warm_up_seconds": round(warm, 1),
                           "fits_one_session": session_hours < SESSION_HOURS}}
    print(f"[setup] {prefix}timing: {steady:.3f} s/step (first {first['step']} steps: {early:.3f}); data reading"
          f"{' after warm-up' if warm else ''}, measured separately: {reading:.3f} s/step; check-ups: "
          f"{first['eval_seconds']:.0f} s the first, then {second['eval_seconds']:.0f} s")
    print(f"[setup] {prefix}projected full {config.name}: {plan['steps']} steps x {steady:.3f} s + check-ups "
          f"{first['eval_seconds']:.0f} s + {plan['checkups'] - 1} x {second['eval_seconds']:.0f} s + {startup:.0f} s "
          f"startup = {run_hours:.2f} h of training")
    print(f"[setup] {prefix}projected full session: setup {setup:.0f} s + warm-up {warm:.0f} s + training = "
          f"{session_hours:.2f} h -> " + ("fits in one session" if session_hours < SESSION_HOURS
                                         else f"needs a resume (more than {SESSION_HOURS:.0f} h)"))
    return result


def choose_config(repo: Path, name: str) -> Path:
    """training/configs/<name> at the cloned commit; stops if it is missing or two configs share a `name:`."""
    import yaml
    configs = repo / "training" / "configs"
    path = configs / name
    if not path.is_file():
        raise SystemExit(f"CONFIG {name!r} not found in training/configs at this REF. Available: "
                         f"{sorted(p.name for p in configs.glob('*.yaml'))}")
    names: dict[str, list[str]] = {}
    for p in sorted(configs.glob("*.yaml")):
        names.setdefault(yaml.safe_load(p.read_text())["name"], []).append(p.name)
    clashes = {n: files for n, files in names.items() if len(files) > 1}
    if clashes:
        raise SystemExit(f"configs share a name: field, so their run folders could collide: {clashes}")
    print(f"[setup] config: {name} (name: {yaml.safe_load(path.read_text())['name']})")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["setup", "smoke", "timed", "full", "resume"])
    parser.add_argument("--ref", default="main", help="branch, tag or commit to run [%(default)s]")
    parser.add_argument("--config", default="gru_h128.yaml",
                        help="file in training/configs for timed / full (resume uses the run's own) [%(default)s]")
    parser.add_argument("--config2", default="",
                        help="second recipe for timed / full, trained at the same time on GPU 1 ['' = one run]")
    parser.add_argument("--torch", default="auto", choices=["auto", "kaggle", "current"],
                        help="auto: pinned torch; kaggle: Kaggle's preinstalled torch; current: no pip at all")
    parser.add_argument("--hours", type=float, help="--stop-after-hours for full/resume [11 h minus setup time]")
    parser.add_argument("--repo-url", default=REPO_URL)
    parser.add_argument("--repo-dir", default="/tmp/lob-forecasting-gru")
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument("--working", default="/kaggle/working")
    parser.add_argument("--allow-cpu", action="store_true", help="local rehearsal: accept a machine without CUDA")
    parser.add_argument("--device", help="device of generated configs [cuda; auto with --allow-cpu]")
    parser.add_argument("--warm", default="auto", choices=["auto", "on", "off"],
                        help=f"cache warm-up before training; auto = on for {', '.join(WARM_STAGES)}")
    parser.add_argument("--warm-reserve-gb", type=float, default=WARM_RESERVE_GB,
                        help="RAM kept free for training when sizing the warm-up [%(default)s]")
    parser.add_argument("--local-copy", default="auto", choices=["auto", "on", "off"],
                        help="copy the data to local disk first (with the warm-up); auto = only if the runs read more "
                             "than the warm-up budget")
    parser.add_argument("--copy-dir", default=COPY_DIR, help="where the local copy goes [%(default)s]")
    args = parser.parse_args()
    started = time.time()
    repo, working, input_root = Path(args.repo_dir), Path(args.working), Path(args.input_root)
    runs = working / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    on_kaggle = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/working").is_dir()
    info.update(stage=args.stage, ref=args.ref, config=args.config, kaggle_run_type=os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
                config2=args.config2, python=sys.version.split()[0], timings=timings)
    print(f"[setup] stage {args.stage}, ref {args.ref}, Kaggle run type {info['kaggle_run_type']}")
    report_resources(working)
    try:
        with timed("clone"):
            info["commit"] = clone(args.repo_url, args.ref, repo)
        paired = bool(args.config2) and args.stage in ("timed", "full")
        if args.stage in ("timed", "full"):                # fail before the slow steps if CONFIG is wrong
            chosen = [choose_config(repo, c) for c in ([args.config, args.config2] if paired else [args.config])]
            if paired and chosen[0].name == chosen[1].name:
                raise SystemExit("CONFIG and CONFIG2 are the same recipe: set two different files (or CONFIG2 = \"\")")
        elif args.stage == "resume":
            print(f"[setup] config: the attached run's own config.yaml (if the output holds two runs, the one of "
                  f"CONFIG = {args.config!r})")
        if args.config2 and not paired:
            print(f"[setup] CONFIG2 = {args.config2!r} is only used by timed and full: one run in this stage")
        with timed("data"):
            data = find_data(input_root)
        env = dict(os.environ, CONNECTOME_DATA_DIR=str(data), CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1")
        with timed("torch"):
            info["torch"] = setup_torch(repo, args.torch, args.allow_cpu, env)
        if paired and not args.allow_cpu:
            second = python_result(TORCH_CHECK, env=dict(env, CUDA_VISIBLE_DEVICES="1"))
            print(f"[setup] second GPU: {second.get('gpu', 'none')} {second.get('capability', '')}, runs a GRU: "
                  f"{bool(second.get('gru_runs'))}")
            if not second.get("gru_runs"):
                raise SystemExit("CONFIG2 needs a second GPU: set the accelerator to GPU T4 x2 (or CONFIG2 = \"\")")
        if args.torch != "current":
            with timed("deps"):
                pip("-r", str(repo / "requirements-dev.txt"))
        info["setup_seconds"] = round(time.time() - started, 1)
        print(f"[setup] setup finished after {info['setup_seconds']:.0f} s")
        if args.stage == "setup":
            return
        import yaml
        device = args.device or ("auto" if args.allow_cpu else "cuda")
        jobs = []                                       # one per training process: label, config, args, GPU
        if args.stage == "smoke":
            config = write_config(repo, "smoke.yaml", working, "smoke_kaggle", device)
            jobs.append({"config": config, "args": ["--config", str(config), "--runs-dir", str(runs)]})
        elif args.stage in ("timed", "full"):
            for base in chosen:
                name = yaml.safe_load(base.read_text())["name"]
                config = base if args.stage == "full" else write_config(
                    repo, base.name, working, name + "_timed", device, max_steps=TIMED_STEPS,
                    eval_every=TIMED_EVAL_EVERY, log_every=10)
                jobs.append({"base": base, "config": config, "args": ["--config", str(config), "--runs-dir", str(runs)]})
        else:
            recipe = repo / "training" / "configs" / args.config
            source = find_resumable(input_root, yaml.safe_load(recipe.read_text())["name"] if recipe.is_file() else None)
            target = runs / source.name
            shutil.copytree(source, target)
            print(f"[setup] resuming {source} (copied to {target})")
            jobs.append({"config": target / "config.yaml", "args": ["--resume", str(target)], "run_dir": target})
        for k, job in enumerate(jobs):
            job["gpu"] = str(k)
            job["name"] = yaml.safe_load(Path(job["config"]).read_text())["name"]
            job["label"] = f"{'AB'[k]} {job['name']}"
        prefix = (lambda job: f"[{job['label']}] ") if len(jobs) > 1 else (lambda job: "")
        warm = args.warm == "on" or (args.warm == "auto" and args.stage in WARM_STAGES)
        if warm:
            with timed("local copy"):
                info["copy"] = local_copy(repo, env, data, [j["config"] for j in jobs], args.warm_reserve_gb,
                                          args.local_copy, Path(args.copy_dir))
            if info["copy"]["copied"]:
                env["CONNECTOME_DATA_DIR"] = info["copy"]["dir"]
            with timed("warm cache"):
                info["warm"] = warm_cache(repo, env, [j["config"] for j in jobs], args.warm_reserve_gb)
        hours = None
        if args.stage in ("full", "resume"):          # one limit for all runs; it counts setup and warm-up too
            hours = args.hours if args.hours is not None else round(SESSION_HOURS - (time.time() - started) / 3600, 2)
            for job in jobs:
                job["args"] += ["--stop-after-hours", str(hours)]
        before = set(runs.iterdir())
        with timed(f"stage {args.stage}"):
            walls = train_jobs(repo, env, jobs)
        new = set(runs.iterdir()) - before
        info.update(stop_after_hours=hours, runs=[])
        for job, wall in zip(jobs, walls):
            run_dir = job.get("run_dir") or next(d for d in new if re.fullmatch(re.escape(job["name"]) + r"_\d{8}_\d{6}", d.name))
            record = {"label": job["label"], "config": str(job["config"]), "gpu": job["gpu"], "run_dir": str(run_dir),
                      "run_info": check_run(run_dir, info["commit"], args.allow_cpu, on_kaggle, prefix(job)),
                      "summary": summarize_run(run_dir, prefix(job))}
            if args.stage == "timed":
                with timed(f"timing report {job['name']}"):
                    record["timing"] = report_timing(repo, run_dir, wall, env, job["base"], prefix(job))
            info["runs"].append(record)
            if not record["run_info"]["finished"]:
                print(f"[setup] {prefix(job)}run not finished: attach this version's output as input to a new version "
                      f"(Add Input -> Your Work) and run STAGE = \"resume\" with CONFIG = this recipe")
        info.update(run_dir=info["runs"][0]["run_dir"], run_info=info["runs"][0]["run_info"])
        if warm:
            info["cache_after_training"] = cache_check(repo, env, [j["config"] for j in jobs])
    finally:
        info["total_seconds"] = round(time.time() - started, 1)
        (working / "setup_info.json").write_text(json.dumps(info, indent=1))
        print(f"[setup] timings (s): {json.dumps(timings)}  total {info['total_seconds']:.0f} s; "
              f"summary in {working / 'setup_info.json'}")


if __name__ == "__main__":
    main()
