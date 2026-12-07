# Kaggle launcher: paste this whole file into the notebook's only code cell. Steps: cloud/KAGGLE.md.
# It fetches cloud/kaggle_setup.py from the repo and runs it; all logic (clone, install, train) lives there.
STAGE = "smoke"   # smoke -> timed -> full; "resume" continues the run in an attached notebook output; "setup" = no training
REF = "main"      # branch, tag or commit of the repo to run
CONFIG = "gru_h128.yaml"   # recipe in training/configs/ for "timed" and "full" ("resume" uses the attached run's own)
CONFIG2 = ""      # optional second recipe: "timed" / "full" then train CONFIG on GPU 0 and CONFIG2 on GPU 1 at once
TORCH = "auto"    # "auto": the torch pinned in requirements-dev.txt; "kaggle": keep Kaggle's preinstalled torch

import os, subprocess, sys, urllib.request
from kaggle_secrets import UserSecretsClient

REPO = "mpinyera0313-a11y/lob-forecasting-gru"
env = dict(os.environ, GITHUB_TOKEN=UserSecretsClient().get_secret("GITHUB_TOKEN"), PYTHONUNBUFFERED="1")
request = urllib.request.Request(f"https://api.github.com/repos/{REPO}/contents/cloud/kaggle_setup.py?ref={REF}",
                                 headers={"Authorization": f"Bearer {env['GITHUB_TOKEN']}",
                                          "Accept": "application/vnd.github.raw+json"})
with urllib.request.urlopen(request) as response, open("/tmp/kaggle_setup.py", "wb") as script:
    script.write(response.read())
setup = subprocess.Popen([sys.executable, "/tmp/kaggle_setup.py", "--stage", STAGE, "--ref", REF, "--torch", TORCH,
                          "--config", CONFIG, "--config2", CONFIG2],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in setup.stdout:
    print(line, end="", flush=True)
if setup.wait():
    raise RuntimeError(f"stage {STAGE} failed (exit code {setup.returncode}); see the lines above")
