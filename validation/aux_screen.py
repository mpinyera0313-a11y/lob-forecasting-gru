"""Verdict of the aux-target screen, from the runs' validation.compare results.

    python -m validation.aux_screen --dir training/runs/laptop_20261104_aux

Rule, recorded before the runs: a lambda passes only if it beats the same-seed control by at least +0.004 on BOTH
valid-all and the fold 0 holdout, in BOTH seeds, with every interval above 0. Writes reports/eda/aux_targets.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from connectome.data import ROOT

BAR = 0.004
VIEWS = {"valid_all": "valid all", "holdout_fold0": "holdout"}
SECONDARY = {"valid_scored": "valid scored"}


def run_of(directory: Path, name: str) -> Path:
    found = sorted(directory.glob(f"runs/{name}_2*"))
    if not found:
        raise SystemExit(f"no finished run {name} in {directory}")
    return found[-1]


def screen(runs: Path, run_prefix: str, controls: Path, control_prefix: str, out: str) -> list[str]:
    """Apply the rule to <run_prefix>_{l010,l030}_s{42,43} in runs/ against <control_prefix>_s{seed} in controls/.

    Each run directory must hold validation.compare's compare_vs_<control>.json. Writes reports/eda/<out>.json and
    returns the lambdas that pass. Shared with validation.delta_screen.
    """
    table, verdicts = {}, {}
    for lam in ("l010", "l030"):
        passed = True
        for seed in (42, 43):
            run = run_of(runs, f"{run_prefix}_{lam}_s{seed}")
            control = run_of(controls, f"{control_prefix}_s{seed}")
            compare = json.loads((run / f"compare_vs_{control.name}.json").read_text())
            row = {}
            for view in {**VIEWS, **SECONDARY}:
                gap = compare["views"][view]
                row[view] = {"gain": gap["diff"], "ci95": gap["ci95"], "run": gap["run"]["weighted_pearson"],
                             "control": gap["baseline"]["weighted_pearson"]}
                if view in VIEWS:
                    passed &= gap["diff"] >= BAR and gap["ci95"][0] > 0
            table[f"{lam}_s{seed}"] = row
            print(lam, seed, {v: (round(g["gain"], 4), *(round(c, 4) for c in g["ci95"])) for v, g in row.items()})
        verdicts[lam] = passed
    best = [lam for lam, ok in verdicts.items() if ok]
    print("verdict:", {k: "PASS" if v else "FAIL" for k, v in verdicts.items()}, "->",
          "worth a full-scale run" if best else "drop it")
    (ROOT / "reports" / "eda" / f"{out}.json").write_text(json.dumps(
        {"rule": f"gain >= {BAR} on valid-all and holdout, both seeds, intervals above 0", "table": table,
         "verdicts": verdicts, "passes": best}, indent=1) + "\n")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", required=True)
    args = parser.parse_args()
    directory = Path(args.dir)
    screen(directory, "gru_small_aux", directory, "gru_small_aux_ctrl", "aux_targets")

if __name__ == "__main__":
    main()
