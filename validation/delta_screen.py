"""Verdict of the prediction-delay screen, from the runs' validation.compare results.

    python -m validation.delta_screen --dir training/runs/laptop_20261110_delta

Runs gru_small_delta_{l010,l030}_s{42,43} against the aux-screen controls gru_small_aux_ctrl_s{42,43} (reused: delta_lambda 0
reproduces them to the byte). Rule, recorded before the runs and the same as the aux screen's (validation.aux_screen): a lambda
passes only if it beats the same-seed control by at least +0.004 on BOTH valid-all and the fold 0 holdout, in BOTH
seeds, with every interval above 0. Writes reports/eda/delta_screen.json.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from validation.aux_screen import screen

CONTROLS = "training/runs/laptop_20261104_aux"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", required=True)
    parser.add_argument("--controls", default=CONTROLS, help="queue folder of the controls [%(default)s]")
    args = parser.parse_args()
    screen(Path(args.dir), "gru_small_delta", Path(args.controls), "gru_small_aux_ctrl", "delta_screen")


if __name__ == "__main__":
    main()
