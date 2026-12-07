"""Create K seeded folds over train sequences (row-group indices).

    python -m validation.splits [--k 5] [--seed 20260930]

Writes validation/splits/train_folds.json. Training configs exclude one fold
(holdout_fold) so it can serve as an extra held-out set beside valid.parquet,
scored on all required rows (the test mask is hidden, so do not rely only on
the visible validation mask).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from connectome.data import ROOT, SequenceFile

OUT = ROOT / "validation" / "splits" / "train_folds.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--force", action="store_true", help="overwrite an existing split file")
    args = parser.parse_args()
    if OUT.exists() and not args.force:
        raise SystemExit(f"{OUT.relative_to(ROOT)} exists; pass --force to overwrite "
                         "(this changes which sequences past runs held out)")
    n = len(SequenceFile("train"))
    order = np.random.default_rng(args.seed).permutation(n)
    folds = [sorted(int(i) for i in fold) for fold in np.array_split(order, args.k)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"file": "train.parquet", "sequences": n, "k": args.k,
                               "seed": args.seed, "folds": folds}))
    print(f"wrote {OUT.relative_to(ROOT)}: {args.k} folds of {[len(f) for f in folds]} sequences")


if __name__ == "__main__":
    main()
