"""Warm the OS page cache with exactly the parquet bytes a training run will read.

    python -m cloud.warm_cache --config <run config.yaml> --budget-gb 25      # from the repo root
    python -m cloud.warm_cache --config <a.yaml> --config <b.yaml> --budget-gb 25   # two runs sharing a session
    python -m cloud.warm_cache --config <a.yaml> --check-only                 # later: is the cache still warm?
    python -m cloud.warm_cache --config <a.yaml> --plan-only                  # how many GB the runs read; reads nothing

Run by cloud/kaggle_setup.py before training (stages timed / full / resume), with CONNECTOME_DATA_DIR set. Cold
random reads from /kaggle/input cost about 0.45 s per sequence, but once a file's bytes are in the page cache they
cost milliseconds (B2: epoch 2 ran at 0.23 s/step against 3.5 s/step in epoch 0). So the run's bytes are read once,
sequentially, in large blocks, without decoding, and thrown away; the cache keeps them.

- Which bytes: the row groups training.train.select_sequences picks for this config (for several configs, the
  union): the check-up sequences and the training sequences (train without the holdout fold, plus every sequence of
  data.extra_train files such as valid), located with the parquet metadata, plus each file's footer (read by every
  process that opens the file). Same function as training, so the two cannot drift.
- Order: check-up sequences first, then the training sequences file by file (train, then any extra file); within
  each the footer first, then the row groups in file order, adjacent ones merged into one sequential range.
- Budget: at most --budget-gb (the setup passes available RAM minus a reserve). If the run needs more, the warm-up
  stops at the budget with a warning: anything beyond would only push earlier bytes out of the cache again.
- Check: afterwards, decode a few random row groups that were warmed and a few that were not (holdout fold), and time
  both.
It never changes results: it only reads files. Prints one RESULT line (JSON) for the setup script.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import pyarrow.parquet as pq
import yaml

from connectome.data import SequenceFile
from training.train import select_sequences

BLOCK = 16 << 20                        # bytes per read call
SAMPLES = 5                             # row groups timed in the cold / warm check


def row_group_range(meta: pq.FileMetaData, index: int) -> tuple[int, int]:
    """[start, end) byte range of one row group: from its first column chunk to the end of its last."""
    rg = meta.row_group(index)
    starts, ends = [], []
    for c in range(rg.num_columns):
        col = rg.column(c)
        start = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
        starts.append(start)
        ends.append(start + col.total_compressed_size)
    return min(starts), max(ends)


def file_ranges(file: SequenceFile, indices) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(byte ranges to read: footer, then the row groups merged in file order; [(row group, end offset)] in order)."""
    meta = file.parquet.metadata
    size = file.path.stat().st_size
    groups = sorted((row_group_range(meta, int(i)), int(i)) for i in indices)
    merged = []
    for (start, end), _ in groups:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    footer = (size - meta.serialized_size - 8, size)
    return [footer] + [(s, e) for s, e in merged], [(i, sum(e - s for (s, e), _ in groups[:k + 1]))
                                                     for k, (_, i) in enumerate(groups)]


def read_ranges(path, ranges, budget: int) -> int:
    """Read the ranges in large blocks, discarding the data, until the budget is used up; returns bytes read."""
    buffer = memoryview(bytearray(BLOCK))
    done = 0
    with open(path, "rb", buffering=0) as f:
        for start, end in ranges:
            f.seek(start)
            position = start
            while position < end and done < budget:
                n = f.readinto(buffer[:min(BLOCK, end - position, budget - done)])
                if not n:
                    break
                position += n
                done += n
    return done


def ms_per_read(file: SequenceFile, indices) -> float | None:
    if not indices:
        return None
    start = time.time()
    for i in indices:
        file.read(int(i))
    return round(1000 * (time.time() - start) / len(indices), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, action="append",
                        help="a config a run will use (its data/eval/seed); repeat for runs sharing the session")
    parser.add_argument("--budget-gb", type=float, help="read at most this much (required unless --check-only / --plan-only)")
    parser.add_argument("--check-only", action="store_true",
                        help="read nothing in bulk; only time random warm and cold reads (has the cache stayed warm?)")
    parser.add_argument("--plan-only", action="store_true",
                        help="read nothing; print the GB the runs read (the setup's local-copy decision)")
    args = parser.parse_args()
    selections = [select_sequences(yaml.safe_load(open(c))) for c in args.config]
    # (file, row groups) to read, in priority order, each row group once: all runs' check-ups, then training data
    items: list[tuple[SequenceFile, np.ndarray]] = []
    seen: dict = {}
    for file, indices in ([(s[3], s[4]) for s in selections]
                          + [part for s in selections for part in s[0].parts(s[1])]):
        new = sorted(set(int(i) for i in indices) - seen.setdefault(file.path, set()))
        seen[file.path].update(new)
        if new:
            items.append((file, np.array(new)))
    train_file, holdout = selections[0][0].parts(selections[0][1])[0][0], selections[0][2]   # data.train
    train_idx = np.unique(np.concatenate([idx for s in selections for f, idx in s[0].parts(s[1])
                                          if f.path == train_file.path]))
    n_checkups = len({(s[3].path, int(i)) for s in selections for i in s[4]})
    n_train = len({(f.path, int(i)) for s in selections for f, idx in s[0].parts(s[1]) for i in idx})
    cold_pool = sorted(set(int(i) for i in holdout) - seen[train_file.path])   # holdout row groups no run reads
    if args.check_only:
        rng = random.Random(1)                          # other samples than the check right after the warm-up
        warm = rng.sample([int(i) for i in train_idx], min(SAMPLES, len(train_idx)))
        cold = rng.sample(cold_pool, min(SAMPLES, len(cold_pool)))
        print("RESULT " + json.dumps({"warm_ms_per_sequence": ms_per_read(train_file, warm),
                                      "cold_ms_per_sequence": ms_per_read(train_file, cold)}))
        return
    plan = [(file, *file_ranges(file, indices)) for file, indices in items]
    needed = sum(e - s for _, ranges, _ in plan for s, e in ranges)
    if args.plan_only:
        print("RESULT " + json.dumps({"needed_gb": round(needed / 1e9, 2), "check_up_sequences": n_checkups,
                                      "train_sequences": n_train}))
        return
    budget = int(args.budget_gb * 1e9)
    if needed > budget:
        print(f"WARNING: the run{'s' if len(selections) > 1 else ''} read{'' if len(selections) > 1 else 's'} "
              f"{needed / 1e9:.1f} GB but only {budget / 1e9:.1f} GB fit the cache budget: warming check-up sequences "
              f"first, then the training sequences until the budget; the rest stays cold", flush=True)
    start = time.time()
    read, warm_pool = 0, []
    for file, ranges, ends in plan:
        n = read_ranges(file.path, ranges, budget - read)
        read += n
        if file.path == train_file.path:                # row groups read completely (footer first, then in order)
            warm_pool += [i for i, end in ends if end <= n - (ranges[0][1] - ranges[0][0])]
        print(f"warmed {n / 1e9:.2f} GB of {file.path.name} ({sum(e - s for s, e in ranges) / 1e9:.2f} GB needed) "
              f"after {time.time() - start:.0f} s", flush=True)
    seconds = time.time() - start
    complete = read >= needed

    # cold vs warm check: decode a few warmed train row groups and a few holdout ones (never warmed, never read)
    rng = random.Random(0)
    warm = rng.sample(warm_pool, min(SAMPLES, len(warm_pool)))
    cold = rng.sample(cold_pool, min(SAMPLES, len(cold_pool)))
    result = {"runs": len(selections), "needed_gb": round(needed / 1e9, 2), "budget_gb": round(budget / 1e9, 2),
              "read_gb": round(read / 1e9, 2), "complete": complete, "seconds": round(seconds, 1),
              "mb_per_s": round(read / 1e6 / max(seconds, 1e-9), 1),
              "check_up_sequences": n_checkups, "train_sequences": n_train,
              "train_sequences_warmed": len(warm_pool),
              "cold_ms_per_sequence": ms_per_read(train_file, cold), "warm_ms_per_sequence": ms_per_read(train_file, warm)}
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
