"""Streaming access to the competition parquet files.

Each parquet row group is exactly one 20k-row sequence, so sequences are
addressed by row-group index (stable for a given file), not by ``seq_ix``.
Reading one sequence takes ~20 ms, so we stream from parquet instead of
materialising the 27 GB training set.

The dataset directory defaults to <repo>/datasets; set CONNECTOME_DATA_DIR to
read the parquet files from elsewhere (e.g. a cloud machine's scratch disk).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pyarrow.parquet as pq

from utils import FEATURE_COLUMNS, TARGET_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CONNECTOME_DATA_DIR", ROOT / "datasets"))
DATASETS = {
    "train": DATA_DIR / "train.parquet",
    "valid": DATA_DIR / "valid.parquet",
}


@dataclass
class Sequence:
    index: int                    # row-group index within the file
    seq_ix: int
    features: np.ndarray          # (20000, 112) float32
    need: np.ndarray              # (20000,) bool
    targets: np.ndarray | None    # (20000, 2) float32
    scored: np.ndarray | None     # (20000,) bool, valid only


class SequenceFile:
    """Lazy, picklable reader over one competition parquet file."""

    def __init__(self, path: str | Path):
        self.path = Path(DATASETS.get(str(path), path))
        self._pf: pq.ParquetFile | None = None
        names = self.parquet.schema_arrow.names
        self.has_targets = all(c in names for c in TARGET_COLUMNS)
        self.has_scored = "is_scored" in names

    @property
    def parquet(self) -> pq.ParquetFile:
        if self._pf is None:
            self._pf = pq.ParquetFile(self.path)
        return self._pf

    def __getstate__(self):
        return {**self.__dict__, "_pf": None}

    def __len__(self) -> int:
        return self.parquet.num_row_groups

    def read(self, index: int) -> Sequence:
        table = self.parquet.read_row_group(index, use_threads=False)
        features = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32, copy=False)
        targets = None
        if self.has_targets:
            targets = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32, copy=False)
        scored = table["is_scored"].to_numpy().astype(bool) if self.has_scored else None
        return Sequence(
            index=index,
            seq_ix=int(table["seq_ix"][0].as_py()),
            features=features,
            need=table["need_prediction"].to_numpy().astype(bool),
            targets=targets,
            scored=scored,
        )

    def iter(self, indices: Iterable[int] | None = None) -> Iterator[Sequence]:
        for index in range(len(self)) if indices is None else indices:
            yield self.read(int(index))

    def parts(self, indices: Iterable[int]) -> list[tuple[SequenceFile, np.ndarray]]:
        """[(file, its row-group indices)]: one file here; see SequenceFiles."""
        return [(self, np.asarray(list(indices), dtype=np.int64))]


class SequenceFiles:
    """Several parquet files read as one (training on train + valid, config data.extra_train).

    Index i addresses the first file's row group i, then the next file's row groups follow, and so on: with train
    (10,607 sequences) and valid, index 10,607 is valid's row group 0. Same read / iter / len as SequenceFile.
    """

    def __init__(self, paths: Iterable[str | Path]):
        self.files = [SequenceFile(p) for p in paths]
        self.offsets = np.cumsum([0] + [len(f) for f in self.files])

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def _locate(self, index: int) -> tuple[int, int]:
        k = int(np.searchsorted(self.offsets, index, side="right")) - 1
        if not 0 <= index < len(self):
            raise IndexError(index)
        return k, index - int(self.offsets[k])

    def read(self, index: int) -> Sequence:
        k, local = self._locate(int(index))
        return replace(self.files[k].read(local), index=int(index))

    def iter(self, indices: Iterable[int] | None = None) -> Iterator[Sequence]:
        for index in range(len(self)) if indices is None else indices:
            yield self.read(int(index))

    def parts(self, indices: Iterable[int]) -> list[tuple[SequenceFile, np.ndarray]]:
        """[(file, its local row-group indices)] for these indices, files in order (e.g. for the cache warm-up)."""
        indices = np.asarray(list(indices), dtype=np.int64)
        return [(f, indices[(indices >= lo) & (indices < hi)] - lo)
                for f, lo, hi in zip(self.files, self.offsets[:-1], self.offsets[1:])
                if ((indices >= lo) & (indices < hi)).any()]


def select_indices(n_total: int, limit: int | None = None, exclude: Iterable[int] = (),
                   seed: int = 0) -> np.ndarray:
    """Seeded subset of row-group indices, excluding e.g. a held-out fold."""
    excluded = set(int(i) for i in exclude)
    pool = np.array([i for i in range(n_total) if i not in excluded], dtype=np.int64)
    if limit is not None and limit < len(pool):
        pool = np.sort(np.random.default_rng(seed).choice(pool, size=limit, replace=False))
    return pool
