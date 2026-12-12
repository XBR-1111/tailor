"""Numerically stable streaming statistics over episode/file chunks.

Mean/std use the Chan et al. parallel-merge form of Welford's algorithm:
each chunk reduces to (count, mean, M2) with numpy, chunks merge pairwise.
This is one pass, O(chunk) memory, and does not suffer the catastrophic
cancellation of the naive sum-of-squares formula — datasets too big to
concatenate in memory (the reason this module exists) reduce exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RunningStats:
    """Stream min/max/mean/std over (n_frames, dims) chunks.

    update() with each chunk; read .min/.max/.mean/.std/.count at the end.
    Before the first sample, count is empty and other properties raise ValueError.
    """

    _count: int = 0
    _min: np.ndarray | None = None
    _max: np.ndarray | None = None
    _mean: np.ndarray | None = None
    _m2: np.ndarray | None = None

    def update(self, arr: np.ndarray) -> None:
        """Fold one (n, dims) float array into the running state."""
        if arr.size == 0:
            return
        arr = arr.astype(np.float64, copy=False)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n, dims = arr.shape
        chunk_mean = arr.mean(axis=0)
        chunk_m2 = ((arr - chunk_mean) ** 2).sum(axis=0)
        lo = arr.min(axis=0)
        hi = arr.max(axis=0)
        if self._mean is None:
            self._min, self._max = lo, hi
            self._mean, self._m2 = chunk_mean, chunk_m2
            self._count = n
            return
        if dims != self._mean.size:
            raise ValueError("inconsistent feature width")
        # Merge immediately. Only four vectors survive between updates.
        assert self._m2 is not None and self._min is not None and self._max is not None
        delta = chunk_mean - self._mean
        total = self._count + n
        self._mean = self._mean + delta * n / total
        self._m2 = self._m2 + chunk_m2 + delta * delta * self._count * n / total
        self._min = np.minimum(self._min, lo)
        self._max = np.maximum(self._max, hi)
        self._count = total

    @property
    def count(self) -> np.ndarray:
        dims = 0 if self._mean is None else self._mean.size
        return np.full(dims, self._count, dtype=np.int64)

    @property
    def min(self) -> np.ndarray:
        if self._min is None:
            raise ValueError("no data")
        return self._min

    @property
    def max(self) -> np.ndarray:
        if self._max is None:
            raise ValueError("no data")
        return self._max

    @property
    def mean(self) -> np.ndarray:
        if self._mean is None:
            raise ValueError("no data")
        return self._mean

    @property
    def std(self) -> np.ndarray:
        if self._m2 is None:
            raise ValueError("no data")
        return np.sqrt(self._m2 / self._count)
