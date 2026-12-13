"""Merge per-chunk moments with the Chan-Welford formulas in bounded memory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RunningStats:
    """Per-column moments. Before any samples, count is empty and other reads raise."""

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

    @staticmethod
    def _require(value: np.ndarray | None) -> np.ndarray:
        if value is None:
            raise ValueError("no data")
        return value

    @property
    def min(self) -> np.ndarray:
        return self._require(self._min)

    @property
    def max(self) -> np.ndarray:
        return self._require(self._max)

    @property
    def mean(self) -> np.ndarray:
        return self._require(self._mean)

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self._require(self._m2) / self._count)
