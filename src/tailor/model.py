"""Core data structures shared by loader, expectations and report."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass, field
from enum import StrEnum
from sys import float_info
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


def numeric_matrix(series: Any) -> np.ndarray:
    """Convert scalar or vector frame values in bulk, preserving the frame axis."""
    import numpy as np

    values = series.to_numpy()
    array = np.asarray(values.tolist() if values.dtype.kind == "O" else values, dtype=float)
    return array.reshape(len(array), -1) if array.ndim == 1 else array


class Status(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"


@dataclass
class CheckResult:
    """Keep all actionable IDs in details["episodes"], even when examples are truncated."""

    name: str
    status: Status
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetSnapshot:
    """Normalized metadata and sampled frames. Cache conversions per episode and column."""

    root: Any  # pathlib.Path
    info: dict | None = None
    episodes: list[dict] | None = None
    tasks: list[dict] | None = None
    # per-episode sampled parquet frames: {episode_index: pandas.DataFrame}
    frames: dict[int, Any] = field(default_factory=dict)
    _col_cache: dict[tuple[int, str], np.ndarray | None] = field(
        default_factory=dict, repr=False, compare=False
    )
    metadata_only: bool = False
    metadata_error: str | None = None
    sampled_ids: set[int] | None = None
    frame_errors: dict[str, str] = field(default_factory=dict)

    @property
    def readable(self) -> bool:
        return self.info is not None and self.episodes is not None

    @property
    def v3(self) -> bool:
        return (self.info or {}).get("codebase_version") == "v3.0"

    @property
    def fps(self) -> float | None:
        value = (self.info or {}).get("fps")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return value if 0 < value <= float_info.max else None

    def col_array(self, idx: int, col: str) -> np.ndarray | None:
        """Cache valid matrices as well as failed conversions."""
        key = idx, col
        if key not in self._col_cache:
            df = self.frames.get(idx)
            matrix = None
            if df is not None and len(df) and col in df:
                with suppress(TypeError, ValueError, OverflowError):
                    arr = numeric_matrix(df[col])
                    if arr.ndim == 2 and arr.shape[1]:
                        matrix = arr
            self._col_cache[key] = matrix
        return self._col_cache[key]

    def duplicate_groups(self, ids: Iterable[int]) -> list[list[int]]:
        """First eligible episode wins, even if earlier copies were excluded."""
        groups: dict[str, list[int]] = {}
        for idx in sorted(ids):
            if digest := self.trajectory_digest(idx):
                groups.setdefault(digest, []).append(idx)
        return [group for group in groups.values() if len(group) > 1]

    def trajectory_digest(self, idx: int) -> str | None:
        """Hash state/action as float64 with shape tags so storage precision alone is ignored."""
        import numpy as np

        h = hashlib.sha256()
        parts = 0
        for col in ("observation.state", "action"):
            arr = self.col_array(idx, col)
            if arr is not None:
                h.update(f"{col}:{arr.shape}:".encode())
                h.update(np.ascontiguousarray(arr).tobytes())
                parts += 1
        return h.hexdigest() if parts else None


def summarize(results: list[CheckResult]) -> tuple[int, int, int]:
    """(failures, warns, passes) — drives both the report footer and the exit code."""
    counts = Counter(r.status for r in results)
    return counts[Status.FAIL], counts[Status.WARN], counts[Status.PASS]
