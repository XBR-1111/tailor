"""Core data structures shared by loader, expectations and report."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import StrEnum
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
    """Outcome of one expectation against one dataset snapshot.

    When a finding can be resolved by dropping specific episodes,
    `details["episodes"]` carries the full list of their IDs for filtering.
    Human-readable examples can be limited independently.
    """

    name: str
    status: Status
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetSnapshot:
    """Everything an expectation is allowed to look at.

    Loaded lazily and defensively: a dataset that cannot even be read yields
    None fields, and expectations degrade to FAIL instead of crashing.

    Column access goes through col_array()/trajectory_digest() — both cache
    their conversions so the frame-walking checks convert each episode column
    to a numpy array exactly once per run, no matter how many checks read it.
    """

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

    def col_array(self, idx: int, col: str) -> np.ndarray | None:
        """(n_frames, dim) float64 array of one episode column, cached.

        None when the episode is unreadable, empty, or lacks the column —
        callers treat that as 'cannot judge', matching the defensive style.
        """
        key = (idx, col)
        if key not in self._col_cache:
            df = self.frames.get(idx)
            if df is None or col not in df.columns or len(df) == 0:
                self._col_cache[key] = None
            else:
                try:
                    matrix = numeric_matrix(df[col])
                except (TypeError, ValueError, OverflowError):
                    matrix = None
                if matrix is not None and (matrix.ndim != 2 or not matrix.shape[1]):
                    matrix = None
                self._col_cache[key] = matrix
        return self._col_cache[key]

    def trajectory_digest(self, idx: int) -> str | None:
        """Byte-level digest of one episode's state+action trajectory.

        Shared by the duplicate_episodes check (Accept) and --dedupe (Cut) so
        the two can never disagree about what counts as a duplicate. float64
        coercion first: identical trajectories stored as float32/float64 must
        hash equal, and NaN bytes hash equal to NaN bytes (which is the
        desired identity here).
        """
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
    fails = sum(r.status == Status.FAIL for r in results)
    warns = sum(r.status == Status.WARN for r in results)
    passes = sum(r.status == Status.PASS for r in results)
    return fails, warns, passes
