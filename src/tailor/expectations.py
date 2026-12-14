"""LeRobot v2/v3 checks. Missing prerequisites yield SKIP so other checks can run."""

import math
import os
import re
from bisect import bisect_left
from collections.abc import Callable, Iterable
from errno import ELOOP, ENOENT, ENOTDIR
from functools import partial
from itertools import combinations, pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tailor.flicker import detect_flicker, quadrant_means
from tailor.loader import (
    _episode_parquet_path,
    _v3_episode_shard,
    read_json_object,
)
from tailor.model import CheckResult, DatasetSnapshot, Status, numeric_matrix
from tailor.profile import DEFAULTS, remap

if TYPE_CHECKING:
    import av

Expectation = Callable[[DatasetSnapshot, dict], CheckResult]


# frames, width, height, fps, duration_s, interlaced, rotation_deg, start_s
ProbeResult = tuple[
    int, int, int, float | None, float | None, bool | None, float | None, float | None
]

# black-edge thresholds: grey level counts as dark below 24/255; a frame is
# "black" when ≥98% of its pixels are dark (compression noise keeps a few alive)
BLACK_DARK_LEVEL = 24
BLACK_DARK_FRAC = 0.98

# the deep content scan samples Laplacian sharpness every Nth frame (a full
# per-frame Laplacian triples decode cost for no extra signal)
BLUR_EVERY = 5

# LeRobot adds these columns automatically. Their integrity has dedicated checks.
FRAME_METADATA_COLUMNS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}

# Transcoders leave their input next to the shard they rewrote, e.g.
# file-000.pts_orig.mp4. It trains nothing, but it is not a pointer error.
_BACKUP_NAME = re.compile(r"file-(\d+)\..+\.mp4")


def _ok(name: str, message: str = "", **details: Any) -> CheckResult:
    return CheckResult(name, Status.PASS, message, details)


def _fail(name: str, message: str, **details: Any) -> CheckResult:
    return CheckResult(name, Status.FAIL, message, details)


def _warn(name: str, message: str, **details: Any) -> CheckResult:
    return CheckResult(name, Status.WARN, message, details)


def _skip(name: str, message: str) -> CheckResult:
    return CheckResult(name, Status.SKIP, message)


def _episode_ids(indices: Iterable[object]) -> list[int]:
    return sorted({idx for idx in indices if type(idx) is int and idx >= 0})


def check_info_json(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if snap.info is None:
        return _fail("info_json", "meta/info.json missing or not valid JSON")
    features = snap.info.get("features", {})
    if not isinstance(features, dict) or any(not isinstance(f, dict) for f in features.values()):
        return _fail("info_json", "features must map names to feature objects")
    return _ok("info_json")


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def check_codebase_version(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    cfg = DEFAULTS["codebase_version"] | (cfg or {})
    if snap.info is None:
        return _skip("codebase_version", "info.json unreadable")
    allowed = tuple(cfg["allowed"])
    version = snap.info.get("codebase_version")
    if version is None:
        return _fail("codebase_version", "codebase_version field missing")
    if version not in allowed:
        return _fail(
            "codebase_version",
            f"{version} not allowed by this profile (allowed: {', '.join(allowed)})",
            version=version,
        )
    return _ok("codebase_version", version)


def check_fps(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if snap.info is None:
        return _skip("fps", "info.json unreadable")
    fps = snap.fps
    if fps is None:
        return _fail("fps", f"fps must be a positive number, got {snap.info.get('fps')!r}")
    allowed = (cfg or {}).get("allowed")
    if allowed is not None and fps not in allowed:
        return _fail("fps", f"fps={fps} outside allowed set {sorted(allowed)}")
    if fps < 1:
        return _warn("fps", f"unusual fps={fps} (<1)")
    return _ok("fps", str(fps))


def check_episodes_metadata(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if snap.episodes is None:
        return _fail("episodes_metadata", "meta/episodes.jsonl missing or not valid JSONL")
    if not snap.episodes:
        return _fail("episodes_metadata", "episodes.jsonl is empty")
    total = (snap.info or {}).get("total_episodes")
    if total is not None and (type(total) is not int or total != len(snap.episodes)):
        return _fail(
            "episodes_metadata", f"declared total_episodes={total}, found {len(snap.episodes)}"
        )
    return _ok("episodes_metadata", f"{len(snap.episodes)} episodes")


def check_episode_files(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if snap.metadata_only:
        return _skip("episode_files", "metadata-only run; use --full to check Parquet files")
    if not (snap.root / "data").is_dir():
        return _fail("episode_files", "data/ directory missing")
    if snap.episodes is None:
        return _skip("episode_files", "episode metadata unreadable")
    if snap.frame_errors:
        errors = list(snap.frame_errors.items())
        path, reason = errors[0]
        return _fail(
            "episode_files",
            f"{len(errors)} invalid data file(s); {path}: {reason}",
            problems=dict(errors[:20]),
        )
    if not snap.v3:
        missing = [
            ep.get("episode_index")
            for ep in snap.episodes
            if not _episode_parquet_path(snap.root, ep.get("episode_index", -1)).is_file()
        ]
        if missing:
            msg = f"{len(missing)} episode parquet file(s) missing"
            return _fail("episode_files", msg, missing=missing[:20])
        return _ok("episode_files")

    shards = [(ep.get("episode_index"), _v3_episode_shard(snap.root, ep)) for ep in snap.episodes]
    paths = {path for _, path in shards}
    absent = {
        str(p.relative_to(snap.root)) if p else "unresolved shard pointer"
        for p in paths
        if p is None or not p.is_file()
    }
    if absent:
        msg = f"{len(absent)} data shard(s) missing"
        return _fail("episode_files", msg, missing=sorted(absent)[:20])
    files = (snap.root / "data").glob("chunk-*/file-*.parquet")
    orphans = sorted(str(p.relative_to(snap.root)) for p in files if p not in paths)
    if orphans:
        msg = f"{len(orphans)} data shard(s) on disk not referenced by any episode"
        return _fail("episode_files", msg, orphans=orphans[:20])
    ordered = sorted((i, p) for i, p in shards if isinstance(i, int) and p is not None)
    for (_, previous), (idx, current) in pairwise(ordered):
        if current < previous:
            return _fail(
                "episode_files",
                f"episode order across data shards is incorrect at episode {idx}",
                previous_shard=str(previous.relative_to(snap.root)),
                current_shard=str(current.relative_to(snap.root)),
            )
    return _ok("episode_files")


def check_total_frames(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if snap.info is None or snap.episodes is None:
        return _skip("total_frames", "info.json or episodes.jsonl unreadable")
    declared = snap.info.get("total_frames")
    actual = sum(ep.get("length", 0) for ep in snap.episodes)
    if not isinstance(declared, int) or declared != actual:
        return _fail(
            "total_frames",
            f"info.json declares total_frames={declared}, sum of episode lengths={actual}",
            declared=declared,
            actual=actual,
        )
    return _ok("total_frames", str(actual))


def check_episode_lengths(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if snap.episodes is None:
        return _skip("episode_lengths", "episodes.jsonl unreadable")
    minimum = (DEFAULTS["episode_lengths"] | (cfg or {}))["min"]
    lengths = [(ep.get("episode_index"), ep.get("length", 0)) for ep in snap.episodes]
    if bad := [idx for idx, n in lengths if n <= 0]:
        msg = f"{len(bad)} episode(s) with length<=0"
        return _fail("episode_lengths", msg, bad=bad[:20], episodes=_episode_ids(bad))
    if short := [idx for idx, n in lengths if n < minimum]:
        msg = f"{len(short)} very short episode(s) (<{minimum} frames) will break chunked sampling"
        return _warn("episode_lengths", msg, short=short[:20], episodes=_episode_ids(short))
    return _ok("episode_lengths")


def check_task_indices(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if snap.episodes is None or snap.tasks is None:
        return _skip("task_indices", "episodes.jsonl or tasks.jsonl unreadable")
    total_tasks = len(snap.tasks)
    declared = snap.info.get("total_tasks") if snap.info else None
    bad = [
        ep.get("episode_index")
        for ep in snap.episodes
        if (ti := ep.get("task_index")) is not None
        and (type(ti) is not int or not 0 <= ti < total_tasks)
    ]
    for idx, df in snap.frames.items():
        if "task_index" not in df:
            continue
        ids = df["task_index"].to_numpy()
        if ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= total_tasks).any():
            bad.append(idx)
    if bad:
        invalid = _episode_ids(bad)
        return _fail(
            "task_indices",
            f"{len(invalid)} episode(s) reference task_index outside [0, {total_tasks})",
            bad=invalid[:20],
        )
    if isinstance(declared, int) and declared != total_tasks:
        return _fail(
            "task_indices",
            f"info.json declares total_tasks={declared}, tasks.jsonl has {total_tasks} rows",
            declared=declared,
            actual=total_tasks,
        )
    return _ok("task_indices", _plural(total_tasks, "task"))


def _feature_dim(feature: Any) -> int | None:
    shape = feature.get("shape") if isinstance(feature, dict) else None
    if isinstance(shape, list) and shape:
        try:
            return int(shape[-1])
        except (TypeError, ValueError, OverflowError):
            pass
    return None


def _runs(mask: np.ndarray) -> np.ndarray:
    """Half-open [start, stop) runs of true values, including both edges."""
    padded = np.concatenate(([False], mask, [False]))
    return np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)


def _longest_true_run(mask: np.ndarray) -> int:
    starts, stops = _runs(mask).T
    return int((stops - starts).max(initial=0))


def check_state_action_dims(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if snap.info is None or not snap.frames:
        return _skip("state_action_dims", "no readable frames to compare against info.json")
    features = snap.info.get("features")
    if not isinstance(features, dict):
        return _skip("state_action_dims", "no feature declarations in info.json")
    dims = {
        col: _feature_dim(features[col])
        for col in ("observation.state", "action")
        if col in features
    }
    # Preserve support for "state" declarations attached to an existing observation.state column.
    if (
        "observation.state" not in dims
        and "state" in features
        and any("observation.state" in df.columns for df in snap.frames.values())
    ):
        dims["observation.state"] = _feature_dim(features["state"])
    if not dims:
        return _skip("state_action_dims", "neither observation.state nor action is declared")

    problems = []
    for idx, df in sorted(snap.frames.items()):
        if len(df) == 0:
            problems.append((idx, "-", "empty episode file (0 rows)"))
            continue
        for col, declared in dims.items():
            matrix = snap.col_array(idx, col)
            if col not in df:
                problems.append((idx, col, "column missing"))
            elif matrix is None:
                problems.append((idx, col, "invalid or inconsistent numeric vectors"))
            elif declared is not None and (dim := matrix.shape[1]) != declared:
                problems.append((idx, col, f"dim {dim} != declared {declared}"))
    if problems:
        return _fail(
            "state_action_dims",
            f"{len(problems)} dim/column mismatch(es) vs info.json features",
            problems=problems[:10],
        )
    return _ok("state_action_dims")


def _declared_numeric_features(features: dict) -> set[str]:
    numeric = set()
    for col, feature in features.items():
        dtype = feature.get("dtype") if isinstance(feature, dict) else None
        if not isinstance(dtype, str) or col in FRAME_METADATA_COLUMNS:
            continue
        try:
            if np.dtype(dtype).kind in "iuf":
                numeric.add(col)
        except (TypeError, ValueError):
            # LeRobot dtypes such as video and image are not NumPy types.
            continue
    return numeric


def _numeric_feature_columns(df: Any, features: dict, declared_numeric: set[str]) -> Iterable[str]:
    for col in df:
        if col in declared_numeric:
            yield col
        elif col not in features and col.startswith(("observation.", "action")):
            # Older datasets can leave sensor vectors undeclared.
            series = df[col]
            if series.dtype.kind in "iuf" or (
                series.dtype.kind == "O" and len(series) and isinstance(series.iloc[0], np.ndarray)
            ):
                yield col


def _nonfinite_count(value: Any) -> int:
    import pandas as pd

    if value is None or value is pd.NA:
        return 1
    arr = np.asarray(value)
    if arr.dtype.kind == "O" and arr.ndim:
        # Arrow list columns commonly contain a vector per frame. Keep the
        # recursive path for ragged arrays, nested objects and missing values.
        try:
            dense = np.asarray(arr.tolist())
        except ValueError:
            dense = arr
        if dense.dtype.kind not in "iuf":
            return sum(_nonfinite_count(item) for item in arr.flat)
        arr = dense
    if arr.dtype.kind not in "iuf":
        arr = arr.astype(float, copy=False)
    return arr.size - int(np.count_nonzero(np.isfinite(arr)))


def check_nan_inf(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if not snap.frames:
        return _skip("nan_inf", "no readable frames")
    cfg = DEFAULTS["nan_inf"] | (cfg or {})
    features = (snap.info or {}).get("features", {})
    if not isinstance(features, dict):
        features = {}
    declared_numeric = _declared_numeric_features(features)
    bad = []
    masked = []
    unreadable = []
    for idx, df in sorted(snap.frames.items()):
        for col in _numeric_feature_columns(df, features, declared_numeric):
            cached = snap.col_array(idx, col) if col in ("observation.state", "action") else None
            try:
                n_bad = _nonfinite_count(df[col].to_numpy() if cached is None else cached)
            except (TypeError, ValueError, OverflowError):
                unreadable.append((idx, col))
                continue
            if not n_bad:
                continue
            mask_col = col + cfg["mask_suffix"] if cfg["mask_suffix"] else None
            rows = cached if cached is not None else snap.col_array(idx, col)
            if (
                mask_col
                and mask_col in df
                and rows is not None
                and _declared_invalid(df[mask_col], ~np.isfinite(rows).all(axis=1))
            ):
                masked.append((idx, col, mask_col, n_bad))
            else:
                bad.append((idx, col, n_bad))
    if bad or unreadable:
        return _fail(
            "nan_inf",
            "invalid values found in numeric feature columns"
            if unreadable
            else "non-finite values found in numeric feature columns",
            bad=bad[:10],
            **({"unreadable": unreadable[:10]} if unreadable else {}),
            **({"masked": masked[:10]} if masked else {}),
            episodes=sorted({idx for idx, _, _ in bad} | {idx for idx, _ in unreadable}),
        )
    if masked:
        return _warn(
            "nan_inf",
            f"non-finite values only on frames their mask declares invalid "
            f"({len(masked)} placeholder column(s))",
            masked=masked[:10],
        )
    return _ok("nan_inf")


def _declared_invalid(series: Any, bad_rows: np.ndarray) -> bool:
    """True when a sibling mask column marks every non-finite frame invalid.

    Convention: a mask value of 1 means the frame is valid. A mask with values
    outside {0, 1}, the wrong length or more than one flag per frame grants
    nothing, so an unexpected mask cannot hide a defect.
    """
    try:
        mat = numeric_matrix(series)
    except (TypeError, ValueError, OverflowError):
        return False
    if mat.ndim != 2 or mat.shape != (len(bad_rows), 1) or not np.isin(mat, [0.0, 1.0]).all():
        return False
    return not bool((bad_rows & mat[:, 0].astype(bool)).any())


def check_timestamps(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    cfg = DEFAULTS["timestamps"] | (cfg or {})
    if snap.info is None or not snap.frames:
        return _skip("timestamps", "no readable frames or fps unknown")
    fps = snap.fps
    if fps is None:
        return _skip("timestamps", "fps invalid, cannot check spacing")
    expected_dt = 1.0 / fps
    tolerance = cfg["spacing_tolerance"]
    problems = []
    spacing_warns = []
    for idx, df in sorted(snap.frames.items()):
        if "timestamp" not in df.columns:
            problems.append((idx, "timestamp column missing"))
            continue
        try:
            ts = np.asarray(df["timestamp"], dtype=float)
        except (ValueError, TypeError, OverflowError):
            problems.append((idx, "non-numeric timestamp"))
            continue
        if not np.isfinite(ts).all():
            problems.append((idx, "non-finite timestamps"))
            continue
        diffs = np.diff(ts)
        if (diffs <= 0).any():
            problems.append((idx, "non-monotonic timestamps"))
            continue
        if (np.abs(diffs - expected_dt) > tolerance * expected_dt).any():
            spacing_warns.append(idx)
    if problems:
        return _fail(
            "timestamps",
            "timestamp problems",
            problems=problems[:10],
            episodes=_episode_ids(p[0] for p in problems),
        )
    if spacing_warns:
        return _warn(
            "timestamps",
            f"{len(spacing_warns)} episode(s) with frame spacing deviating"
            f" >{tolerance:.0%} from 1/fps",
            episodes=spacing_warns,
        )
    return _ok("timestamps")


def _declared_stats(snap: DatasetSnapshot) -> dict | None:
    """meta/stats.json if present (both v2.x and v3.0 keep it there)."""
    data = read_json_object(snap.root / "meta" / "stats.json")
    if data is None:
        return None
    try:
        for col in ("action", "observation.state"):
            if col not in data:
                continue
            if not isinstance(data[col], dict):
                return None
            for field in ("mean", "std", "min", "max"):
                values = np.asarray(data[col][field], dtype=float)
                if values.ndim != 1 or not values.size or not np.isfinite(values).all():
                    return None
        return data
    except (OSError, KeyError, ValueError, TypeError, OverflowError):
        return None


def check_stats_recompute(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    cfg = DEFAULTS["stats_recompute"] | (cfg or {})
    if not snap.frames:
        return _skip("stats_recompute", "no readable frames")
    declared = _declared_stats(snap)
    if declared is None:
        if (snap.root / "meta" / "stats.json").is_file():
            verdict = _warn if len(snap.frames) < len(snap.episodes or []) else _fail
            return verdict(
                "stats_recompute", "invalid or incomplete numeric stats in meta/stats.json"
            )
        return _skip("stats_recompute", "meta/stats.json missing (informational)")
    mean_tol = cfg["mean_tolerance"]
    from tailor.stats import RunningStats

    drift_report = []
    for col in ("observation.state", "action"):
        stats = declared.get(col)
        if not stats or col not in next(iter(snap.frames.values())).columns:
            continue
        running = RunningStats()
        for idx in snap.frames:
            if (arr := snap.col_array(idx, col)) is not None:
                try:
                    running.update(arr)
                except ValueError:
                    return _fail("stats_recompute", f"{col}: inconsistent width at ep {idx}")
        if not running.count.size:
            return _fail("stats_recompute", f"{col}: no usable values")
        for stat_name in ("mean", "std", "min", "max"):
            actual = getattr(running, stat_name)
            decl = np.asarray(stats[stat_name], dtype=float)
            if decl.shape != actual.shape:
                return _fail("stats_recompute", f"{col}.{stat_name}: shape mismatch")
            scale = np.maximum(np.abs(decl), 1e-9)
            drift = float((np.abs(decl - actual) / scale).max())
            if drift > mean_tol:
                drift_report.append((col, stat_name, round(drift, 4)))
    if drift_report:
        # Partial samples can drift from global statistics. Unknown totals stay strict.
        total = (snap.info or {}).get("total_frames") or 0
        sampled = sum(len(df) for df in snap.frames.values())
        coverage = sampled / total if total else 1.0
        details = {"drift": drift_report[:10]}
        if coverage < cfg.get("coverage_threshold", 0.95):
            return _warn(
                "stats_recompute",
                f"declared stats drift beyond {mean_tol:.0%} of scale, but only "
                f"{sampled}/{total} frames sampled ({coverage:.0%}) — insufficient "
                f"coverage to attribute; rerun without --max-episodes",
                **details,
            )
        return _fail(
            "stats_recompute",
            f"declared stats drift beyond {mean_tol:.0%} of scale (recompute mismatch)",
            **details,
        )
    return _ok("stats_recompute")


def check_action_quality(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    cfg = DEFAULTS["action_quality"] | (cfg or {})
    if not snap.frames:
        return _skip("action_quality", "no readable frames")
    jump_sigma = cfg["jump_sigma"]

    action_stats = (_declared_stats(snap) or {}).get("action", {})
    range_edges = None
    if "min" in action_stats and "max" in action_stats:
        lo = np.asarray(action_stats["min"], dtype=float)
        hi = np.asarray(action_stats["max"], dtype=float)
        if lo.shape == hi.shape:
            margin = 0.01 * np.maximum(hi - lo, 1e-9)
            range_edges = lo + margin, hi - margin

    frozen_best: dict[int, int] = {}
    clipped_eps: list[int] = []
    jump_eps: list[int] = []
    for idx in sorted(snap.frames):
        actions = snap.col_array(idx, "action")
        if actions is None or len(actions) < 2:
            continue
        # frozen: longest run of identical consecutive action vectors
        deltas = np.abs(np.diff(actions, axis=0))
        longest = _longest_true_run((deltas == 0).all(axis=1))
        if longest >= cfg["frozen_frames"]:
            frozen_best[idx] = longest
        # Use declared limits. Sample minima and maxima would flag real movements.
        if range_edges is not None and range_edges[0].shape == actions.shape[1:]:
            at_edge = (actions <= range_edges[0]) | (actions >= range_edges[1])
            if any(_longest_true_run(column) >= cfg["clip_run"] for column in at_edge.T):
                clipped_eps.append(idx)
        # jumps: fraction of frame-to-frame deltas beyond k sigma
        sigma = np.maximum(actions.std(axis=0), 1e-9)
        if (deltas > jump_sigma * sigma).any(axis=1).mean() > cfg["jump_ratio"]:
            jump_eps.append(idx)

    findings: list[str] = []
    if frozen_best:
        findings.append(
            f"frozen runs in {len(frozen_best)} episode(s) "
            f"(worst: ep{max(frozen_best, key=frozen_best.__getitem__)}, "
            f"{max(frozen_best.values())} identical actions)"
        )
    if clipped_eps:
        findings.append(f"range-edge pegging in {len(clipped_eps)} episode(s)")
    if jump_eps:
        findings.append(f"sudden jumps beyond {jump_sigma} sigma in {len(jump_eps)} episode(s)")
    if findings:
        episodes = sorted(set(frozen_best) | set(clipped_eps) | set(jump_eps))
        return _warn(
            "action_quality",
            "; ".join(findings),
            findings=findings,
            # 'episodes' drives --from-check: these are the episodes whose
            # removal eliminates the finding
            episodes=episodes,
        )
    return _ok("action_quality")


def _video_keys(info: dict) -> list[str]:
    features = info.get("features")
    if not isinstance(features, dict):
        return []
    return [
        key
        for key, feat in features.items()
        if isinstance(feat, dict) and feat.get("dtype") == "video"
    ]


def _video_span(ep: dict, key: str) -> tuple[float, float] | None:
    start = ep.get(f"videos/{key}/from_timestamp")
    end = ep.get(f"videos/{key}/to_timestamp")
    if (
        isinstance(start, (int, float))
        and not isinstance(start, bool)
        and isinstance(end, (int, float))
        and not isinstance(end, bool)
        and math.isfinite(start)
        and math.isfinite(end)
        and 0 <= start < end
    ):
        return float(start), float(end)
    return None


def _stream_fps(stream: "av.VideoStream") -> float | None:
    """Container-declared fps, preferring average_rate over codec framerate."""
    rate = getattr(stream, "average_rate", None) or stream.codec_context.framerate
    if rate is None or rate <= 0:
        return None
    return float(rate)


def _stream_duration_s(
    stream: "av.VideoStream", container: "av.container.InputContainer"
) -> float | None:
    """Duration in seconds from the stream header, else the container header."""
    if stream.duration is not None and stream.time_base:
        return float(stream.duration * stream.time_base)
    if container.duration is not None:
        return float(container.duration) / 1_000_000.0
    return None


def _stream_start_s(stream: "av.VideoStream") -> float | None:
    """Presentation time of the first frame on the container's own timeline."""
    if stream.start_time is None or not stream.time_base:
        return None
    return float(stream.start_time * stream.time_base)


def _rotation_degrees(stream: "av.VideoStream") -> float | None:
    """Read display rotation from side data or legacy metadata, if present."""
    side = getattr(stream, "side_data", None) or {}
    matrix = side.get("displaymatrix")
    if matrix is not None:
        identity = (1, 0, 0, 0, 1, 0, 0, 0, 1)
        if tuple(matrix[:9]) == identity:
            return None
        return round(-math.degrees(math.atan2(matrix[3], matrix[0]))) % 360
    legacy = (getattr(stream, "metadata", None) or {}).get("rotate")
    if legacy is not None:
        try:
            deg = float(legacy) % 360
        except ValueError:
            return None
        return deg or None
    return None


def _interlaced(stream: "av.VideoStream") -> bool | None:
    """True when the stream is flagged interlaced; None when undeterminable."""
    fo = getattr(getattr(stream, "codec_context", None), "field_order", None)
    if fo is None:
        return None
    text = str(fo).upper()
    if text.isdigit():
        return int(text) not in (0, 1)  # FFmpeg: 0 unknown, 1 progressive
    return text not in ("NONE", "UNKNOWN", "PROGRESSIVE", "UNSPECIFIED")


def _duration_gap_ratio(frames: int, fps: float | None, duration_s: float | None) -> float | None:
    """Relative error between frame-count duration and the container header."""
    if not frames or fps is None or fps <= 0 or duration_s is None or duration_s <= 0:
        return None
    return abs(frames / fps - duration_s) / duration_s


class _VideoDirectoryScan:
    """Reuse a directory listing within a check, including for orphan detection."""

    def __init__(self) -> None:
        self._entries: dict[Path, dict[str, os.DirEntry[str]]] = {}

    def entries(self, directory: Path) -> dict[str, os.DirEntry[str]]:
        if directory not in self._entries:
            try:
                with os.scandir(directory) as entries:
                    self._entries[directory] = {entry.name: entry for entry in entries}
            except OSError as exc:
                if exc.errno not in (ENOENT, ENOTDIR, ELOOP):
                    raise
                self._entries[directory] = {}
        return self._entries[directory]

    def is_file(self, path: Path) -> bool:
        entry = self.entries(path.parent).get(path.name)
        if entry is None:
            return False
        # Use the listed type when available. DirEntry follows symlinks like
        # Path.is_file(), and only stats when the listed type is insufficient.
        try:
            return entry.is_file()
        except OSError as exc:
            if exc.errno == ELOOP:
                return False
            raise


def _video_storage_failure(name: str, error: OSError) -> CheckResult:
    return _fail(name, f"unable to verify video storage: {error}")


def _v2_video_path(root: Path, key: str, idx: int) -> Path:
    return root / "videos" / f"chunk-{idx // 1000:03d}" / key / f"episode_{idx:06d}.mp4"


def _v3_video_path(root: Path, key: str, chunk: int, file: int) -> Path:
    return root / "videos" / key / f"chunk-{chunk:03d}" / f"file-{file:03d}.mp4"


def check_video_files(
    snap: DatasetSnapshot,
    cfg: dict | None = None,
    *,
    on_progress: Callable[[str], None] | None = None,
) -> CheckResult:
    if snap.metadata_only:
        return _skip("video_files", "metadata-only run (use --full)")
    if snap.info is None or snap.episodes is None:
        return _skip("video_files", "info.json or episode metadata unreadable")
    keys = _video_keys(snap.info)
    if not keys:
        return _ok("video_files", "no video streams declared")
    try:
        return _check_video_files(snap, keys, on_progress)
    except OSError as exc:
        return _video_storage_failure("video_files", exc)


def _check_video_files(
    snap: DatasetSnapshot, keys: list[str], on_progress: Callable[[str], None] | None
) -> CheckResult:
    if not (snap.root / "videos").is_dir():
        return _fail("video_files", "videos/ missing for declared video streams")
    v3 = snap.v3
    missing: set[str] = set()
    expected: dict[Path, str] = {}
    scanned = _VideoDirectoryScan()
    referenced: dict[str, set[tuple[int, int]]] = {key: set() for key in keys}
    spans: dict[tuple[str, int, int], list[tuple[float, float]]] = {}
    problems: list[str] = []
    for ep in snap.episodes or ():
        for key in keys:
            path = _episode_video(snap, key, ep)
            if path is None:
                missing.add(f"{key}: unresolved shard pointer")
                continue
            expected[path] = key
            if v3:
                c, f = ep[f"videos/{key}/chunk_index"], ep[f"videos/{key}/file_index"]
                referenced[key].add((c, f))
                if span := _video_span(ep, key):
                    spans.setdefault((key, c, f), []).append(span)
                else:
                    problems.append(
                        f"{key} ep {ep.get('episode_index')}: invalid video timestamps "
                        "(expected finite 0 <= from_timestamp < to_timestamp)"
                    )
    for checked, (path, key) in enumerate(expected.items(), 1):
        if not scanned.is_file(path):
            missing.add(f"{key}: {path.relative_to(snap.root)}")
        if on_progress is not None and checked % 10_000 == 0:
            on_progress(f"video_files: checked {checked:,}/{len(expected):,} video paths")
    if missing:
        return _fail(
            "video_files", f"{len(missing)} video file(s) missing", missing=sorted(missing)[:10]
        )
    if v3:
        # Gaps can be deleted episodes. Overlapping ownership is always invalid.
        orphans: dict[str, list[str]] = {}
        backups: list[str] = []
        for key in keys:
            vdir = snap.root / "videos" / key
            for chunk in sorted(scanned.entries(vdir)):
                if not chunk.startswith("chunk-"):
                    continue
                for name in sorted(scanned.entries(vdir / chunk)):
                    if not (name.startswith("file-") and name.endswith(".mp4")):
                        continue
                    shard = (vdir / chunk / name).relative_to(snap.root)
                    try:
                        c = int(chunk.removeprefix("chunk-"))
                    except ValueError:
                        problems.append(f"{key}: {shard} (unparsable name)")
                        continue
                    if match := _BACKUP_NAME.fullmatch(name):
                        # Only a backup of a shard the metadata references is
                        # harmless; otherwise the name explains nothing.
                        if (c, int(match[1])) in referenced[key]:
                            backups.append(str(shard))
                        else:
                            problems.append(f"{key}: {shard} (unparsable name)")
                        continue
                    try:
                        f = int(name.removeprefix("file-").removesuffix(".mp4"))
                    except ValueError:
                        problems.append(f"{key}: {shard} (unparsable name)")
                        continue
                    if (c, f) not in referenced[key]:
                        orphans.setdefault(key, []).append(str(shard))
                        problems.append(f"{key}: orphan shard {shard}")
        overlaps: list[str] = []
        gaps: list[str] = []
        for (key, c, f), iv in spans.items():
            iv.sort()
            for (a1, b1), (a2, b2) in pairwise(iv):
                if a2 < b1 - 1e-6:
                    overlaps.append(
                        f"{key} chunk-{c:03d}/file-{f:03d}: "
                        f"[{a1:.1f},{b1:.1f}) overlaps [{a2:.1f},{b2:.1f})"
                    )
                elif a2 > b1 + 1e-6:
                    gaps.append(
                        f"{key} chunk-{c:03d}/file-{f:03d}: gap {a2 - b1:.1f}s at {b1:.1f}s"
                    )
        if problems or overlaps:
            return _fail(
                "video_files",
                f"{len(problems) + len(overlaps)} video shard pointer problem(s)",
                problems=(problems + overlaps)[:20],
                **({"orphans": orphans} if orphans else {}),
                gaps=gaps[:20],
                backups=backups[:20],
            )
        warnings = []
        if gaps:
            warnings.append(
                f"{len(gaps)} unreferenced span(s) inside shared shards (deleted episodes?)"
            )
        if backups:
            warnings.append(f"{len(backups)} unreferenced backup(s) of referenced shards")
        if warnings:
            return _warn(
                "video_files",
                "; ".join(warnings),
                gaps=gaps[:20],
                backups=backups[:20],
            )
    return _ok("video_files", f"{len(keys)} stream(s)")


def _episode_video(snap: DatasetSnapshot, key: str, ep: dict) -> Path | None:
    if not snap.v3:
        return _v2_video_path(snap.root, key, ep.get("episode_index", -1))
    c, f = ep.get(f"videos/{key}/chunk_index"), ep.get(f"videos/{key}/file_index")
    return (
        _v3_video_path(snap.root, key, c, f) if isinstance(c, int) and isinstance(f, int) else None
    )


def _videos(
    snap: DatasetSnapshot, keys: list[str], ids: set[int] | None = None
) -> dict[tuple[str, Path], list[dict]]:
    groups: dict[tuple[str, Path], list[dict]] = {}
    for key in keys:
        for ep in snap.episodes or ():
            if ids is not None and ep.get("episode_index") not in ids:
                continue
            if (path := _episode_video(snap, key, ep)) is not None:
                groups.setdefault((key, path), []).append(ep)
    scan = _VideoDirectoryScan()
    return {k: group for k, group in groups.items() if scan.is_file(k[1])}


def _video_inputs(snap: DatasetSnapshot, name: str) -> list[str] | CheckResult:
    if snap.metadata_only:
        return _skip(name, "metadata-only run (use --full)")
    try:
        if not (snap.root / "videos").is_dir():
            return _skip(name, "videos/ not on disk")
    except OSError as exc:
        return _video_storage_failure(name, exc)
    if name == "video_content" and snap.info is None:
        return _skip(name, "info.json unreadable")
    if name != "video_content" and not snap.readable:
        return _skip(name, "info.json or episode metadata unreadable")
    if not (keys := _video_keys(snap.info or {})):
        return _ok(name, "no video streams declared")
    try:
        import av  # noqa: F401
    except ImportError:
        return _skip(name, "PyAV not installed (pip install av)")
    return keys


def _probes[T](
    snap: DatasetSnapshot, keys: list[str], probe: Callable[[Path], T]
) -> Iterable[tuple[str, str, Path, list[dict], T | Exception]]:
    from concurrent.futures import ThreadPoolExecutor

    groups = _videos(snap, keys)
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        results = pool.map(partial(_safe_probe, probe), (path for _, path in groups))
        for ((key, path), episodes), result in zip(groups.items(), results, strict=True):
            label = path.name if snap.v3 else f"ep {episodes[0].get('episode_index', -1)}"
            yield key, label, path, episodes, result


def check_video_streams(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    cfg = DEFAULTS["video_streams"] | (cfg or {})
    keys = _video_inputs(snap, "video_streams")
    if isinstance(keys, CheckResult):
        return keys
    import av

    assert snap.info is not None
    tolerance = cfg["frame_tolerance"]

    def _probe(path: Path) -> ProbeResult:
        # Prefer the header. Packet counts can differ from frames for B-frame streams.
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            nb = int(getattr(stream, "frames", 0) or 0)
            frames = nb if nb > 0 else sum(1 for p in container.demux(video=0) if p.dts is not None)
            w, h = stream.codec_context.width, stream.codec_context.height
            fps = _stream_fps(stream)
            duration = _stream_duration_s(stream, container)
            interlaced = _interlaced(stream)
            rotation = _rotation_degrees(stream)
            start = _stream_start_s(stream)
        return frames, w, h, fps, duration, interlaced, rotation, start

    problems: list[str] = []
    outside: list[dict] = []
    misaligned: list[dict] = []
    try:
        jobs = list(_probes(snap, keys, _probe))
    except OSError as exc:
        return _video_storage_failure("video_streams", exc)
    for key, label, _path, episodes, result in jobs:
        expected = sum(ep.get("length", 0) for ep in episodes)
        file_episodes = sorted(_episode_ids(ep.get("episode_index") for ep in episodes))
        # Episode timestamps address the container's own timeline: a v2 file
        # is one episode from frame 0; a v3 shard carries declared windows.
        starts = [span[0] for ep in episodes if (span := _video_span(ep, key)) is not None]
        declared_start: float | None = min(starts) if (snap.v3 and starts) else None
        if not snap.v3:
            declared_start = 0.0
            episodes = []
        feature = snap.info["features"][key]
        shape = feature.get("shape", [])
        if isinstance(result, Exception):
            problems.append(f"{key}: {label} video undecodable")
            continue
        frames, w, h, fps, duration, interlaced, rotation, start = result
        # v3 shards can retain the frames of deleted episodes, so a surplus is legal.
        if frames + tolerance < expected or (not episodes and frames - expected > tolerance):
            problems.append(f"{key} {label}: {frames} frames vs {expected} episode frames")
        # The timeline is absolute: a stream may start after zero (mp4 edit list).
        base = start or 0.0
        length = duration if duration and duration > 0 else (frames / fps if fps else None)
        timeline_end = None if length is None else base + length
        # Frame k of an episode sits at from_timestamp + k/fps on the reader's
        # clock. When the container presents its first frame later than that,
        # every frame lags the action and state data (or the official reader
        # raises on its 1e-4 s tolerance). A stream starting earlier is legal:
        # deleted leading episodes leave the same signature.
        if (
            start is not None
            and declared_start is not None
            and start - declared_start > cfg["start_time_tol"]
        ):
            problems.append(
                f"{key} {label}: first frame at {start:g}s but episode timestamps "
                f"start at {declared_start:g}s"
            )
            misaligned.append(
                {
                    "camera": key,
                    "video": str(_path.relative_to(snap.root)),
                    "stream_start_s": start,
                    "declared_start_s": declared_start,
                    "episodes": file_episodes,
                }
            )
        # End tolerance never excuses a segment starting beyond the stream.
        slack = (tolerance / fps if fps else 0.0) + 1e-6
        for ep in episodes:
            span = _video_span(ep, key)
            if span is None or timeline_end is None:
                continue
            a, b = span
            if a < timeline_end and b <= timeline_end + slack:
                continue
            idx = ep.get("episode_index")
            problems.append(
                f"{key} {label} ep {idx}: video span [{a:g}, {b:g})s "
                f"outside stream duration {timeline_end:g}s"
            )
            if type(idx) is int and idx >= 0:
                outside.append(
                    {
                        "episode": idx,
                        "camera": key,
                        "video": str(_path.relative_to(snap.root)),
                        "start_s": a,
                        "end_s": b,
                        "duration_s": timeline_end,
                    }
                )
        if len(shape) >= 2 and (h, w) != (shape[0], shape[1]):
            problems.append(f"{key} {label}: {w}x{h} vs declared {shape[1]}x{shape[0]}")
        # declared fps (info.json features) vs container fps: a silent unit
        # or profile mismatch breaks timestamp reconstruction downstream
        declared_fps = feature.get("fps")
        if (
            fps
            and declared_fps
            and abs(fps - declared_fps) > max(cfg["fps_rel_tol"] * declared_fps, 0.5)
        ):
            problems.append(
                f"{key} {label}: container {fps:g} fps vs declared {declared_fps:g} fps"
            )
        # frames/fps vs header duration: a header claiming far more than the
        # file decodes to means the recording was cut off before finalising
        gap = _duration_gap_ratio(frames, fps, duration)
        if gap is not None and gap > cfg["duration_tol"]:
            problems.append(
                f"{key} {label}: decodes to ~{frames / (fps or 1):.1f}s but header "
                f"says {duration:.1f}s ({gap:.0%} truncated)"
            )
        if rotation:
            problems.append(
                f"{key} {label}: rotation {rotation:g}° metadata (players rotate, loaders don't)"
            )
        if interlaced:
            problems.append(f"{key} {label}: interlaced stream (loaders assume progressive)")
    if problems:
        details: dict[str, Any] = {"problems": problems[:10]}
        # A container-wide error alone cannot identify which episodes to remove,
        # but an overrunning or time-shifted file implicates every episode it serves.
        hit = {item["episode"] for item in outside}
        for item in misaligned:
            hit.update(item["episodes"])
        if hit:
            details["episodes"] = sorted(hit)
        if misaligned:
            details["start_offset"] = misaligned
        if outside:
            details["outside_video"] = outside
        return _fail("video_streams", f"{len(problems)} stream problem(s)", **details)
    return _ok("video_streams", f"{len(keys)} stream(s) probed")


def _safe_probe[T](probe: Callable[[Path], T], path: Path) -> T | Exception:
    try:
        return probe(path)
    except Exception as e:  # undecodable container must fail the check, not the run
        return e


def _decode_edge_frames(
    path: Path, head: int, tail: int, fps_hint: float | None
) -> tuple[list[bool], list[bool]]:
    """Return black-frame flags for the head and tail of a video."""
    from collections import deque
    from itertools import islice

    import av

    def black(frame: "av.VideoFrame") -> bool:
        gray = frame.reformat(format="gray").to_ndarray()
        return bool(np.count_nonzero(gray < BLACK_DARK_LEVEL) >= BLACK_DARK_FRAC * gray.size)

    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        frames = container.decode(stream)
        head_flags = [black(frame) for frame in islice(frames, head)]
        if not tail:
            return head_flags, []
        if len(head_flags) < head:
            return head_flags, head_flags[-tail:]
        duration = _stream_duration_s(stream, container)
        fps = fps_hint or _stream_fps(stream) or 30.0
        target = duration - tail / fps if duration else 0
        window = deque(head_flags, maxlen=tail)
        if target > head / fps:
            container.seek(int(target * 1_000_000))
            frames = container.decode(stream)
            # On small videos defer grayscale conversion until the final
            # window is known. Bound retained pixel storage for HD cameras.
            if 0 < stream.width * stream.height * tail * 4 <= 32 * 1024**2:
                closing = deque(frames, maxlen=tail)
                return head_flags, [black(frame) for frame in closing]
            window.clear()
        window.extend(black(frame) for frame in frames)
        return head_flags, list(window)
    finally:
        container.close()


def check_video_black(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    """Decode only opening and closing frames to detect black edges."""
    cfg = DEFAULTS["video_black"] | (cfg or {})
    keys = _video_inputs(snap, "video_black")
    if isinstance(keys, CheckResult):
        return keys
    head = int(cfg["head_frames"])
    tail = int(cfg["tail_frames"])
    dark_share = float(cfg["dark_share"])
    problems: list[str] = []
    try:
        for key, label, _, _, result in _probes(
            snap, keys, lambda p: _decode_edge_frames(p, head, tail, None)
        ):
            if isinstance(result, Exception):
                problems.append(f"{key}: {label} undecodable")
                continue
            for side, flags in zip(("opening", "closing"), result, strict=True):
                if flags and sum(flags) / len(flags) >= dark_share:
                    problems.append(
                        f"{key} {label}: black {side} ({sum(flags)}/{len(flags)} frames)"
                    )
    except OSError as exc:
        return _video_storage_failure("video_black", exc)
    if problems:
        return _fail(
            "video_black", f"{len(problems)} black-edge problem(s)", problems=problems[:10]
        )
    if not tail:
        return _ok("video_black", f"{len(keys)} stream(s), openings not black (tail_frames=0)")
    return _ok("video_black", f"{len(keys)} stream(s), edges not black")


def _decode_content_measures(
    path: Path,
    gray_width: int = 64,
    *,
    flicker: bool = False,
    intervals: list[tuple[float, float]] | None = None,
) -> dict | None:
    """Measure brightness, repeats, sharpness and optional flicker on selected frames."""
    import av

    try:
        container = av.open(str(path))
    except Exception:
        return None
    with container:
        stream = container.streams.video[0]
        # Keep global blur sampling phase and the predecessor frame for
        # freeze detection. If presentation times are not on a regular grid,
        # redo the ordinary sequential pass with its original frame numbering.
        rate = _stream_fps(stream) if intervals else None
        if intervals and rate and stream.start_time == 0 and stream.frames and stream.duration:
            duration = _stream_duration_s(stream, container)
            if duration and abs(duration * rate - stream.frames) < 0.01:
                try:
                    out: dict[str, list] = {}
                    for window in _merged_intervals(intervals, rate):
                        part = _measure_window(container, stream, window, rate, gray_width, flicker)
                        for key, values in part.items():
                            out.setdefault(key, []).extend(values)
                    return out
                except (ValueError, OverflowError, OSError, av.error.FFmpegError):
                    return _decode_content_measures(path, gray_width, flicker=flicker)
        return _measure_frames(_sequential_frames(container, stream), gray_width, flicker)
    return None


def _sequential_frames(container: Any, stream: Any) -> Iterable[tuple[int, Any, float]]:
    t0 = None
    t = 0.0
    for i, frame in enumerate(container.decode(stream)):
        if frame.time is None:
            t = t + 1 / 30 if i else 0.0
        else:
            if t0 is None:
                t0 = frame.time
            t = frame.time - t0
        yield i, frame, t


def _merged_intervals(
    intervals: list[tuple[float, float]], rate: float
) -> Iterable[tuple[float, float]]:
    """Avoid another seek for short gaps, and never duplicate predecessor frames."""
    ordered = sorted(intervals)
    start, stop = ordered[0]
    for a, b in ordered[1:]:
        if a > stop + max(1.0, 2 / rate):
            yield start, stop
            start, stop = a, b
        else:
            stop = max(stop, b)
    yield start, stop


def _measure_window(
    container: Any,
    stream: Any,
    window: tuple[float, float],
    rate: float,
    gray_width: int,
    flicker: bool,
) -> dict:
    start, stop = window
    first = max(0, math.ceil((start - 1e-6) * rate) - 1)
    last = min(stream.frames, math.ceil((stop - 1e-6) * rate))
    if first >= last:
        raise ValueError("window outside stream")
    if first:
        container.seek(int(first / rate * 1_000_000), backward=True)

    def selected() -> Iterable[tuple[int, Any, float]]:
        expected = first
        for frame in container.decode(stream):
            pts = frame.time
            if pts is None or not math.isfinite(pts):
                raise ValueError("missing PTS")
            idx = round(pts * rate)
            if idx < first and expected == first:
                continue
            if idx != expected or abs(pts * rate - idx) > 1e-5:
                raise ValueError("irregular frame grid")
            yield idx, frame, pts
            expected += 1
            if expected == last:
                return
        raise ValueError("short decode")

    return _measure_frames(selected(), gray_width, flicker)


def _measure_frames(
    frames: Iterable[tuple[int, Any, float]], gray_width: int, flicker: bool
) -> dict:
    fields = ["t", "mean", "std", "dark", "mad", "ident", "exact", "lap_t", "lap", "lap99"]
    if flicker:
        fields.extend(("flicker_t", "flicker_luma"))
    out: dict[str, list] = {field: [] for field in fields}
    previous: np.ndarray | None = None
    for i, fr, t in frames:
        pts = fr.time
        aw = max(16, min(gray_width, fr.width - fr.width % 2))
        h2 = max(2, int(round(fr.height * aw / fr.width / 2) * 2))
        g = fr.reformat(width=aw, height=h2, format="gray").to_ndarray()
        g16 = g.astype(np.int16)
        if flicker:
            out["flicker_t"].append(t if pts is not None else float("nan"))
            out["flicker_luma"].append(quadrant_means(g))
        out["t"].append(t)
        out["mean"].append(float(g.mean()))
        out["std"].append(float(g.std()))
        out["dark"].append(float((g < BLACK_DARK_LEVEL).mean()))
        diff = (
            np.abs(g16 - previous) if previous is not None and previous.shape == g.shape else None
        )
        out["mad"].append(float(diff.mean() / 255) if diff is not None else float("nan"))
        out["ident"].append(
            diff is not None and bool(np.count_nonzero(diff > 2) <= 0.0005 * g.size)
        )
        out["exact"].append(diff is not None and not diff.any())
        previous = g16
        if i % BLUR_EVERY == 0:
            f = g.astype(np.float32)
            lap = (
                np.roll(f, 1, 0) + np.roll(f, -1, 0) + np.roll(f, 1, 1) + np.roll(f, -1, 1) - 4 * f
            )
            core = lap[1:-1, 1:-1]
            out["lap_t"].append(t)
            out["lap"].append(float(core.var()))
            # Even mostly flat scenes retain some sharp edges when in focus.
            out["lap99"].append(float(np.percentile(np.abs(core), 99)))
    return out


def _true_runs(t: "np.ndarray", flags: "np.ndarray", min_len: float) -> list[tuple[float, float]]:
    """[(start, end)] for consecutive-True stretches lasting ≥ min_len seconds."""
    # Duration is measured between observed frames. Include the next boundary if present.
    return [
        (float(t[a]), float(t[min(b, len(flags) - 1)]))
        for a, b in _runs(flags)
        if t[b - 1] - t[a] >= min_len
    ]


def _content_problems(measures: dict, cfg: dict, *, spans: list[dict] | None = None) -> list[str]:
    """Content-level problems in one decoded segment (seconds + reason)."""
    cfg = DEFAULTS["video_content"] | cfg
    t = np.asarray(measures["t"], dtype=float)
    if len(t) < 2:
        return []
    problems: list[str] = []
    dt = float(np.median(np.diff(t)))
    dur = float(t[-1]) + dt

    def record(kind: str, start: float, end: float, message: str) -> None:
        problems.append(message)
        if spans is not None:
            spans.append({"kind": kind, "start_s": start, "end_s": end, "message": message})

    dark = np.asarray(measures["dark"], dtype=float) >= 0.98
    std = np.asarray(measures["std"], dtype=float)
    mean = np.asarray(measures["mean"], dtype=float)
    ident = np.asarray(measures["ident"], dtype=bool)
    exact = np.asarray(measures["exact"], dtype=bool)
    # Require a quarter of near-identical frames to repeat exactly. Edge holds
    # may be intentional. Use the nearest edge, preferring prefix on ties.
    edge = float(cfg["frozen_edge_s"])
    for a, b in _true_runs(t, ident, float(cfg["frozen_min_s"])):
        left, right = t.searchsorted([a, b])
        if right > left and exact[left:right].mean() >= 0.25:
            pos = "prefix" if a <= dur - b else "suffix"
            if min(a, dur - b) > edge:
                pos = "mid"
            kind = f"frozen[{pos}]"
            record(kind, a, b, f"{kind} {b - a:.1f}s from {a:.1f}s (repeated frames)")
    # Gradual dimming often indicates wrist-camera occlusion. Require a lit onset.
    onset = float(cfg["black_onset"])
    for a, b in _true_runs(t, dark, 0.5):
        if not (a > 0.5 and b < dur - 0.5):
            continue
        pre = mean[t.searchsorted(a - 0.5) : t.searchsorted(a)]
        if len(pre) and float(np.median(pre)) < onset:
            continue
        record("black", a, b, f"black {b - a:.1f}s from {a:.1f}s (mid-file)")
    # flat frame while lit: lens covered / featureless scene
    lit = mean[~dark]
    norm = float(np.median(lit)) if len(lit) else 0.0
    cover = (std < 8.0) & (mean < 0.7 * norm) & ~dark if norm else np.zeros(len(t), bool)
    for a, b in _true_runs(t, cover, float(cfg["flat_min_s"])):
        record("covered", a, b, f"covered {b - a:.1f}s from {a:.1f}s (flat and dark: lens blocked)")
    over = (mean > 245.0) & (std < 10.0)
    for a, b in _true_runs(t, over, 1.0):
        record("overexposed", a, b, f"overexposed {b - a:.1f}s from {a:.1f}s (washed out)")
    # Sharp edges can survive a flat close-up. Require persistent loss across the segment.
    lap99 = np.asarray(measures.get("lap99") or [], dtype=float)
    if len(lap99):
        soft_frac = float((lap99 < float(cfg["blur_p99"])).mean())
        if soft_frac >= float(cfg["blur_cover"]):
            message = f"no sharp edges in {soft_frac:.0%} of frames (defocus / dirty lens)"
            record("blur", 0.0, dur, message)
    return problems


def _segment(m: dict, start: float, stop: float) -> dict:
    """Slice before NumPy conversion to avoid a full-shard copy per episode."""

    def window(times: list[float]) -> slice:
        return slice(bisect_left(times, start - 1e-6), bisect_left(times, stop - 1e-6))

    frames = window(m["t"])
    if frames.start >= frames.stop:
        return {}
    seg = {k: m[k][frames] for k in ("mean", "std", "dark", "ident", "exact")}
    seg["t"] = [t - start for t in m["t"][frames]]
    seg["lap99"] = m["lap99"][window(m["lap_t"])]
    if "flicker_luma" in m:
        seg["flicker_t"] = [t - start for t in m["flicker_t"][frames]]
        seg["flicker_luma"] = m["flicker_luma"][frames]
    return seg


def check_video_content(
    snap: DatasetSnapshot,
    cfg: dict | None = None,
    *,
    cache_dir: Path | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> CheckResult:
    """Opt-in content screening of decoded frames, with optional flicker detection."""
    if not cfg and not snap.metadata_only:
        return _skip("video_content", "full-decode check; enable via a profile entry")
    keys = _video_inputs(snap, "video_content")
    if isinstance(keys, CheckResult):
        return keys
    cfg = DEFAULTS["video_content"] | (cfg or {})
    ep_indices = (
        snap.sampled_ids
        if snap.sampled_ids is not None
        else (set(snap.frames) if snap.frames else None)
    )
    try:
        groups = _videos(snap, keys, ep_indices)
    except OSError as exc:
        return _video_storage_failure("video_content", exc)
    if not groups:
        return _skip("video_content", "no present video segments to decode")
    if cache_dir is not None:
        from tailor.video_cache import cached_measures, validate_directory

        validate_directory(cache_dir, snap.root)
    scan_flicker = cfg["flicker_enabled"]
    n_segments = sum(map(len, groups.values()))
    problems: list[str] = []
    issues: list[dict] = []
    flicker_hits: list[dict[str, Any]] = []
    ignored_positions = set(cfg["frozen_ignore"])
    frozen_counts = {"prefix": 0, "suffix": 0, "mid": 0}
    ignored = 0
    flicker_scanned = 0
    for (key, path), episodes in sorted(groups.items(), key=lambda item: item[0][1]):
        spans_by_episode = [_video_span(ep, key) if snap.v3 else None for ep in episodes]
        intervals = [iv for iv in spans_by_episode if iv] if snap.sampled_ids is not None else None
        decode = partial(
            _decode_content_measures, flicker=scan_flicker, intervals=intervals or None
        )
        if cache_dir is not None:
            variant = (BLUR_EVERY, BLACK_DARK_LEVEL, scan_flicker, intervals or None)
            decode = partial(
                cached_measures,
                directory=cache_dir,
                variant=variant,
                decode=decode,
                progress=on_progress,
            )
        m = _safe_probe(decode, path)
        if isinstance(m, dict) and any(b1 < a1 for a1, b1 in pairwise(m["t"])):
            m = ValueError("nonmonotonic presentation timestamps")
        for ep, interval in zip(episodes, spans_by_episode, strict=True):
            idx = ep.get("episode_index", -1)
            label = f"{path.name} ep {idx}" if snap.v3 else f"ep {idx}"
            a, b = interval or (None, None)
            location = {
                "camera": key,
                "episode": idx,
                "video": str(path.relative_to(snap.root)),
                "video_offset_s": a or 0.0,
            }
            if not isinstance(m, dict) or not m["t"]:
                issues.append({**location, "kind": "undecodable", "message": "undecodable"})
                problems.append(f"{key}: {label} undecodable")
                continue
            seg = m
            if interval is not None:
                seg = _segment(m, *interval)
            if snap.v3 and (interval is None or not seg):
                kind = "timestamps" if interval is None else "empty"
                reason = (
                    "invalid video timestamps"
                    if interval is None
                    else f"no decoded frames in [{a:g}, {b:g})s"
                )
                issues.append({**location, "kind": kind, "message": reason})
                problems.append(f"{key} {label}: {reason}")
                continue
            defects: list[dict] = []
            _content_problems(seg, cfg, spans=defects)
            for defect in defects:
                kind = defect["kind"]
                if kind.startswith("frozen["):
                    pos = kind[7:-1]
                    frozen_counts[pos] += 1
                    if pos in ignored_positions:
                        ignored += 1
                        continue
                problems.append(f"{key} {label}: {defect['message']}")
                issues.append({**location, **defect})
            if scan_flicker:
                spans, windows = detect_flicker(
                    np.asarray(seg["flicker_t"]),
                    np.asarray(seg["flicker_luma"]),
                    min_hz=cfg["flicker_min_hz"],
                    min_rms=cfg["flicker_min_rms"],
                    window_s=cfg["flicker_window_s"],
                )
                flicker_scanned += bool(windows)
                flicker_hits.extend(location | span.as_dict() for span in spans)
    details: dict[str, Any] = {"frozen_by_position": frozen_counts, "issues": issues}
    if ignored:
        details["frozen_ignored"] = ignored
    if scan_flicker:
        details.update(
            flicker=flicker_hits,
            flicker_count=len(flicker_hits),
            flicker_segments_scanned=flicker_scanned,
            flicker_segments_unassessed=n_segments - flicker_scanned,
        )
    if problems:
        msg = f"{len(problems)} content problem(s)"
        return _fail("video_content", msg, problems=problems[:10], **details)
    if flicker_hits:
        first = flicker_hits[0]
        msg = (
            f"{len(flicker_hits)} suspected flicker span(s); "
            f"{first['camera']} ep {first['episode']} "
            f"{first['start_s']:.2f}-{first['end_s']:.2f}s ({first['frequency_hz']:.2f} Hz)"
        )
        return _warn("video_content", msg, **details)
    msg = f"{n_segments} segment(s) scanned"
    if scan_flicker and not flicker_scanned:
        msg = "other content checks passed; flicker unassessed (no usable sampling window)"
    elif ignored:
        msg += f"; {ignored} edge stall(s) ignored per profile"
    else:
        msg += ", content clean"
    return _ok("video_content", msg, **details)


def check_video_sync(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    """Compare camera coverage durations. File-local offsets have independent origins."""
    cfg = DEFAULTS["video_sync"] | (cfg or {})
    if snap.info is None or snap.episodes is None:
        return _skip("video_sync", "info.json or episode metadata unreadable")
    if not snap.v3:
        return _skip(
            "video_sync",
            "v2.x stores no per-camera timestamps in metadata (videos are cut per episode)",
        )
    keys = _video_keys(snap.info)
    if len(keys) < 2:
        return _ok("video_sync", "single video stream, nothing to sync")
    tolerance = cfg["tolerance"]
    problems: list[tuple] = []
    for ep in snap.episodes:
        idx = ep.get("episode_index")
        durations = []
        for key in keys:
            if span := _video_span(ep, key):
                durations.append(span[1] - span[0])
            else:
                problems.append((idx, key, "missing or invalid camera timestamps"))
        if len(durations) > 1 and (spread := max(durations) - min(durations)) > tolerance:
            problems.append((idx, f"camera duration spread {spread:.3f}s > {tolerance:.3f}s"))
    if problems:
        episodes = sorted({p[0] for p in problems if isinstance(p[0], int)})
        return _warn(
            "video_sync",
            f"{len(episodes)} episode(s) with missing, invalid, or unequal camera durations",
            problems=problems[:10],
            episodes=episodes,
        )
    return _ok("video_sync", f"{len(keys)} camera durations agree within {tolerance:.3f}s")


def check_zero_variance(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    cfg = DEFAULTS["zero_variance"] | (cfg or {})
    if not snap.frames:
        return _skip("zero_variance", "no readable frames")
    eps = cfg["eps"]
    flat: list[tuple[int, str, int]] = []
    for idx in sorted(snap.frames):
        for col in ("observation.state", "action"):
            arr = snap.col_array(idx, col)
            if arr is not None:
                flat.extend((idx, col, int(dim)) for dim in np.flatnonzero(arr.std(axis=0) < eps))
    if flat:
        return _warn(
            "zero_variance",
            f"{len(flat)} dim(s) never move (std < {eps:g}): normalization would divide by zero",
            dims=flat[:10],
            episodes=sorted({t[0] for t in flat}),
        )
    return _ok("zero_variance")


def check_schema_consistency(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if len(snap.frames) < 2:
        return _skip("schema_consistency", "need >=2 readable episodes to compare")
    problems = []
    frames = iter(sorted(snap.frames.items()))
    ref_idx, ref = next(frames)
    ref_cols = list(ref.columns)
    ref_dtypes = {c: str(ref[c].dtype) for c in ref_cols}
    for idx, df in frames:
        if list(df.columns) != ref_cols:
            missing = [c for c in ref_cols if c not in df.columns]
            extra = [c for c in df.columns if c not in ref_cols]
            problems.append((idx, "columns", f"missing={missing[:3]} extra={extra[:3]}"))
            continue
        for col, ref_dt in ref_dtypes.items():
            if str(df[col].dtype) != ref_dt:
                problems.append((idx, col, f"{df[col].dtype} vs {ref_dt} in ep {ref_idx}"))
    if problems:
        return _fail(
            "schema_consistency",
            f"{len(problems)} schema drift(s) across episodes",
            problems=problems[:10],
        )
    return _ok("schema_consistency")


def check_frame_continuity(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if not snap.frames:
        return _skip("frame_continuity", "no readable frames")
    # three defect classes with different repairs; order = report order
    by_class: dict[str, list[tuple[int, str]]] = {
        "length_mismatch": [],  # rows vs declared episode length
        "reordering": [],  # complete but stored out of order (a permutation)
        "holes": [],  # frame_index values genuinely missing
    }
    declared = {ep.get("episode_index"): ep.get("length") for ep in (snap.episodes or [])}
    for idx, df in sorted(snap.frames.items()):
        n = len(df)
        if idx in declared and declared[idx] is not None and n != declared[idx]:
            by_class["length_mismatch"].append(
                (idx, f"{n} rows vs declared length {declared[idx]}")
            )
            continue
        if "frame_index" not in df:
            continue
        fi = np.asarray(df["frame_index"])
        if fi.dtype.kind not in "iu":
            by_class["holes"].append((idx, "frame_index must contain integers"))
            continue
        expected = np.arange(fi.size)
        if np.array_equal(fi, expected):
            continue
        if np.array_equal(np.sort(fi), expected):
            message = (
                "rows stored out of order (complete, sortable by frame_index); "
                "consumers reading by row position get shuffled frames"
            )
            by_class["reordering"].append((idx, message))
        else:
            first = int(np.flatnonzero(fi != expected)[0])
            by_class["holes"].append((idx, f"frame_index has holes (first at {first})"))
    problems = [item for items in by_class.values() for item in items]
    if problems:
        parts = [f"{len(v)} {k}" for k, v in by_class.items() if v]
        return _fail(
            "frame_continuity",
            f"continuity problems: {', '.join(parts)}",
            problems=problems[:10],
            episodes=_episode_ids(p[0] for p in problems),
        )
    return _ok("frame_continuity")


def check_index_column(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    """Check global indices against declared lengths, including unsampled offsets."""
    if not snap.episodes:
        return _skip("index_column", "episode metadata unreadable")
    has_cols = bool(snap.frames) and all(
        "index" in df and "frame_index" in df for df in snap.frames.values()
    )
    no_rows = (
        "index/frame_index column absent from sampled frames"
        if snap.frames
        else "no readable frames"
    )
    if not has_cols and not snap.v3:
        return _skip("index_column", no_rows)

    window_problems: list[tuple[int, str]] = []
    row_problems: list[tuple[int, str]] = []
    offset = checked = 0
    for ep in sorted(snap.episodes, key=lambda e: e.get("episode_index", -1)):
        idx = ep.get("episode_index")
        if not isinstance(idx, int):
            break
        df = snap.frames.get(idx)
        length = ep.get("length")
        if length is None:
            if df is None:
                break  # Later episodes have no reliable anchor.
            length = len(df)
        base, offset = offset, offset + int(length)
        if snap.v3:
            start, stop = ep.get("dataset_from_index"), ep.get("dataset_to_index")
            if type(start) is not int or type(stop) is not int or (start, stop) != (base, offset):
                msg = f"declared window [{start},{stop}) must equal [{base},{offset})"
                window_problems.append((idx, msg))
        if not has_cols or df is None or not len(df):
            continue
        indices, actual = np.asarray(df["frame_index"]), np.asarray(df["index"])
        if indices.dtype.kind not in "iu" or actual.dtype.kind not in "iu":
            row_problems.append((idx, "index and frame_index must contain integers"))
            continue
        checked += len(df)
        mismatches = actual != base + indices
        if bad := int(mismatches.sum()):
            first = int(mismatches.argmax())
            msg = (
                f"{bad}/{len(df)} rows ({bad / len(df):.1%}) index != "
                f"episode_offset + frame_index (first at row {first})"
            )
            row_problems.append((idx, msg))
    if problems := window_problems + row_problems:
        reasons = []
        if window_problems:
            reasons.append(f"{len(window_problems)} invalid episode window(s)")
        if row_problems:
            reasons.append(f"{len(row_problems)} episode(s) with mislabeled index column")
        return _fail(
            "index_column",
            "; ".join(reasons),
            problems=problems[:10],
            episodes=sorted({idx for idx, _ in row_problems}),
        )
    if not has_cols:
        return _skip("index_column", no_rows)
    if not checked:
        return _skip("index_column", "no anchored episodes to check")
    return _ok("index_column", f"{checked} sampled rows match episode_offset + frame_index")


def check_training_readiness(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if snap.episodes is None:
        return _skip("training_readiness", "episode metadata unreadable")
    chunk_size = (cfg or {}).get("chunk_size")
    if not chunk_size:
        return _skip(
            "training_readiness",
            "configure training_readiness.chunk_size (your policy's action horizon) to enable",
        )
    lengths = [ep.get("length", 0) for ep in snap.episodes]
    too_short = [
        ep.get("episode_index") for ep in snap.episodes if ep.get("length", 0) <= chunk_size
    ]
    min_len = min(lengths, default=0)
    if too_short:
        return _fail(
            "training_readiness",
            f"{len(too_short)} episode(s) shorter than chunk_size={chunk_size}+1; "
            "ACT/diffusion sampling would crash or pad",
            too_short=too_short[:10],
            min_length=min_len,
            episodes=_episode_ids(too_short),
        )
    return _ok("training_readiness", f"min episode length {min_len} > chunk_size {chunk_size}")


def check_portability(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if snap.metadata_only:
        return _skip("portability", "metadata-only run; dataset tree not scanned")
    if not snap.root.is_dir():
        return _skip("portability", "dataset root unreadable")
    problems = [
        f"symlink: {p.relative_to(snap.root)}" for p in snap.root.rglob("*") if p.is_symlink()
    ]
    if problems:
        return _fail(
            "portability", f"{len(problems)} portability blocker(s)", problems=problems[:10]
        )
    warnings = []
    # snapshot_download creates .cache in the local directory.
    allowed_dirs = {"meta", "data", "videos", ".cache"}
    allowed_files = {"README.md", ".gitattributes", ".gitignore"}
    allowed_files.update("LICENSE" + ext for ext in ("", ".md", ".txt"))
    # Derived files a training stack keeps inside the dataset (layout.yaml)
    # would otherwise WARN on every run and drown real findings.
    allowed_files.update((DEFAULTS["portability"] | (cfg or {}))["allowed_extra"])
    for entry in snap.root.iterdir():
        if entry.is_dir() and entry.name not in allowed_dirs:
            warnings.append(f"unexpected top-level dir: {entry.name}")
        elif entry.is_file() and entry.name not in allowed_files:
            warnings.append(f"unexpected top-level file: {entry.name}")
    # stray files inside data/ break nothing but pollute uploads
    for entry in (snap.root / "data").rglob("*"):
        if entry.suffix != ".parquet" and entry.is_file():
            warnings.append(f"stray file in data/: {entry.relative_to(snap.root)}")
    if warnings:
        return _warn("portability", f"{len(warnings)} unusual entr(y/ies)", warnings=warnings[:10])
    return _ok("portability")


def check_duplicate_episodes(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if len(snap.frames) < 2:
        return _skip("duplicate_episodes", "need >=2 readable episodes")

    if dupes := snap.duplicate_groups(snap.frames):
        drop_later = sorted(idx for group in dupes for idx in group[1:])
        return _warn(
            "duplicate_episodes",
            f"{len(dupes)} group(s) of byte-identical state/action trajectories",
            groups=dupes[:10],
            episodes=drop_later,
        )
    return _ok("duplicate_episodes")


def check_splits(snap: DatasetSnapshot, cfg: dict | None = None) -> CheckResult:
    if snap.info is None:
        return _skip("splits", "info.json unreadable")
    splits = snap.info.get("splits", {})
    if not isinstance(splits, dict):
        return _fail("splits", "splits must map names to episode ranges")
    # lerobot declares splits as "start:end" episode ranges
    ranges = {}
    for name, spec in splits.items():
        if not isinstance(spec, str) or not re.fullmatch(r"[0-9]+:[0-9]+", spec):
            return _fail("splits", f"unparseable split spec {name}={spec!r}")
        start, stop = map(int, spec.split(":"))
        if start >= stop or (snap.episodes is not None and stop > len(snap.episodes)):
            return _fail("splits", f"invalid episode range {name}={spec!r}")
        ranges[name] = (start, stop)
    if len(ranges) < 2:
        return _ok("splits", "single split, no leakage possible")
    overlaps = [
        (a, b)
        for (a, (start_a, end_a)), (b, (start_b, end_b)) in combinations(ranges.items(), 2)
        if max(start_a, start_b) < min(end_a, end_b)
    ]
    if overlaps:
        return _fail("splits", f"episode ranges overlap: {overlaps}", overlaps=overlaps)
    return _ok("splits", f"{len(ranges)} disjoint splits")


# Public check_* functions are checks in definition order. Helpers use a leading _.
EXPECTATIONS: dict[str, Expectation] = {
    name.removeprefix("check_"): fn
    for name, fn in globals().items()
    if name.startswith("check_") and callable(fn) and fn.__module__ == __name__
}


def run_all(
    snap: DatasetSnapshot,
    profile: dict | None = None,
    *,
    on_progress: Callable[[str], None] | None = None,
    cache_dir: Path | None = None,
) -> list[CheckResult]:
    """Run enabled checks in report order, applying severity overrides after execution."""
    profile = profile or {}
    results = []
    for name, fn in EXPECTATIONS.items():
        cfg = profile.get(name, {})
        if cfg.get("enabled") is False:
            results.append(_skip(name, "disabled by profile"))
            continue
        if on_progress is not None:
            on_progress(f"Checking {name}")
        if fn is check_video_files:
            r = check_video_files(snap, cfg, on_progress=on_progress)
        elif fn is check_video_content and cache_dir is not None:
            r = check_video_content(snap, cfg, cache_dir=cache_dir, on_progress=on_progress)
        else:
            r = fn(snap, cfg)
        results.append(CheckResult(r.name, remap(r.status, cfg), r.message, r.details))
    # Surface a read-only next step using existing observations. Candidate
    # verification remains opt-in so a normal check never decodes an orphan.
    by_name = {r.name: r for r in results}
    if snap.episodes and "video_files" in by_name and "video_streams" in by_name:
        orphan_map = by_name["video_files"].details.get("orphans", {})
        streams = by_name["video_streams"]
        for issue in streams.details.get("outside_video", []):
            if (
                issue["episode"] == snap.episodes[-1].get("episode_index")
                and len(orphan_map.get(issue["camera"], [])) == 1
                and math.isclose(issue["start_s"], issue["duration_s"], abs_tol=1e-6)
            ):
                streams.message += (
                    f". Before dropping ep {issue['episode']}, preview with tailor relink"
                )
                streams.details["suggestion"] = "relink"
                break
    return results
