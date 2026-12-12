"""Normalize v2/v3 metadata and frames. Unreadable metadata fields become None."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import pandas as pd

from tailor.model import DatasetSnapshot

logger = logging.getLogger(__name__)

SUPPORTED_VERSIONS = ("v2.0", "v2.1", "v3.0")


def load_snapshot(
    root: Path,
    max_episodes: int | None = None,
    sample: str = "first",
    *,
    metadata_only: bool = False,
    episode_ids: set[int] | None = None,
) -> DatasetSnapshot:
    """Read metadata and optionally frames selected by ID or by first/last N episodes."""
    if episode_ids is not None:
        if not episode_ids or any(type(idx) is not int or idx < 0 for idx in episode_ids):
            raise ValueError("expected one or more nonnegative episode IDs")
        if max_episodes is not None or metadata_only:
            raise ValueError("--episodes cannot be combined with --max-episodes or --metadata-only")
    if max_episodes is not None and max_episodes < 1:
        raise ValueError("max_episodes must be positive")
    if sample not in ("first", "last"):
        raise ValueError(f"sample must be 'first' or 'last', got {sample!r}")
    snap = DatasetSnapshot(root=root, metadata_only=metadata_only)
    meta = root / "meta"

    snap.info = read_json_object(meta / "info.json")
    if snap.v3:
        snap.episodes = _load_v3_episodes(meta, metadata_only=metadata_only)
        tasks = meta / "tasks.parquet"
        snap.tasks = _meta_rows([tasks]) if tasks.is_file() else None
    else:
        snap.episodes = _read_jsonl(meta / "episodes.jsonl")
        snap.tasks = _read_jsonl(meta / "tasks.jsonl")

    episodes = snap.episodes
    if episodes is None:
        return snap
    seen: set[int] = set()
    for ep in episodes:
        idx = ep.get("episode_index")
        if type(idx) is not int or idx < 0 or idx in seen or type(ep.get("length")) is not int:
            snap.metadata_error = f"invalid or duplicate episode_index or invalid length: {idx!r}"
            snap.episodes = None
            return snap
        seen.add(idx)
    if snap.v3:
        episodes.sort(key=lambda row: row["episode_index"])
    if metadata_only:
        return snap
    if episode_ids is not None:
        if missing := episode_ids - seen:
            raise ValueError(f"unknown episode IDs: {sorted(missing)}")
        episodes = [ep for ep in episodes if ep["episode_index"] in episode_ids]
    elif max_episodes:
        episodes = episodes[-max_episodes:] if sample == "last" else episodes[:max_episodes]
    if len(episodes) < len(seen):
        snap.sampled_ids = {ep["episode_index"] for ep in episodes}
    if snap.v3:
        _load_v3_frames(snap, episodes)
    else:
        import os
        from concurrent.futures import ThreadPoolExecutor

        ids = [ep["episode_index"] for ep in episodes]
        with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
            frames = pool.map(lambda i: _read_v2_episode_frames(root, i), ids)
            for idx, df in zip(ids, frames, strict=True):
                if df is not None:
                    snap.frames[idx] = df
                elif (path := _episode_parquet_path(root, idx)).is_file():
                    snap.frame_errors[str(path.relative_to(root))] = "unreadable Parquet"
    return snap


def read_json_object(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _read_jsonl(path: Path) -> list[dict] | None:
    if not path.is_file():
        return None
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return rows if all(isinstance(row, dict) for row in rows) else None
    except (OSError, ValueError):
        return None


def _meta_rows(files: list[Path], *, skip_stats: bool = False) -> list[dict] | None:
    import pyarrow.parquet as pq

    rows = []
    for path in files:
        try:
            with pq.ParquetFile(path) as parquet:
                columns = None
                if skip_stats:
                    columns = [c for c in parquet.schema_arrow.names if not c.startswith("stats/")]
                rows.extend(parquet.read(columns=columns).to_pylist())
        except Exception as exc:
            logger.warning("unreadable metadata %s (%s: %s)", path, type(exc).__name__, exc)
            return None
    return rows if files else None


def _load_v3_episodes(meta: Path, *, metadata_only: bool = False) -> list[dict] | None:
    files = sorted(meta.glob("episodes/chunk-*/file-*.parquet"))
    rows = _meta_rows(files, skip_stats=metadata_only)
    for row in rows or ():
        # Text labels have no integer task index. Keep an out-of-range ID if one exists.
        tasks = row.get("tasks")
        row["task_index"] = None
        if isinstance(tasks, list) and tasks and all(type(t) is int for t in tasks):
            low = min(tasks)
            row["task_index"] = low if low < 0 else max(tasks)
    return rows


def _episode_parquet_path(root: Path, episode_index: int) -> Path:
    chunk = episode_index // 1000
    return root / "data" / f"chunk-{chunk:03d}" / f"episode_{episode_index:06d}.parquet"


def _read_v2_episode_frames(root: Path, episode_index: int) -> pd.DataFrame | None:
    """Read one v2 episode parquet; None means unreadable (corrupt or missing)."""
    import pandas as pd

    try:
        return pd.read_parquet(_episode_parquet_path(root, episode_index))
    except Exception:
        return None


def _v3_episode_shard(root: Path, episode: dict) -> Path | None:
    chunk, file = episode.get("data/chunk_index"), episode.get("data/file_index")
    if not isinstance(chunk, int) or not isinstance(file, int):
        return None
    return root / "data" / f"chunk-{chunk:03d}" / f"file-{file:03d}.parquet"


def _load_v3_frames(snap: DatasetSnapshot, episodes: list[dict]) -> None:
    import pandas as pd

    # LeRobot resolves each episode's declared shard. Looking for its rows in
    # other shards would hide a bad pointer from acceptance.
    declared_by_shard: dict[Path, set[int]] = {}
    for ep in snap.episodes or ():
        if (shard := _v3_episode_shard(snap.root, ep)) is not None:
            declared_by_shard.setdefault(shard, set()).add(ep["episode_index"])
    selected = {ep["episode_index"] for ep in episodes} if episodes is not snap.episodes else None
    for path, declared in sorted(declared_by_shard.items()):
        wanted = declared if selected is None else selected & declared
        if not wanted or not path.is_file():
            continue
        relative = str(path.relative_to(snap.root))
        partial = wanted != declared
        try:
            # Check the entire index even on a sample. Filtering first would
            # hide swapped shards, missing episodes and out-of-order rows.
            if partial:
                import pyarrow.parquet as pq

                with pq.ParquetFile(path) as parquet:
                    df = parquet.read(columns=["episode_index"]).to_pandas()
            else:
                df = pd.read_parquet(path)
        except Exception:
            snap.frame_errors[relative] = "unreadable Parquet"
            continue
        if "episode_index" not in df.columns:
            snap.frame_errors[relative] = "episode_index column missing"
            continue
        episode_indices = df["episode_index"]
        if not pd.api.types.is_integer_dtype(episode_indices) or episode_indices.hasnans:
            snap.frame_errors[relative] = "episode_index column must contain integers"
            continue
        found = set(episode_indices.unique())
        if missing := sorted(declared - found):
            snap.frame_errors[relative] = (
                f"missing rows for {len(missing)} declared episode(s): {missing[:10]}"
            )
        elif extra := sorted(found - declared):
            snap.frame_errors[relative] = (
                f"rows for {len(extra)} episode(s) not declared in this shard: {extra[:10]}"
            )
        elif not episode_indices.is_monotonic_increasing:
            snap.frame_errors[relative] = "episode order in Parquet does not match metadata"

        if partial:
            try:
                # Arrow prunes row groups and filters before pandas materializes
                # the nested sensor/action vectors as Python objects.
                df = pd.read_parquet(
                    path, engine="pyarrow", filters=[("episode_index", "in", sorted(wanted))]
                )
            except Exception:
                snap.frame_errors[relative] = "unreadable sampled Parquet rows"
                continue
        for key, rows in df.groupby("episode_index"):
            if key in wanted:
                idx = int(cast("int", key))
                snap.frames[idx] = rows
