"""Recover one unreferenced final video segment in a LeRobot v3 delivery."""

import hashlib
import math
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import pyarrow as pa
import pyarrow.parquet as pq

from tailor.expectations import (
    _stream_duration_s,
    _stream_fps,
    _v3_video_path,
    _video_keys,
    _video_span,
    run_all,
)
from tailor.ledger import append_event
from tailor.loader import load_snapshot
from tailor.model import DatasetSnapshot, Status


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _pointer(ep: dict, camera: str) -> tuple[int, int]:
    chunk = ep.get(f"videos/{camera}/chunk_index")
    file = ep.get(f"videos/{camera}/file_index")
    if type(chunk) is not int or type(file) is not int or min(chunk, file) < 0:
        raise ValueError(f"invalid shard indices for {camera}")
    return chunk, file


def _verify_candidate(path: Path, size: tuple[int, int], fps: float, length: int) -> None:
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError("expected one video track")
        stream = container.streams.video[0]
        if (stream.width, stream.height) != size or not math.isclose(_stream_fps(stream) or 0, fps):
            raise ValueError("candidate dimensions or frame rate differ")
        count = 0
        for frame in container.decode(stream):
            if frame.time is None or abs(frame.time * fps - count) > 0.01 or count >= length:
                raise ValueError("candidate timeline or length mismatch")
            if frame.is_corrupt or (frame.width, frame.height) != size:
                raise ValueError("candidate contains damaged or resized frames")
            count += 1
        if count != length:
            raise ValueError(f"candidate decoded {count} frames, expected {length}")


def plan_relink(snap: DatasetSnapshot) -> list[dict]:
    """Only propose a unique sequential successor covering one complete last episode."""
    if not snap.episodes or not snap.info or snap.info.get("codebase_version") != "v3.0":
        raise ValueError("relink requires a readable LeRobot v3.0 dataset")
    fps = snap.info.get("fps")
    if (
        not isinstance(fps, (float, int))
        or isinstance(fps, bool)
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError("invalid fps")
    last = snap.episodes[-1]
    length = last["length"]
    if length <= 0:
        raise ValueError("invalid final episode length")
    changes = []
    for key in _video_keys(snap.info):
        if Path(key).name != key or key in ("", ".", ".."):
            raise ValueError("invalid camera name")
        chunk, index = _pointer(last, key)
        old = _v3_video_path(snap.root, key, chunk, index)
        span = _video_span(last, key)
        if not old.resolve().is_relative_to(snap.root.resolve()):
            raise ValueError("referenced video outside dataset")
        if not span or not old.is_file():
            raise ValueError(f"{key}: missing final timestamps or referenced video")
        with av.open(str(old)) as container:
            if len(container.streams.video) != 1:
                raise ValueError(f"{key}: expected one video track")
            stream = container.streams.video[0]
            duration = _stream_duration_s(stream, container)
            size = stream.width, stream.height
            rate = _stream_fps(stream)
            frames = stream.frames
        if duration is None or duration <= 0:
            raise ValueError(f"{key}: unknown video duration")
        if span[1] <= duration + 1e-6:
            continue
        if (
            abs(span[0] - duration) * fps > 0.01
            or abs((span[1] - span[0]) * fps - length) > 0.01
            or not math.isclose(rate or 0, fps)
            or abs(frames - fps * duration) > 0.01
        ):
            raise ValueError(f"{key}: not a whole episode at the end of the referenced file")
        referenced = {_v3_video_path(snap.root, key, *_pointer(ep, key)) for ep in snap.episodes}
        candidates = set((snap.root / "videos" / key).glob("chunk-*/file-*.mp4")) - referenced
        new = _v3_video_path(snap.root, key, chunk, index + 1)
        if candidates != {new}:
            raise ValueError(
                f"{key}: expected one unreferenced next shard, found {len(candidates)}"
            )
        if not new.resolve().is_relative_to(snap.root.resolve()):
            raise ValueError("candidate outside dataset")
        _verify_candidate(new, size, fps, length)
        changes.append(
            {
                "camera": key,
                "episode": last["episode_index"],
                "frames": length,
                "old_video": str(old.relative_to(snap.root)),
                "old_span_s": list(span),
                "new_video": str(new.relative_to(snap.root)),
                "new_span_s": [0.0, length / fps],
                "new_file_index": index + 1,
                "video_sha256": _digest(new),
            }
        )
    return changes


def _update_metadata(root: Path, changes: list[dict]) -> dict:
    episode = changes[0]["episode"]
    for path in sorted(root.glob("meta/episodes/chunk-*/file-*.parquet")):
        ids = pq.read_table(path, columns=["episode_index"])["episode_index"].to_pylist()
        if episode not in ids:
            continue
        before = _digest(path)
        row = ids.index(episode)
        table = pq.read_table(path)
        for item in changes:
            for suffix, value in (
                ("file_index", item["new_file_index"]),
                ("from_timestamp", 0.0),
                ("to_timestamp", item["new_span_s"][1]),
            ):
                name = f"videos/{item['camera']}/{suffix}"
                col = table.schema.get_field_index(name)
                field = table.schema.field(col)
                values = table.column(col).to_pylist()
                values[row] = value
                table = table.set_column(col, field, pa.array(values, type=field.type))
        pq.write_table(table, path)
        if not table.equals(pq.read_table(path), check_metadata=True):
            raise ValueError("rewritten Parquet did not preserve values and schema")
        return {
            "path": str(path.relative_to(root)),
            "before_sha256": before,
            "after_sha256": _digest(path),
        }
    raise ValueError("episode metadata disappeared")


def relink(source: Path, output: Path | None, *, apply: bool, profile: dict | None = None) -> dict:
    source = source.resolve()
    if any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("relink requires a dataset without symlinks")
    if apply and output is None:
        raise ValueError("--apply requires --output outside the source dataset")
    if output is not None and (
        output.resolve().is_relative_to(source) or output.exists() or output.is_symlink()
    ):
        raise ValueError("choose a new output outside the source dataset")
    changes = plan_relink(load_snapshot(source, metadata_only=True))
    report: dict = {
        "source": str(source),
        "changes": changes,
        "status": "planned" if changes else "no_match",
        "notice": "Structural match only. Review the candidate against independent evidence.",
    }
    if not apply or not changes:
        return report
    assert output is not None
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tailor-relink-", dir=output.parent) as tmp:
        staged = Path(tmp) / "dataset"
        shutil.copytree(source, staged, symlinks=True, ignore=shutil.ignore_patterns(".cache"))
        if any(p.is_symlink() for p in staged.rglob("*")):
            raise ValueError("staged copy contains symbolic links")
        if plan_relink(load_snapshot(staged, metadata_only=True)) != changes:
            raise ValueError("candidate changed while copying")
        metadata = _update_metadata(staged, changes)
        snap = load_snapshot(staged)
        if not snap.readable:
            raise ValueError("invalid updated metadata")
        checks = run_all(snap, profile)
        report.update(metadata=metadata, checks=[asdict(r) for r in checks])
        required = {"video_files", "video_streams", "episode_files", "index_column"}
        if any(
            r.status == Status.FAIL or (r.name in required and r.status != Status.PASS)
            for r in checks
        ):
            report["status"] = "rejected"
            return report
        append_event(
            staged,
            {"op": "relink", "source": source.name, "changes": changes, "metadata": metadata},
        )
        if output.exists() or output.is_symlink():
            raise ValueError("output appeared during verification")
        staged.rename(output)
        report.update(status="accepted", output=str(output))
    return report
