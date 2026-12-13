"""Portable episode contact sheets with file-local presentation times."""

import base64
import json
from html import escape
from pathlib import Path

import av
import pyarrow.parquet as pq

from tailor.expectations import _v2_video_path, _v3_video_path, _video_keys, _video_span
from tailor.loader import _episode_parquet_path, _v3_episode_shard, load_snapshot
from tailor.relink import _pointer, plan_relink


def _jpeg(frame: av.VideoFrame) -> str:
    codec = av.CodecContext.create("mjpeg", "w")
    if not isinstance(codec, av.video.codeccontext.VideoCodecContext):
        raise ValueError("JPEG encoder unavailable")
    codec.width = 400
    codec.height = max(2, round(200 * frame.height / frame.width) * 2)
    codec.pix_fmt = "yuvj420p"
    thumbnail = frame.reformat(width=codec.width, height=codec.height, format=codec.pix_fmt)
    return base64.b64encode(bytes(codec.encode(thumbnail)[0])).decode("ascii")


def _sample(
    path: Path, start: float, end: float, offsets: list[float], fps: float, *, sparse: bool = True
) -> dict:
    """Use actual frame PTS. Never substitute a previous episode's final frame."""
    images: dict[int, tuple[float, str]] = {}
    with av.open(str(path)) as container:
        if not container.streams.video:
            return images
        stream = container.streams.video[0]
        origin = float((stream.start_time or 0) * (stream.time_base or 0))
        tolerance = 0.5 / fps + 1e-6
        frames = container.decode(stream)
        pending = None
        for i, offset in enumerate(offsets):
            earliest = max(start - 1e-6, start + offset - tolerance)
            if earliest >= end - 1e-6:
                break
            # Seek backwards to a keyframe for sparse samples. Nearby targets
            # share one decoder, retaining a late frame for the next target.
            if (not i and start) or (sparse and i and offset - offsets[i - 1] > max(2, 2 / fps)):
                try:
                    container.seek(int((origin + max(start, earliest)) * 1_000_000))
                except (OSError, av.error.FFmpegError):
                    if not i:
                        raise
                    return _sample(path, start, end, offsets, fps, sparse=False)
                frames = container.decode(stream)
                pending = None
            if pending is None or pending.time - origin < earliest:
                pending = next(
                    (f for f in frames if f.time is not None and f.time - origin >= earliest), None
                )
            if pending is None or pending.time - origin >= end - 1e-6:
                break
            t = pending.time - origin
            if abs(t - start - offset) <= tolerance:
                images[i] = (t, _jpeg(pending))
                pending = None
    return images


def _rows(root: Path, ep: dict, v3: bool, indices: list[int]) -> dict:
    idx = ep["episode_index"]
    path = _v3_episode_shard(root, ep) if v3 else _episode_parquet_path(root, idx)
    if not path or not path.is_file():
        return {}
    result: dict[int, list[dict]] = {}
    with pq.ParquetFile(path) as parquet:
        names = parquet.schema_arrow.names
        if "frame_index" not in names or (v3 and "episode_index" not in names):
            return {}
        fields = [
            c for c in ("frame_index", "timestamp", "observation.state", "action") if c in names
        ]
        # Avoid loading the dataset engine (and pandas) for small single-group files.
        # Keep predicate pushdown for large or partitioned shards.
        if parquet.num_row_groups == 1 and parquet.metadata.num_rows <= 65536:
            columns = [*fields, "episode_index"] if v3 else fields
            table = parquet.read(columns=columns)
            wanted = set(indices)
            for i, frame in enumerate(table["frame_index"].to_pylist()):
                if frame in wanted and (not v3 or table["episode_index"][i].as_py() == idx):
                    result.setdefault(frame, []).append({k: table[k][i].as_py() for k in fields})
            return result
    filters = [("frame_index", "in", indices)]
    if v3:
        filters.append(("episode_index", "=", idx))
    for row in pq.read_table(path, columns=fields, filters=filters).to_pylist():
        result.setdefault(row["frame_index"], []).append(row)
    return result


def inspect_episode(root: Path, episode: int, samples: int, candidate: bool) -> str:
    root = root.resolve()
    snap = load_snapshot(root, metadata_only=True)
    if not snap.readable or not snap.info:
        raise ValueError("dataset unreadable")
    ep = next((e for e in snap.episodes or [] if e["episode_index"] == episode), None)
    if not ep or ep["length"] <= 0:
        raise ValueError("unknown or empty episode")
    fps = snap.fps
    if fps is None:
        raise ValueError("invalid fps")
    v3 = snap.v3
    proposals = (
        {c["camera"]: c for c in plan_relink(snap) if c["episode"] == episode} if candidate else {}
    )
    if candidate and not proposals:
        raise ValueError("no relink candidate for this episode")
    length = ep["length"]
    indices = sorted({round(i * (length - 1) / (samples - 1)) for i in range(samples)})
    offsets = [idx / fps for idx in indices]
    rows = _rows(root, ep, v3, indices)
    tiles: list[list[str]] = [[] for _ in indices]
    for camera in _video_keys(snap.info):
        if Path(camera).name != camera or camera in ("", ".", ".."):
            raise ValueError("invalid camera name")
        if camera in proposals:
            path = root / proposals[camera]["new_video"]
            start, end = proposals[camera]["new_span_s"]
        elif v3:
            path = _v3_video_path(root, camera, *_pointer(ep, camera))
            start, end = _video_span(ep, camera) or (0.0, 0.0)
        else:
            path = _v2_video_path(root, camera, episode)
            start, end = 0.0, length / fps
        if not path.resolve().is_relative_to(root):
            raise ValueError("video outside dataset")
        try:
            frames = _sample(path, start, end, offsets, fps) if end > start else {}
        except (av.error.FFmpegError, OSError):
            frames = {}
        label = escape(camera) + (" · CANDIDATE" if camera in proposals else "")
        for i, cards in enumerate(tiles):
            if i in frames:
                t, jpeg = frames[i]
                content = f'<img alt="{label}" src="data:image/jpeg;base64,{jpeg}">'
                content += f"<small>file {t:.4f} s</small>"
            else:
                content = "<strong>Frame unavailable</strong>"
            cards.append(
                f"<article><b>{label}</b>{content}<small>{escape(path.name)}</small></article>"
            )
    sections = []
    for i, idx in enumerate(indices):
        values = rows.get(idx, [])
        detail = (
            escape(json.dumps(values, ensure_ascii=False, indent=2, default=str))
            if values
            else "No matching frame row"
        )
        sections.append(
            f'<section id="f{idx}"><h2>Frame {idx} · {offsets[i]:.4f} s</h2>'
            f"<div>{''.join(tiles[i])}</div><details>"
            f"<summary>Frame data ({len(values)} rows)</summary>"
            f"<pre>{detail}</pre></details></section>"
        )
    links = "".join(f'<a href="#f{idx}">{idx}</a>' for idx in indices)
    title = f"{escape(root.name)} · Episode {episode}"
    notice = "Candidate preview · source metadata unchanged" if candidate else "Recorded pointers"
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>
body{{max-width:1024px;margin:2rem auto;padding:0 1em;font:16px/1.5 system-ui;color:#153344}}
nav{{background:white;position:sticky;top:0;padding:1em 0;overflow:auto;white-space:nowrap}}
a{{padding:.4em .7em;color:#006858;background:#edf6f4;margin-right:.3em;border-radius:6px}}
div{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(310px,100%),1fr));gap:1em}}
article{{background:#edf4f6;border-radius:10px;padding:1em;overflow-wrap:anywhere}}
img,strong{{display:block;width:100%;margin:.7em 0}}strong{{color:#b43d2d}}
small{{margin-right:1em}}section{{scroll-margin-top:5em}}details{{margin:1em 0}}
summary{{cursor:pointer}}pre{{overflow:auto}}h1{{overflow-wrap:anywhere}}
</style><h1>{title}</h1><b>{notice}</b>
<p>{length} frames · {fps:g} FPS · Frame time = frame index / FPS.
File times are local presentation times. Matching positions do not prove camera sync.</p>
<nav>{links}</nav>{"".join(sections)}</html>"""
