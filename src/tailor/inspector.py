"""Portable episode contact sheets with file-local presentation times."""

import base64
import json
import math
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


def _sample(path: Path, start: float, end: float, offsets: list[float], fps: float) -> dict:
    """Use actual frame PTS. Never substitute a previous episode's final frame."""
    images: dict[int, tuple[float, str]] = {}
    with av.open(str(path)) as container:
        if not container.streams.video:
            return images
        stream = container.streams.video[0]
        origin = float((stream.start_time or 0) * (stream.time_base or 0))
        if start:
            container.seek(int((origin + start) * 1_000_000))
        i = 0
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            t = frame.time - origin
            if t < start - 1e-6:
                continue
            if t >= end - 1e-6:
                break
            while i < len(offsets) and t - start - offsets[i] > 0.5 / fps + 1e-6:
                i += 1
            if i == len(offsets):
                break
            if abs(t - start - offsets[i]) <= 0.5 / fps + 1e-6:
                images[i] = (t, _jpeg(frame))
                i += 1
                if i == len(offsets):
                    break
    return images


def _rows(root: Path, ep: dict, v3: bool, indices: list[int]) -> dict:
    idx = ep["episode_index"]
    path = _v3_episode_shard(root, ep) if v3 else _episode_parquet_path(root, idx)
    if not path or not path.is_file():
        return {}
    columns = pq.read_schema(path).names
    if "frame_index" not in columns or (v3 and "episode_index" not in columns):
        return {}
    fields = [
        c for c in ("frame_index", "timestamp", "observation.state", "action") if c in columns
    ]
    filters = [("frame_index", "in", indices)]
    if v3:
        filters.append(("episode_index", "=", idx))
    rows = pq.read_table(path, columns=fields, filters=filters).to_pylist()
    result: dict[int, list[dict]] = {}
    for row in rows:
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
    fps = snap.info.get("fps")
    if (
        not isinstance(fps, (float, int))
        or isinstance(fps, bool)
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError("invalid fps")
    v3 = snap.info.get("codebase_version") == "v3.0"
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
