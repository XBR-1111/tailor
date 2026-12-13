"""Measure threshold events inside independent, named calibration windows."""

import json
import math
from pathlib import Path

import av
import numpy as np

from tailor.expectations import _episode_video, _video_keys, _video_span
from tailor.field import timeline
from tailor.model import DatasetSnapshot
from tailor.sync import compare_events


def cameras(snap: DatasetSnapshot, ep: dict) -> dict:
    root = snap.root.resolve()
    result = {}
    for key in _video_keys(snap.info or {}):
        if Path(key).name != key or key in (".", "..", ""):
            raise ValueError("invalid camera name")
        path = _episode_video(snap, key, ep)
        span = _video_span(ep, key) if snap.v3 else (0.0, ep["length"] / (snap.fps or 1))
        if path and not path.resolve().is_relative_to(root):
            raise ValueError("video outside dataset")
        result[key] = (path.resolve(), *span) if path and span and path.is_file() else None
    return result


def brightness(source: tuple[Path, float, float], box: list) -> tuple[np.ndarray, np.ndarray]:
    path, start, end = source
    x, y, w, h = box
    samples = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("missing video stream")
        stream = container.streams.video[0]
        origin = float((stream.start_time or 0) * (stream.time_base or 0))
        if start:
            container.seek(int((origin + start) * 1e6))
        for frame in container.decode(stream):
            if frame.time is None:
                raise ValueError("missing presentation timestamp")
            t = frame.time - origin - start
            if t < -1e-6:
                continue
            if t >= end - start - 1e-6:
                break
            if x + w > frame.width or y + h > frame.height:
                raise ValueError("ROI outside video")
            gray = frame.to_ndarray(format="gray")
            samples.append((t, float(gray[y : y + h, x : x + w].mean())))
    if not samples:
        raise ValueError("no video samples")
    return tuple(np.asarray(samples).T)


def alignment_report(snap: DatasetSnapshot, config: Path, tolerance: float) -> dict:
    spec = json.loads(config.read_text())
    ref, signals, windows = spec["reference"], spec["signals"], spec["windows"]
    if not math.isfinite(tolerance) or tolerance < 0 or not snap.fps:
        raise ValueError("invalid tolerance or fps")
    if not isinstance(signals, dict) or ref not in signals or len(signals) < 2:
        raise ValueError("need a reference and another signal")
    if not isinstance(windows, dict) or not windows:
        raise ValueError("provide named event windows")
    last = 0.0
    for start, end in sorted(windows.values()):
        if not last <= start < end or not math.isfinite(end):
            raise ValueError("expected disjoint finite event windows in seconds")
        last = end
    bounds = np.asarray(list(windows.values()))
    channels = set()
    channel: tuple[str, object]
    for cfg in signals.values():
        if not isinstance(cfg, dict) or ("column" in cfg) == ("camera" in cfg):
            raise ValueError("specify exactly one column or camera per signal")
        edge = cfg.get("edge", "rising")
        if edge not in ("rising", "falling") or not math.isfinite(cfg["threshold"]):
            raise ValueError("invalid threshold or edge")
        allowed = {"edge", "threshold"} | (
            {"camera", "roi"} if "camera" in cfg else {"column", "time_column", "index"}
        )
        if cfg.keys() - allowed:
            raise ValueError("unknown signal option")
        if not isinstance(cfg.get("column", cfg.get("camera")), str):
            raise ValueError("expected a signal name")
        if "camera" in cfg:
            box = cfg["roi"]
            if len(box) != 4 or any(type(n) is not int or n < 0 for n in box) or min(box[2:]) == 0:
                raise ValueError("ROI must be [x,y,width,height] in pixels")
            channel = (cfg["camera"], tuple(box))
        else:
            index = cfg.get("index", 0)
            if type(index) is not int or index < 0:
                raise ValueError("invalid vector index")
            channel = (cfg["column"], index)
        if channel in channels:
            raise ValueError("duplicate signal channel")
        channels.add(channel)
    rows = []
    video = any("camera" in c for c in signals.values())
    for ep in snap.episodes or []:
        idx = ep["episode_index"]
        if snap.sampled_ids is not None and idx not in snap.sampled_ids:
            continue
        sources = cameras(snap, ep) if video else {}
        events: dict[str, dict[str, float]] = {name: {} for name in signals}
        problems = []
        for name, cfg in signals.items():
            try:
                if "camera" in cfg:
                    source = sources.get(cfg["camera"])
                    if not source:
                        raise ValueError("missing camera or span")
                    t, v = brightness(source, cfg["roi"])
                else:
                    t = timeline(snap, ep)
                    if "time_column" in cfg:
                        t = np.asarray(snap.frames[idx][cfg["time_column"]], dtype=float)
                        if t.ndim != 1 or not np.isfinite(t).all():
                            raise ValueError("invalid event times")
                    matrix = snap.col_array(idx, cfg["column"])
                    dim = cfg.get("index", 0)
                    if matrix is None or dim >= matrix.shape[1]:
                        raise ValueError("missing numeric channel")
                    v = matrix[:, dim]
                dt = np.diff(t)
                if not np.isfinite(v).all() or (dt <= 0).any():
                    raise ValueError("invalid values or timestamps")
                gaps = dt > 1.5 / snap.fps
                if gaps.any():
                    problems.append(f"{name}: timestamp gap")
                active = v >= cfg["threshold"]
                if cfg.get("edge") == "falling":
                    active = ~active
                edges = t[1:][active[1:] & ~active[:-1] & ~gaps]
                # Monotonic timestamps make [lo, hi) a pair of insertion points.
                for event, (a, b) in zip(windows, edges.searchsorted(bounds).tolist(), strict=True):
                    if b - a == 1:
                        events[name][event] = float(edges[a])
                    else:
                        problems.append(f"{name}/{event}: {b - a} edges")
            except (ValueError, KeyError, TypeError, OSError, av.error.FFmpegError) as exc:
                problems.append(f"{name}: {exc}")
        report = compare_events(events, ref, tolerance)
        states = {r["status"] for r in report["streams"]}
        status = "INCOMPLETE" if problems or "INCOMPLETE" in states else "PASS"
        if "FAIL" in states:
            status = "FAIL"
        rows.append(dict(episode=idx, status=status, events_s=events, problems=problems, **report))
    return {
        "dataset": str(snap.root.resolve()),
        "episodes": rows,
        "config": spec,
        "time_base": "episode seconds; camera PTS relative to segment",
    }
