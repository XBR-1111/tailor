"""Build a local player with linked cameras and per-frame readings."""

import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from tailor.alignment import cameras
from tailor.field import idle_report
from tailor.ledger import dataset_fingerprint
from tailor.model import DatasetSnapshot
from tailor.review import video_findings


def viewer(snap: DatasetSnapshot, episode: int, report: Path | None) -> str:
    ep = next(e for e in snap.episodes or [] if e["episode_index"] == episode)
    df = snap.frames.get(episode)
    if not snap.fps or df is None or len(df) != ep["length"] or not len(df):
        raise ValueError("missing frames, invalid length or fps")
    if "frame_index" not in df or not np.array_equal(df.frame_index, np.arange(len(df))):
        raise ValueError("frame index mismatch")
    tracks = {}
    for name in ("timestamp", "observation.state", "action"):
        arr = snap.col_array(episode, name)
        if arr is not None:
            for i, v in enumerate(arr.T):
                tracks[f"{name}[{i}]"] = [float(x) if np.isfinite(x) else None for x in v]
    sources = {
        name: [src[0].as_uri(), src[1], src[2]] if src else None
        for name, src in cameras(snap, ep).items()
    }
    analysis = json.loads(report.read_text()) if report else {}
    if report and Path(analysis["dataset"]).resolve() != snap.root.resolve():
        raise ValueError("wrong dataset in report")
    if report and not any(k in analysis for k in ("checks", "spans", "episodes")):
        raise ValueError("expected check, idle or alignment report")
    idle = analysis if "spans" in analysis else idle_report(snap, 1, 0, "both")
    flags = [
        {"frame": s["start_frame"], "label": "Still · " + s["position"]}
        for s in idle["spans"]
        if s["episode"] == episode
    ]
    for row in analysis.get("episodes", []):
        if row["episode"] == episode:
            for name, events in row["events_s"].items():
                for event, t in events.items():
                    flags.append({"frame": round(t * snap.fps), "label": f"{name} · {event}"})
    for check in analysis.get("checks", []):
        for hit in video_findings(check["details"]):
            if hit.get("episode") == episode:
                flags.append(
                    {
                        "frame": round(hit.get("start_s", 0) * snap.fps),
                        "label": hit.get("kind", "video") + " · " + hit["camera"],
                    }
                )
    data = {
        "name": snap.root.name,
        "episode": episode,
        "fps": snap.fps,
        "length": len(df),
        "tracks": tracks,
        "cameras": sources,
        "flags": flags,
        "fingerprint": dataset_fingerprint(snap.root),
    }
    template = files("tailor").joinpath("player.html").read_text(encoding="utf-8")
    return template.replace("__DATA__", json.dumps(data, allow_nan=False).replace("<", r"\u003c"))
