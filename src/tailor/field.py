"""Read-only field analysis of local LeRobot datasets."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tailor.expectations import _runs
from tailor.model import DatasetSnapshot


def timeline(snap: DatasetSnapshot, ep: dict) -> np.ndarray:
    df = snap.frames.get(ep["episode_index"])
    if df is None or len(df) != ep["length"] or not len(df):
        raise ValueError("missing or incomplete frame table")
    if "frame_index" not in df or not np.array_equal(df["frame_index"], np.arange(len(df))):
        raise ValueError("frame indices missing or out of order")
    if "timestamp" not in df or not snap.fps:
        raise ValueError("missing timestamps or invalid fps")
    t = np.asarray(df.timestamp, dtype=float)
    if not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("invalid or nonmonotonic timestamps")
    return t


def idle_report(snap: DatasetSnapshot, minimum: float, epsilon: float, signal: str) -> dict:
    if not math.isfinite(minimum) or minimum <= 0 or not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("expected finite min-seconds > 0 and epsilon >= 0")
    columns = ["observation.state", "action"] if signal == "both" else [signal]
    spans, unknown = [], []
    observed = 0.0
    totals: dict[str, float] = defaultdict(float)
    for ep in snap.episodes or []:
        idx = ep["episode_index"]
        if snap.sampled_ids is not None and idx not in snap.sampled_ids:
            continue
        try:
            t = timeline(snap, ep)
            dt = np.diff(t)
            if not len(dt) or (dt > 1.5 / (snap.fps or 1)).any():
                raise ValueError("timestamp gap or insufficient samples")
            still = np.ones(len(dt), dtype=bool)
            for col in columns:
                x = snap.col_array(idx, col)
                if x is None or not np.isfinite(x).all():
                    raise ValueError(f"missing or invalid {col}")
                still &= (np.abs(np.diff(x, axis=0)) <= epsilon).all(axis=1)
        except (ValueError, TypeError) as exc:
            unknown.append({"episode": idx, "reason": str(exc)})
            continue
        observed += float(t[-1] - t[0])
        for i, j in _runs(still):
            seconds = float(t[j] - t[i])
            if seconds + 1e-9 < minimum:
                continue
            where = (
                ("whole" if i == 0 else "tail")
                if j == len(dt)
                else ("head" if i == 0 else "middle")
            )
            totals[where] += seconds
            spans.append(
                {
                    "episode": idx,
                    "position": where,
                    "start_frame": int(i),
                    "end_frame": int(j),
                    "start_s": float(t[i] - t[0]),
                    "end_s": float(t[j] - t[0]),
                    "seconds": seconds,
                }
            )
    return {
        "dataset": str(Path(snap.root).resolve()),
        "signal": signal,
        "epsilon": epsilon,
        "min_seconds": minimum,
        "observed_s": observed,
        "stationary_s": sum(totals.values()),
        "by_position_s": dict(totals),
        "spans": spans,
        "unassessed": unknown,
    }


def coverage_report(snap: DatasetSnapshot, labels: Path | None, quotas: Path | None) -> dict:
    episodes = {ep["episode_index"] for ep in snap.episodes or ()}
    groups: dict[str, Counter[str]] = {"task": Counter()}
    missing_tasks = len(episodes)
    for ep in snap.episodes or ():
        idx = ep["episode_index"]
        tasks = ep.get("tasks") or []
        if not isinstance(tasks, list):
            raise ValueError(f"invalid tasks for episode {idx}")
        values = {str(t).strip() for t in tasks if t is not None and str(t).strip()}
        if not values and ep.get("task_index") is not None:
            values.add(str(ep["task_index"]))
        if values:
            groups["task"].update(values)
            missing_tasks -= 1
    if labels:
        with labels.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            if "episode_index" not in fields or len(fields) != len(set(fields)) or "task" in fields:
                raise ValueError("need unique label columns with episode_index; task is reserved")
            groups.update({key: Counter() for key in fields if key != "episode_index"})
            seen: set[int] = set()
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError("inconsistent label columns")
                idx = int(row.pop("episode_index"))
                if idx not in episodes or idx in seen:
                    raise ValueError(f"unknown or duplicate episode {idx}")
                seen.add(idx)
                for key, v in row.items():
                    if v.strip():
                        groups[key][v.strip()] += 1
    targets = json.loads(quotas.read_text()) if quotas else {}
    if not isinstance(targets, dict) or targets.keys() - groups.keys():
        raise ValueError("expected quotas for known label columns")
    missing = {k: len(episodes) - v.total() for k, v in groups.items()}
    missing["task"] = missing_tasks
    rows = []
    for key, counts in groups.items():
        target = targets.get(key, {})
        if not isinstance(target, dict) or any(
            type(n) is not int or n < 0 for n in target.values()
        ):
            raise ValueError("quotas must map labels to nonnegative integer counts")
        for v in sorted(counts.keys() | target.keys()):
            n = counts[v]
            rows.append(
                {
                    "field": key,
                    "value": v,
                    "count": n,
                    "share": n / len(episodes) if episodes else None,
                    "target": target.get(v),
                    "needed": max(0, target[v] - n) if v in target else None,
                }
            )
    return {
        "episodes": len(episodes),
        "missing": missing,
        "distribution": rows,
        "plan": [r for r in rows if r["needed"]],
    }
