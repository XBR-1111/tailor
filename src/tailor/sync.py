"""Compare matched physical events on clocks already expressed in seconds."""

import csv
import itertools
import math
from pathlib import Path

import numpy as np


def diagnose(path: Path, reference: str, tolerance_ms: float) -> dict:
    if not math.isfinite(tolerance_ms) or tolerance_ms < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    streams: dict[str, dict[str, float]] = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"stream", "event_id", "timestamp_s"} <= set(rows.fieldnames or []):
            raise ValueError("expected CSV columns stream,event_id,timestamp_s")
        for row in rows:
            name = (row["stream"] or "").strip()
            event = (row["event_id"] or "").strip()
            t = float(row["timestamp_s"] or "nan")
            if not name or not event or not math.isfinite(t):
                raise ValueError(f"invalid event on line {rows.line_num}")
            points = streams.setdefault(name, {})
            if event in points:
                raise ValueError(f"duplicate event {event} for {name}")
            points[event] = t
    return compare_events(streams, reference, tolerance_ms)


def compare_events(
    streams: dict[str, dict[str, float]], reference: str, tolerance_ms: float
) -> dict:
    if reference not in streams or len(streams) < 2:
        raise ValueError("need a named reference stream and at least one other stream")
    ref = streams[reference]
    ordered = sorted(ref, key=ref.__getitem__)
    if len(set(ref.values())) != len(ref):
        raise ValueError("reference events must have distinct timestamps")
    results = []
    for name, points in streams.items():
        if name == reference:
            continue
        common = [key for key in ordered if key in points]
        missing = sorted(ref.keys() - points.keys())
        extra = sorted(points.keys() - ref.keys())
        errors = [(points[k] - ref[k]) * 1000 for k in common]
        drift = None
        if len(common) >= 2:
            x = np.array([ref[k] for k in common])
            x -= x.mean()
            drift = float(x @ (np.array(errors) - np.mean(errors)) / (x @ x) * 1000)
        reversed_time = any(points[a] >= points[b] for a, b in itertools.pairwise(common))
        worst = max(map(abs, errors), default=None)
        status = "PASS"
        if reversed_time or (worst is not None and worst > tolerance_ms + 1e-9):
            status = "FAIL"
        elif len(common) < 2 or missing or extra:
            status = "INCOMPLETE"
        results.append(
            {
                "stream": name,
                "status": status,
                "matched": len(common),
                "missing": missing,
                "extra": extra,
                "nonmonotonic": reversed_time,
                "median_offset_ms": float(np.median(errors)) if errors else None,
                "p95_abs_ms": float(np.percentile(np.abs(errors), 95)) if errors else None,
                "max_abs_ms": worst,
                "drift_ppm": drift,
                "events": [
                    {"event_id": k, "offset_ms": e} for k, e in zip(common, errors, strict=True)
                ],
            }
        )
    return {"reference": reference, "tolerance_ms": tolerance_ms, "streams": results}
