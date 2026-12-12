"""Compare metadata, statistics, video pointers and sizes without decoding frames."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tailor.loader import load_snapshot, read_json_object

# stats drift beyond this relative change is reported (mean/std are the
# numbers a training config inherits; silent drift breaks comparability)
STATS_DRIFT_TOL = 0.10
# video file size change beyond this share suggests a re-encode even when
# pointers are unchanged (containers can be rewritten in place)
VIDEO_SIZE_TOL = 0.05


@dataclass
class DiffReport:
    """Everything that differs between two dataset versions."""

    old_root: str
    new_root: str
    structural: list[str] = field(default_factory=list)
    features: list[str] = field(default_factory=list)
    episodes_added: list[int] = field(default_factory=list)
    episodes_removed: list[int] = field(default_factory=list)
    length_changed: list[str] = field(default_factory=list)
    video_repointed: list[str] = field(default_factory=list)
    video_resized: list[str] = field(default_factory=list)
    stats_changed: list[str] = field(default_factory=list)

    def has_differences(self) -> bool:
        return any(isinstance(items, list) and items for items in vars(self).values())


def _diff_metadata(old: dict, new: dict, out: DiffReport) -> None:
    for key in (
        "codebase_version",
        "fps",
        "total_episodes",
        "total_frames",
        "total_tasks",
        "splits",
    ):
        a, b = old.get(key), new.get(key)
        if a != b and (key != "splits" or a or b):
            out.structural.append(f"{key}: {a!r} → {b!r}")
    of, nf = old.get("features") or {}, new.get("features") or {}
    for key in sorted(of.keys() | nf.keys()):
        if key not in nf:
            out.features.append(f"{key}: removed")
        elif key not in of:
            out.features.append(f"{key}: added")
        else:
            for attr in ("dtype", "shape", "fps"):
                a, b = of[key].get(attr), nf[key].get(attr)
                if a != b:
                    out.features.append(f"{key}.{attr}: {a!r} → {b!r}")


def _diff_episodes(oe: dict, ne: dict, out: DiffReport) -> None:
    out.episodes_added = sorted(set(ne) - set(oe))
    out.episodes_removed = sorted(set(oe) - set(ne))
    for idx in sorted(oe.keys() & ne.keys()):
        old, new = oe[idx], ne[idx]
        ol, nl = old.get("length"), new.get("length")
        if ol != nl:
            out.length_changed.append(f"ep {idx}: length {ol} → {nl}")
        for key in sorted(old.keys() | new.keys()):
            if key.startswith("videos/") and (
                key not in old or key not in new or old[key] != new[key]
            ):
                a, b = old.get(key, "missing"), new.get(key, "missing")
                out.video_repointed.append(f"ep {idx} {key}: {a} → {b}")


def _video_files(root: Path) -> dict[tuple[str, str], Path]:
    videos = root / "videos"
    out = {}
    for path in videos.rglob("*.mp4"):
        rel = path.relative_to(videos)
        camera = next((p for p in rel.parts[:-1] if not p.startswith("chunk-")), "")
        out[camera, str(rel)] = path
    return out


def _diff_video_sizes(old: Path, new: Path, out: DiffReport) -> None:
    of, nf = _video_files(old), _video_files(new)
    for key in sorted(set(of) ^ set(nf)):
        change = "added" if key in nf else "removed"
        out.video_resized.append(f"{key[1]}: {change}")
    for key in sorted(set(of) & set(nf)):
        so, sn = of[key].stat().st_size, nf[key].stat().st_size
        if abs(sn - so) > so * VIDEO_SIZE_TOL:
            out.video_resized.append(f"{key[1]}: {so} → {sn} bytes")


def _diff_stats(old: Path, new: Path, out: DiffReport) -> None:
    os_, ns_ = (read_json_object(x / "meta" / "stats.json") for x in (old, new))
    if os_ is None and ns_ is None:
        return
    if os_ is None or ns_ is None:
        out.stats_changed.append("stats.json: " + ("added" if os_ is None else "removed"))
        return
    for col in sorted(set(os_) | set(ns_)):
        if col not in ns_:
            out.stats_changed.append(f"{col}: stats removed")
            continue
        if col not in os_:
            out.stats_changed.append(f"{col}: stats added")
            continue
        for stat in ("mean", "std"):
            om, nm = os_[col].get(stat), ns_[col].get(stat)
            if om is None or nm is None:
                if om is not nm:
                    out.stats_changed.append(f"{col}.{stat}: shape changed")
                continue
            try:
                old_values = np.asarray(om, dtype=float)
                new_values = np.asarray(nm, dtype=float)
            except (TypeError, ValueError):
                out.stats_changed.append(f"{col}.{stat}: invalid numeric array")
                continue
            if old_values.shape != new_values.shape:
                out.stats_changed.append(f"{col}.{stat}: shape changed")
                continue
            # Scan all dimensions in NumPy. Only format coordinates for actual drift.
            with np.errstate(invalid="ignore", over="ignore"):
                drift = np.abs(new_values - old_values) / np.maximum(np.abs(old_values), 1e-9)
            for coords in np.argwhere(drift > STATS_DRIFT_TOL):
                index = tuple(coords)
                a, b = old_values[index], new_values[index]
                coordinates = ",".join(map(str, coords))
                out.stats_changed.append(f"{col}.{stat}[{coordinates}]: {a:.4g} → {b:.4g}")


def diff_datasets(old_root: Path, new_root: Path) -> DiffReport:
    """Compare two dataset versions at meta level; no data files are parsed."""
    out = DiffReport(old_root=str(old_root), new_root=str(new_root))

    def metadata(root: Path) -> tuple[dict, dict]:
        snap = load_snapshot(root, metadata_only=True)
        if not snap.readable:
            raise ValueError(f"dataset unreadable: {root}")
        return snap.info or {}, {ep.get("episode_index", -1): ep for ep in snap.episodes or ()}

    old, oe = metadata(old_root)
    new, ne = metadata(new_root)
    _diff_metadata(old, new, out)
    _diff_episodes(oe, ne, out)
    _diff_video_sizes(old_root, new_root, out)
    _diff_stats(old_root, new_root, out)
    return out


def render_diff(report: DiffReport) -> str:
    """Markdown rendering of a diff report."""
    lines = [f"# Dataset diff: {report.old_root} → {report.new_root}", ""]
    if not report.has_differences():
        return "\n".join([*lines, "No differences found."])
    sections = [
        ("Structure", report.structural),
        ("Features", report.features),
        ("Episodes added", [f"ep {i}" for i in report.episodes_added]),
        ("Episodes removed", [f"ep {i}" for i in report.episodes_removed]),
        ("Episode lengths", report.length_changed),
        ("Video pointers", report.video_repointed),
        ("Video file sizes", report.video_resized),
        ("stats.json", report.stats_changed),
    ]
    for title, items in sections:
        if items:
            lines.append(f"## {title} ({len(items)})")
            lines.extend(f"- {item}" for item in items[:20])
            if len(items) > 20:
                lines.append(f"- … and {len(items) - 20} more")
            lines.append("")
    return "\n".join(lines)
