"""Export review decisions and evidence without editing source files."""

import hashlib
import json
from pathlib import Path

from tailor import __version__
from tailor.expectations import _episode_video, _video_keys, run_all
from tailor.ledger import dataset_fingerprint
from tailor.model import DatasetSnapshot, Status
from tailor.review import video_findings

COLUMNS = (
    "episode",
    "level",
    "check",
    "kind",
    "camera",
    "start_s",
    "end_s",
    "video",
    "message",
    "recommendation",
    "decision",
    "notes",
)


def rework_report(snap: DatasetSnapshot, profile: dict | None, marks: Path | None) -> dict:
    fingerprint = dataset_fingerprint(snap.root)
    rows = []
    checks = run_all(snap, profile)
    for check in checks:
        if check.status not in (Status.FAIL, Status.WARN):
            continue
        d = check.details
        items = video_findings(d)
        if check.name == "episode_files" and (
            d.get("missing") or not (snap.root / "data").is_dir()
        ):
            items.extend(
                {"episode": ep["episode_index"], "kind": "missing_data"}
                for ep in snap.episodes or []
                if ep["episode_index"] not in snap.frames
            )
        if check.name == "video_files" and check.status == Status.FAIL:
            for key in _video_keys(snap.info or {}):
                if Path(key).name != key or key in ("", ".", ".."):
                    continue
                for ep in snap.episodes or ():
                    path = _episode_video(snap, key, ep)
                    if path is not None and not path.is_file():
                        items.append(
                            {
                                "episode": ep["episode_index"],
                                "camera": key,
                                "kind": "missing_video",
                                "video": str(path.relative_to(snap.root)),
                            }
                        )
        for hit in d.get("outside_video", []):
            items.append(
                {
                    "episode": hit["episode"],
                    "camera": hit["camera"],
                    "video": hit["video"],
                    "kind": "outside_video",
                    "message": json.dumps(hit),
                }
            )
        if not items:
            items = [{"episode": i} for i in d.get("episodes", [])] or [{}]
        for item in items:
            kind = item.get("kind", check.name)
            advice = "review"
            if (
                kind == "outside_video"
                and d.get("suggestion")
                and item["episode"] == (snap.episodes or [])[-1]["episode_index"]
            ):
                advice = "preview relink"
            elif kind in ("empty", "undecodable", "missing_video", "missing_data"):
                advice = "recover original or recapture"
            elif check.name in ("stats_recompute", "timestamps"):
                advice = "preview clean"
            rows.append(
                dict(
                    item,
                    level="WARN" if kind == "flicker" and d.get("issues") else check.status.value,
                    check=check.name,
                    kind=kind,
                    recommendation=advice,
                    message=item.get("message", check.message),
                    decision="",
                    notes="",
                )
            )
    if marks:
        data = json.loads(marks.read_text())
        if data["fingerprint"] != fingerprint or not isinstance(data["marks"], list):
            raise ValueError("review belongs to a different dataset or is invalid")
        lengths = {ep["episode_index"]: ep["length"] for ep in snap.episodes or []}
        for mark in data["marks"]:
            idx, frame, decision = mark["episode"], mark["frame"], mark["decision"]
            if (
                type(idx) is not int
                or type(frame) is not int
                or not 0 <= frame < lengths.get(idx, 0)
                or decision not in ("keep", "review", "recapture")
                or not snap.fps
            ):
                raise ValueError("invalid review mark")
            rows.append(
                {
                    "episode": idx,
                    "level": "MANUAL",
                    "check": "operator",
                    "kind": "mark",
                    "start_s": frame / snap.fps,
                    "message": f"frame {frame}",
                    "decision": decision,
                    "notes": str(mark.get("notes", "")),
                }
            )
    return {
        "dataset": str(snap.root.resolve()),
        "fingerprint": fingerprint,
        "version": __version__,
        "profile_sha256": hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest(),
        "skipped": ", ".join(c.name for c in checks if c.status == Status.SKIP),
        "rows": rows,
    }


def save_queue(root: Path, path: Path, report: dict) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    if path.resolve().is_relative_to(root.resolve()) or path.suffix.lower() != ".xlsx":
        raise ValueError("use a new .xlsx outside the dataset")
    book = Workbook()
    sheet = book.active
    sheet.title = "Review"
    sheet.append(COLUMNS)
    for item in report["rows"]:
        sheet.append([item.get(k) for k in COLUMNS])
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions
    meta = book.create_sheet("Source")
    meta.append(["Field", "Value"])
    for key, value in report.items():
        if key != "rows":
            meta.append([key, value])
    for ws in (sheet, meta):
        for row in ws:
            for cell in row:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="145C58")
            ws.column_dimensions[cell.column_letter].width = (
                48 if cell.value in ("message", "notes", "Value", "video") else 24
            )
    with path.open("xb") as file:
        book.save(file)
