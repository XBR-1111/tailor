"""Render a local review queue with links to episode windows in shared MP4 files."""

import json
from html import escape
from pathlib import Path
from typing import Any

from tailor.model import CheckResult, Status


def video_findings(details: dict) -> list[dict]:
    items: list[dict[str, Any]] = list(details.get("issues", []))
    for hit in details.get("flicker", []):
        items.append(
            {
                **hit,
                "kind": "flicker",
                "message": f"Suspected flicker · {hit['frequency_hz']} Hz",
            }
        )
    return items


def review_html(root: Path, results: list[CheckResult], label: str) -> str:
    rows = []
    for result in results:
        if result.status not in (Status.WARN, Status.FAIL):
            continue
        details = result.details
        items = video_findings(details)
        if not items:
            items = [{"episode": idx} for idx in details.get("episodes", [])] or [{}]
        for item in items:
            kind = item.get("kind", result.name)
            ep = item.get("episode", "—")
            camera = escape(item.get("camera", "—"))
            message = escape(item.get("message", result.message))
            clip = ""
            if kind in ("empty", "timestamps", "undecodable"):
                clip = "No playable interval"
            elif "video" in item:
                path = (root / item["video"]).resolve()
                if path.is_relative_to(root.resolve()) and path.suffix.lower() == ".mp4":
                    offset = item["video_offset_s"]
                    start = item.get("start_s", 0.0)
                    end = item.get("end_s")
                    fragment = f"#t={offset + start:.6f}"
                    text = "Open video"
                    if end is not None:
                        fragment += f",{offset + end:.6f}"
                        text = f"{start:.3f}-{end:.3f} s"
                    clip = f'<a href="{escape(path.as_uri() + fragment)}" '
                    clip += f'target="_blank" rel="noopener">{text}</a>'
            level = "WARN" if kind == "flicker" and details.get("issues") else result.status.value
            rows.append(
                f'<tr><td class="{level}">{level}</td><td>{ep}</td>'
                f"<td>{camera}</td><td>{escape(kind)}</td><td>{message}</td><td>{clip}</td></tr>"
            )
    audit = escape(
        json.dumps(
            [
                {"check": r.name, "status": r.status, "message": r.message, "details": r.details}
                for r in results
            ],
            ensure_ascii=False,
            indent=2,
        )
    )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tailor · Review</title>
<style>
body{margin:4vw;color:#182b39;font:16px/1.5 system-ui}input{padding:.65em;width:min(95%,32em)}
.wrap{overflow:auto;margin:1.5em 0}table{border-collapse:collapse;width:100%;text-align:left}
td,th{padding:.7em;border-bottom:1px solid #d9e4ec}th{background:#edf3f6}
.FAIL{color:#a32822}.WARN{color:#915300}a{color:#00645b;white-space:nowrap}
h1{line-height:1.1}pre{overflow:auto;background:#f4f7f8;padding:1em}
</style><h1>Tailor · Review</h1>"""
        + f"""<p>{escape(label)} · {len(rows)} findings</p>
<p>Episode-relative times. Links open the matching local video window.</p>
<input id="query" type="search" aria-label="Filter findings"
 placeholder="Filter by camera, issue or episode">
<div class="wrap"><table><thead><tr><th>Level</th><th>Episode</th><th>Camera</th><th>Check</th>
<th>Finding</th><th>Video</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<details><summary>All checks and evidence</summary><pre>{audit}</pre></details>"""
        + """
<script>document.querySelector('#query').oninput=function(){
for(const row of document.querySelectorAll('tbody tr')){
row.hidden=!row.textContent.toLowerCase().includes(this.value.trim().toLowerCase())
}}</script></html>"""
    )
