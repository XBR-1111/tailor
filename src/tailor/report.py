"""Terminal and JSON report rendering for `tailor check`."""

import json
from dataclasses import asdict

from rich.console import Console
from rich.table import Table

from tailor.model import CheckResult, Status, summarize

_STATUS_STYLE = {
    Status.PASS: "[green]PASS[/green]",
    Status.WARN: "[yellow]WARN[/yellow]",
    Status.FAIL: "[red]FAIL[/red]",
    Status.SKIP: "[dim]SKIP[/dim]",
}


def _counts(results: list[CheckResult]) -> tuple[int, int, int, int]:
    fails, warns, passes = summarize(results)
    skips = sum(r.status == Status.SKIP for r in results)
    return fails, warns, passes, skips


def _summary(fails: int, warns: int, passes: int, skips: int) -> str:
    summary = f"{passes} passed, {warns} warn, {fails} failed"
    return summary + (f", {skips} skipped" if skips else "")


def render_terminal(results: list[CheckResult], dataset: str) -> None:
    console = Console()
    fails, warns, passes, skips = _counts(results)
    table = Table(title=f"tailor — acceptance report: {dataset}", show_lines=False)
    table.add_column("check", style="bold")
    table.add_column("status", justify="center")
    table.add_column("detail")
    for r in results:
        table.add_row(r.name, _STATUS_STYLE[r.status], r.message)
    console.print(table)
    verdict = "[red]REJECTED[/red]" if fails else "[green]ACCEPTED[/green]"
    console.print(f"{verdict}  ·  {_summary(fails, warns, passes, skips)}")


def render_json(results: list[CheckResult], dataset: str, *, scope: dict | None = None) -> str:
    fails, warns, passes, skips = _counts(results)
    return json.dumps(
        {
            "dataset": dataset,
            **({"scope": scope} if scope is not None else {}),
            "verdict": "rejected" if fails else "accepted",
            "summary": {"passed": passes, "warn": warns, "failed": fails, "skipped": skips},
            "checks": [asdict(r) for r in results],
        },
        indent=2,
        ensure_ascii=False,
    )


def render_markdown(results: list[CheckResult], dataset: str) -> str:
    """PR/dataset-card friendly report."""
    fails, warns, passes, skips = _counts(results)
    verdict = "REJECTED" if fails else ("ACCEPTED WITH WARNINGS" if warns else "ACCEPTED")
    icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌", "SKIP": "➖"}  # noqa: RUF001
    summary = _summary(fails, warns, passes, skips)
    lines = [
        "# tailor — acceptance report",
        "",
        f"**Dataset:** `{dataset}`",
        "",
        f"**Verdict:** {verdict} — {summary}",
        "",
        "| check | status | detail |",
        "| --- | --- | --- |",
    ]
    for r in results:
        detail = r.message.replace("|", r"\|")
        lines.append(f"| `{r.name}` | {icon[r.status]} {r.status.value} | {detail} |")
    return "\n".join(lines) + "\n"
