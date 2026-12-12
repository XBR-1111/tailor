"""Isolate independent checks in bounded child processes."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def batch_check(paths: list[Path], jobs: int, options: list[str]) -> dict:
    def check(path: Path) -> dict:
        args = [sys.executable, "-m", "tailor.cli", "check", "--json", *options, "--", str(path)]
        try:
            child = subprocess.run(args, capture_output=True, text=True, check=False)
            report = json.loads(child.stdout)
            if not isinstance(report, dict) or "checks" not in report:
                raise ValueError("invalid check report")
        except (OSError, ValueError) as exc:
            return {"dataset": str(path), "exit_code": 2, "error": str(exc)}
        return {"exit_code": child.returncode, **report}

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(check, paths))
    codes = [row["exit_code"] for row in results]
    return {
        "total": len(paths),
        "accepted": codes.count(0),
        "rejected": codes.count(1),
        "timed_out": codes.count(124),
        "incomplete": codes.count(3),
        "errors": sum(c not in (0, 1, 3, 124) for c in codes),
        "results": results,
    }
