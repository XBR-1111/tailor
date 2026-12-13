import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from tailor import watchdog
from tailor.cli import app
from test_expectations import make_fixture


def test_watchdog_preserves_completed_report_and_exit_code(tmp_path: Path) -> None:
    ds = make_fixture(tmp_path, "nan")
    report = tmp_path / "check report.md"
    result = CliRunner().invoke(
        app,
        [
            "check",
            "--io-timeout",
            "15",
            "--json",
            "--markdown",
            str(report),
            "--max-episodes",
            "1",
            "--sample",
            "first",
            str(ds),
        ],
    )
    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["verdict"] == "accepted"
    assert "Checking video_files" in result.stderr
    assert report.is_file()


def test_watchdog_reports_timeout_when_video_check_blocks(tmp_path: Path) -> None:
    ds = make_fixture(tmp_path)
    (tmp_path / "sitecustomize.py").write_text(
        "import time\n"
        "from tailor.expectations import EXPECTATIONS\n"
        "def blocked(*args):\n"
        "    time.sleep(30)\n"
        "EXPECTATIONS['video_files'] = blocked\n"
    )
    pythonpath = os.pathsep.join(filter(None, (str(tmp_path), os.environ.get("PYTHONPATH"))))
    proc = subprocess.run(
        [sys.executable, "-m", "tailor.cli", "check", str(ds), "--json", "--io-timeout", "5"],
        capture_output=True,
        text=True,
        timeout=12,
        env=os.environ | {"PYTHONPATH": pythonpath},
    )
    assert proc.returncode == 124, (proc.stdout, proc.stderr)
    assert "Checking video_files" in proc.stderr
    assert "check timed out after 5s" in proc.stderr
    data = json.loads(proc.stdout)
    assert [(item["name"], item["status"]) for item in data["checks"]] == [
        ("check_timeout", "FAIL")
    ]


def test_watchdog_returns_even_if_killed_worker_stays_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A hard-mounted operation may stay blocked after the signal is sent.
    signals = []
    worker = SimpleNamespace(pid=123, poll=lambda: None, kill=lambda: signals.append("killed"))
    ticks = iter([0.0, 2.0])
    monkeypatch.setattr(watchdog, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(watchdog.subprocess, "Popen", lambda *args, **kwargs: worker)
    if os.name == "posix":
        monkeypatch.setattr(os, "killpg", lambda pid, sig: signals.append((pid, sig)))

    assert watchdog.supervise_check(["check", "dataset"], timeout=1) is None
    assert signals == ([(123, watchdog.signal.SIGKILL)] if os.name == "posix" else ["killed"])
