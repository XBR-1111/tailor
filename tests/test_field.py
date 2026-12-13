import json

import av
import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from typer.testing import CliRunner

from tailor.alignment import cameras
from tailor.cli import app
from tailor.field import idle_report
from tailor.ledger import dataset_fingerprint
from tailor.loader import _episode_parquet_path, load_snapshot
from tailor.model import DatasetSnapshot
from test_expectations import make_fixture


def invoke(*args, code=0):
    r = CliRunner().invoke(app, list(map(str, args)))
    assert r.exit_code == code, (r.output, r.exception)
    return r.stdout


def save(path, data):
    path.write_text(json.dumps(data))
    return path


def test_alignment_video_events(tmp_path):
    root = make_fixture(tmp_path)
    snap = load_snapshot(root)
    camera, (video, _, _) = next(iter(cameras(snap, snap.episodes[0]).items()))
    with av.open(str(video), "w") as output:
        stream = output.add_stream("mpeg4", rate=10)
        stream.width = stream.height = 32
        for i in range(20):
            color = 255 if i in (4, 5, 13, 14) else 0
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), color, np.uint8), format="rgb24"
            )
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
    df = snap.frames[0]
    df["trigger"] = [int(i in (3, 4, 12, 13)) for i in range(20)]
    df.to_parquet(_episode_parquet_path(root, 0))
    signals = {
        "sensor": {"column": "trigger", "threshold": 0.5},
        "led": {"camera": camera, "roi": [2, 2, 12, 12], "threshold": 128},
    }
    spec = {"reference": "sensor", "signals": signals, "windows": {"a": [0, 1], "b": [1, 2]}}

    def run(ms, code):
        cfg = save(tmp_path / "config.json", spec)
        out = invoke(
            "alignment",
            root,
            "--episode",
            0,
            "--config",
            cfg,
            "--tolerance-ms",
            ms,
            "--json",
            code=code,
        )
        if code != 2:
            return json.loads(out)["episodes"][0]
        return None

    row = run(20, 1)
    assert row["status"] == "FAIL"
    assert row["streams"][0]["median_offset_ms"] == pytest.approx(100, abs=0.001)
    assert run(120, 0)["streams"][0]["matched"] == 2
    signals["sensor"]["edge"] = "falling"
    assert run(120, 0)["events_s"]["sensor"]["a"] == pytest.approx(0.5)
    spec["windows"] = {"merged": [0, 2]}
    assert run(20, 3)["status"] == "INCOMPLETE"
    signals["led"]["roi"] = [1, 1, 60, 60]
    assert "ROI outside" in str(run(20, 3)["problems"])
    spec["windows"] = {"a": [0, 1], "b": [0.9, 1.9]}
    run(20, 2)


def test_idle_intervals_and_holes(tmp_path):
    x = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    df = pd.DataFrame(
        {
            "action": x,
            "observation.state": x,
            "timestamp": np.arange(9) / 2,
            "frame_index": range(9),
        }
    )
    snap = DatasetSnapshot(
        tmp_path, {"fps": 2}, [{"episode_index": 4, "length": 9}], frames={4: df}
    )
    row = idle_report(snap, 1, 0, "both")
    assert row["by_position_s"] == {"head": 1, "middle": 1, "tail": 1}
    assert row["stationary_s"] == 3 and row["observed_s"] == 4
    assert idle_report(snap, 1, 1, "action")["by_position_s"] == {"whole": 4}
    df.loc[8, "timestamp"] = 8
    assert idle_report(snap, 1, 0, "both")["unassessed"]
    root = make_fixture(tmp_path, "nan")
    assert json.loads(invoke("idle", root, "--json", code=3))["unassessed"]
    invoke("idle", root, "--epsilon", "nan", code=2)


@pytest.mark.parametrize("fmt", ["v2.1", "v3.0"])
def test_coverage_labels_and_quotas(tmp_path, fmt):
    root = make_fixture(tmp_path, fmt=fmt)
    labels = tmp_path / "labels.csv"
    labels.write_text("episode_index,scene,operator\n0,left,A\n1,left,B\n")
    quotas = save(tmp_path / "plan.json", {"scene": {"left": 1, "right": 2}})
    cmd = ("coverage", root, "--labels", labels, "--quotas", quotas, "--json")
    report = json.loads(invoke(*cmd))
    assert report["missing"] == {"task": 0, "scene": 1, "operator": 1}
    assert [(r["value"], r["needed"]) for r in report["plan"]] == [("right", 2)]
    assert report["distribution"][0]["count"] == 3
    labels.write_text("episode_index,scene\n0,a\n0,b\n")
    invoke(*cmd, code=2)


def test_review_workflow(tmp_path):
    root = make_fixture(tmp_path, "nan", fmt="v3.0")
    page = tmp_path / "player.html"
    report = tmp_path / "check.json"
    report.write_text(invoke("check", root, "--json", code=1))
    invoke("view", root, "--episode", 1, "--report", report, "--html", page)
    html = page.read_text()
    assert "file:" in html and "observation.state[0]" in html and "__DATA__" not in html
    invoke("view", root, "--html", page, code=2)
    invoke("view", root, "--html", root / "player.html", code=2)
    invoke("view", root, "--episode", 88, code=2)
    queue = tmp_path / "review.xlsx"
    mark = {"frame": 7, "episode": 1, "decision": "recapture", "notes": "=1+2"}
    marks = save(tmp_path / "m.json", {"fingerprint": dataset_fingerprint(root), "marks": [mark]})
    cmd = ("rework", root, "--marks", marks, "--output", queue, "--json")
    rows = json.loads(invoke(*cmd))["rows"]
    assert any(r["check"] == "nan_inf" and r["episode"] == 1 for r in rows)
    sheet = load_workbook(queue)["Review"]
    note = sheet.cell(sheet.max_row, sheet.max_column)
    assert note.value == "=1+2" and note.data_type == "s"
    invoke(*cmd, code=2)
    save(marks, {"fingerprint": "wrong", "marks": [mark]})
    invoke("rework", root, "--marks", marks, code=2)


def test_missing_video_and_shard_evidence(tmp_path):
    root = make_fixture(tmp_path, fmt="v3.0")
    video = next(root.rglob("*.mp4"))
    video.rename(tmp_path / "moved.mp4")
    rows = json.loads(invoke("rework", root, "--json"))["rows"]
    assert {r["episode"] for r in rows if r["kind"] == "missing_video"} == {0, 1, 2}
    parquet = next((root / "data").rglob("*.parquet"))
    parquet.rename(tmp_path / "moved.parquet")
    rows = json.loads(invoke("rework", root, "--json"))["rows"]
    assert {r["episode"] for r in rows if r["kind"] == "missing_data"} == {0, 1, 2}


def test_linked_reports_and_incomplete_alignment(tmp_path):
    root = make_fixture(tmp_path)
    cfg = save(
        tmp_path / "config.json",
        {
            "reference": "state",
            "signals": {
                "state": {
                    "column": "observation.state",
                    "threshold": 0,
                    "time_column": "timestamp",
                },
                "grip": {"column": "missing", "threshold": 0},
            },
            "windows": {"test": [0, 1]},
        },
    )
    out = invoke("alignment", root, "--config", cfg, "--tolerance-ms", 5, "--json", code=3)
    data = json.loads(out)
    assert len(data["episodes"]) == 3
    assert "missing numeric channel" in str(data)
    data["episodes"][0]["events_s"]["state"] = {"test": 0.2}
    report = save(tmp_path / "report.json", data)
    page = tmp_path / "events.html"
    invoke("view", root, "--report", report, "--html", page)
    assert "state \\u00b7 test" in page.read_text()
    report.write_text(invoke("idle", root, "--epsilon", 100, "--json"))
    page = tmp_path / "idle.html"
    invoke("view", root, "--report", report, "--html", page)
    assert "whole" in page.read_text()
    save(report, {"dataset": "wrong"})
    invoke("view", root, "--report", report, "--html", tmp_path / "wrong.html", code=2)


def test_alignment_half_open_windows(tmp_path):
    from tailor.alignment import alignment_report

    df = pd.DataFrame(
        {
            "frame_index": range(6),
            "timestamp": np.arange(6) / 2,
            "a": [0, 1, 0, 1, 0, 1],
            "b": [0, 1, 0, 1, 0, 1],
        }
    )
    snap = DatasetSnapshot(
        tmp_path, {"fps": 2}, [{"episode_index": 0, "length": 6}], frames={0: df}
    )
    signals = {key: {"column": key, "threshold": 0.5} for key in "ab"}
    config = save(
        tmp_path / "events.json",
        {
            "reference": "a",
            "signals": signals,
            "windows": {"last": [2.5, 3], "first": [0.5, 1.5], "middle": [1.5, 2.5]},
        },
    )
    row = alignment_report(snap, config, 0)["episodes"][0]
    assert row["status"] == "PASS"
    assert row["events_s"]["b"] == {"first": 0.5, "middle": 1.5, "last": 2.5}
