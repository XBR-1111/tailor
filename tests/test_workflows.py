"""Exercise each new workflow at its public CLI boundary."""

import json
import os
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from tailor.cli import app
from tailor.loader import load_snapshot
from tailor.model import CheckResult, Status
from tailor.review import review_html
from tailor.sync import diagnose
from test_expectations import make_fixture

runner = CliRunner()


def test_batch_preserves_order_and_continues(tmp_path):
    good = make_fixture(tmp_path, "nan", fmt="v3.0")
    other = make_fixture(tmp_path)
    result = runner.invoke(
        app, ["batch", str(good), str(tmp_path / "missing"), str(other), "--jobs", "2", "--json"]
    )
    assert result.exit_code == 2, result.output
    report = json.loads(result.stdout)
    assert [r["exit_code"] for r in report["results"]] == [1, 2, 0]
    assert report["total"] == 3
    assert report["accepted"] == report["errors"] == report["rejected"] == 1


def test_batch_reuses_worker_and_recovers_after_crash(tmp_path, monkeypatch):
    good = make_fixture(tmp_path).rename(tmp_path / "数据 集")
    bad = make_fixture(tmp_path, "nan")
    crash = make_fixture(tmp_path, "missing-file").rename(tmp_path / "crash")
    log = tmp_path / "workers"
    (tmp_path / "sitecustomize.py").write_text(
        f"""
import os
from tailor.expectations import EXPECTATIONS
original = EXPECTATIONS["video_files"]
def probe(snap, cfg):
    with open({str(log)!r}, "a") as f:
        print(os.getpid(), file=f)
    if snap.root.name == "crash":
        os._exit(7)
    return original(snap, cfg)
EXPECTATIONS["video_files"] = probe
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.getenv("PYTHONPATH", ""))
    result = runner.invoke(app, ["batch", *map(str, [good, bad, crash, good]), "--json"])
    assert result.exit_code == 2, result.output
    rows = json.loads(result.stdout)["results"]
    assert [r["exit_code"] for r in rows] == [0, 1, 2, 0]
    assert rows[0] == rows[-1]
    first, second, failed, last = log.read_text().splitlines()
    assert first == second == failed != last


def test_batch_options_are_forwarded(tmp_path):
    path = make_fixture(tmp_path, "missing-file")
    result = runner.invoke(
        app,
        ["batch", str(path), "--json", "--metadata-only", "--fail-on-skip", "--io-timeout", "20"],
    )
    assert result.exit_code == 3, result.output
    assert json.loads(result.stdout)["results"][0]["scope"]["metadata_only"]


def test_sync_matches_event_ids_and_measures_drift(tmp_path):
    csv = tmp_path / "events.csv"
    csv.write_text(
        "stream,event_id,timestamp_s\nref,a,0\nref,b,10\nref,c,20\n"
        "wrist,b,10.011\nwrist,c,20.012\nwrist,a,0.010\nleft,b,10.001\n"
    )
    result = runner.invoke(
        app, ["sync", str(csv), "--reference", "ref", "--tolerance-ms", "11", "--json"]
    )
    assert result.exit_code == 1
    wrist, left = json.loads(result.stdout)["streams"]
    assert wrist["drift_ppm"] == pytest.approx(100)
    assert wrist["median_offset_ms"] == pytest.approx(11)
    assert wrist["max_abs_ms"] == pytest.approx(12)
    assert wrist["status"] == "FAIL"
    assert left["missing"] == ["a", "c"]
    assert left["drift_ppm"] is None
    assert left["status"] == "INCOMPLETE"
    assert (
        runner.invoke(
            app, ["sync", str(csv), "--reference", "ref", "--tolerance-ms", "12"]
        ).exit_code
        == 3
    )


@pytest.mark.parametrize("bad", ["ref,a,1", "other,a,nan", "ref,b,0", "other,,3"])
def test_invalid_sync_inputs(tmp_path, bad):
    path = tmp_path / "bad.csv"
    path.write_text(f"stream,event_id,timestamp_s\nref,a,0\nother,a,0\n{bad}\n")
    with pytest.raises(ValueError):
        diagnose(path, "ref", 5)


@pytest.mark.parametrize(("fmt", "offset"), [("v2.1", 0), ("v3.0", 2)])
def test_video_report_links_are_episode_relative(tmp_path, fmt, offset):
    ds = make_fixture(tmp_path, "video-flicker", fmt=fmt)
    profile = tmp_path / "profile.yaml"
    profile.write_text("checks:\n  video_content: {enabled: true, flicker_enabled: true}\n")
    html = tmp_path / "review.html"
    args = ["check", str(ds), "-p", str(profile), "--html", str(html), "--json"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    row = next(r for r in report["checks"] if r["name"] == "video_content")
    hit = row["details"]["flicker"][0]
    assert hit["video_offset_s"] == offset
    assert hit["episode"] == 1
    original = html.read_text()
    assert f"#t={offset:.6f},{offset + 1.9:.6f}" in original
    assert "Suspected flicker" in original
    assert runner.invoke(app, args).exit_code == 2
    assert html.read_text() == original


def test_html_escapes_untrusted_strings(tmp_path):
    result = CheckResult("sample", Status.FAIL, "<script>unsafe()</script>")
    text = review_html(tmp_path, [result], "<img src=x>")
    assert "<script>unsafe" not in text
    assert "&lt;img src=x&gt;" in text


def test_video_defect_has_machine_readable_coordinates(tmp_path):
    from tailor.expectations import check_video_content

    ds = make_fixture(tmp_path, "video-freeze", fmt="v3.0")
    result = check_video_content(load_snapshot(ds), {"enabled": True})
    assert result.status == Status.FAIL
    issue = result.details["issues"][0]
    assert issue["episode"] == 1
    assert issue["kind"].startswith("frozen[")
    assert issue["end_s"] > issue["start_s"] >= 0
    assert (ds / issue["video"]).is_file()


def recipe_file(root: Path, ds: Path, **settings) -> Path:
    recipe = root / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump({"version": 1, "dataset": ds.name, "output": "out", **settings})
    )
    return recipe


def test_staged_repairs_and_reencode_preserve_source(tmp_path):
    ds = make_fixture(tmp_path, "dup-timestamp", fmt="v3.0")
    before = {f: f.read_bytes() for f in ds.rglob("*") if f.is_file()}
    recipe = recipe_file(
        tmp_path, ds, clean={"timestamps": True, "stats": True}, reencode={"crf": 18}
    )
    args = ["run", str(recipe), "--json"]
    preview = runner.invoke(app, args)
    assert preview.exit_code == 0, preview.output
    assert not (tmp_path / "out").exists()
    assert json.loads(preview.stdout)["plan"]["drop"] == []
    result = runner.invoke(app, [*args, "--apply"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["operations"]["clean"]["timestamp_rows"] == 19
    assert report["operations"]["reencode"]["frames"] == 60
    assert report["status"] == "accepted"
    ledger = json.loads((tmp_path / "out/meta/tailor_ledger.jsonl").read_text())
    assert ledger["operations"] == report["operations"]
    history = runner.invoke(app, ["provenance", str(tmp_path / "out")])
    assert "19 corrected timestamp" in history.output and "60 frames" in history.output
    assert before == {f: f.read_bytes() for f in ds.rglob("*") if f.is_file()}
    assert not list(tmp_path.glob(".tailor-stage-*"))


@pytest.mark.parametrize(
    "settings",
    [
        {"clean": {"timestamps": "yes"}},
        {"reencode": {"crf": True}},
        {"reencode": {"crf": 52}},
        {"reencode": {}},
    ],
)
def test_invalid_operations_are_rejected(tmp_path, settings):
    recipe = recipe_file(tmp_path, tmp_path / "missing", **settings)
    result = runner.invoke(app, ["run", str(recipe), "--apply"])
    assert result.exit_code == 2
    assert "dataset not found" not in result.output


def test_bad_video_never_publishes_output(tmp_path):
    ds = make_fixture(tmp_path, fmt="v3.0")
    movie = next(ds.rglob("*.mp4"))
    movie.write_bytes(b"broken")
    recipe = recipe_file(
        tmp_path,
        ds,
        reencode={"crf": 18},
        checks={"video_black": {"enabled": False}, "video_streams": {"enabled": False}},
    )
    result = runner.invoke(app, ["run", str(recipe), "--apply"])
    assert result.exit_code == 2, result.output
    assert "could not encode" in result.output
    assert movie.read_bytes() == b"broken"
    assert not (tmp_path / "out").exists()
    assert not list(tmp_path.glob(".tailor-stage-*"))
