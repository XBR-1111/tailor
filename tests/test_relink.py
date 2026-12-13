"""An orphan MP4 is evidence to review, not permission to guess at a mapping."""

import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from tailor.cli import app
from tailor.expectations import check_video_sync
from tailor.ledger import read_ledger, render_ledger
from tailor.loader import load_snapshot
from tailor.model import Status
from tailor.relink import relink
from test_expectations import make_fixture

runner = CliRunner()
KEY = "observation.images.top"
FILE = f"videos/{KEY}/file_index"
FROM = f"videos/{KEY}/from_timestamp"
TO = f"videos/{KEY}/to_timestamp"


def detached(tmp_path: Path) -> Path:
    return make_fixture(tmp_path, "video-detached", fmt="v3.0")


def test_relink_only_changes_video_pointer_and_records_evidence(tmp_path):
    ds = detached(tmp_path)
    out = tmp_path / "fixed"
    before = {p.relative_to(ds): p.read_bytes() for p in ds.rglob("*") if p.is_file()}
    cmd = ["relink", str(ds), "-o", str(out), "--json"]
    preview = runner.invoke(app, cmd)
    assert preview.exit_code == 0, preview.output
    diagnostic = runner.invoke(app, ["check", str(ds), "--json"])
    assert diagnostic.exit_code == 1
    checks = {r["name"]: r["details"] for r in json.loads(diagnostic.stdout)["checks"]}
    assert checks["video_streams"]["suggestion"] == "relink"
    assert checks["video_streams"]["outside_video"][0]["duration_s"] == 4.0
    assert len(checks["video_files"]["orphans"][KEY]) == 1
    plan = json.loads(preview.stdout)
    assert not out.exists()
    assert plan["changes"][0]["old_span_s"] == [4, 6]
    assert plan["changes"][0]["new_span_s"] == [0, 2]
    result = runner.invoke(app, [*cmd, "--apply"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "accepted"
    for file, data in before.items():
        assert (ds / file).read_bytes() == data
        if not file.is_relative_to("meta/episodes"):
            assert (out / file).read_bytes() == data
    file = next(ds.glob("meta/episodes/*/*.parquet")).relative_to(ds)
    a, b = pq.read_table(ds / file), pq.read_table(out / file)
    assert a.schema.equals(b.schema, check_metadata=True)
    assert [(i, c) for i in range(3) for c in a.column_names if not a[c][i].equals(b[c][i])] == [
        (2, FILE),
        (2, FROM),
        (2, TO),
    ]
    events = read_ledger(out)
    assert events[0]["changes"] == plan["changes"]
    assert "relink  ep 2" in render_ledger(events)
    assert runner.invoke(app, ["relink", str(out)]).exit_code == 1
    assert runner.invoke(app, [*cmd, "--apply"]).exit_code == 2


@pytest.mark.parametrize("issue", ["ambiguous", "missing", "truncated", "wrong-length", "symlink"])
def test_relink_refuses_ambiguous_or_unusable_candidate(tmp_path, issue):
    ds = detached(tmp_path)
    mp4 = next(ds.glob("videos/*/*/file-001.mp4"))
    if issue == "ambiguous":
        shutil.copyfile(mp4, mp4.with_name("file-002.mp4"))
    elif issue == "missing":
        mp4.unlink()
    elif issue == "truncated":
        mp4.write_bytes(b"truncated")
    elif issue == "wrong-length":
        shutil.copyfile(mp4.with_name("file-000.mp4"), mp4)
    else:
        (ds / "shortcut").symlink_to(mp4)
    out = tmp_path / "out"
    result = runner.invoke(app, ["relink", str(ds), "--json", "--apply", "-o", str(out)])
    assert result.exit_code == 2, result.output
    assert json.loads(result.stdout)["status"] == "blocked"
    assert not out.exists()


def test_relink_blocks_unsafe_targets_and_discards_failed_recheck(tmp_path):
    ds = detached(tmp_path)
    for dest in [None, ds, ds / "nested", tmp_path]:
        with pytest.raises(ValueError):
            relink(ds, dest, apply=True)
    out = tmp_path / "fixed"
    report = relink(ds, out, apply=True, profile={"fps": {"allowed": [100]}})
    assert report["status"] == "rejected"
    assert not out.exists() and not list(tmp_path.glob(".tailor-relink-*"))


def test_never_relink_partial_overrun_or_valid_pointer(tmp_path):
    ds = make_fixture(tmp_path, "video-mismatch", fmt="v3.0")
    with pytest.raises(ValueError, match="whole episode"):
        relink(ds, None, apply=False)
    orphan = make_fixture(tmp_path, "orphan-shard", fmt="v3.0")
    assert relink(orphan, None, apply=False)["status"] == "no_match"
    with pytest.raises(ValueError, match=r"v3\.0"):
        relink(make_fixture(tmp_path), None, apply=False)


def test_file_local_camera_origins_do_not_indicate_drift(tmp_path):
    snap = load_snapshot(make_fixture(tmp_path, "video-desync", fmt="v3.0"))
    assert check_video_sync(snap).status == Status.WARN
    ep = snap.episodes[1]
    prefix = "videos/observation.images.wrist/"
    ep[prefix + "file_index"] = 1
    ep[prefix + "from_timestamp"] = 0.0
    ep[prefix + "to_timestamp"] = 2.0
    assert check_video_sync(snap).status == Status.PASS
    ep[prefix + "to_timestamp"] = 2.2
    assert check_video_sync(snap).details["episodes"] == [1]


@pytest.mark.parametrize("fmt", ["v2.1", "v3.0"])
def test_inspect_embeds_frames_and_matching_values(tmp_path, fmt):
    ds = make_fixture(tmp_path, fmt=fmt)
    report = tmp_path / "episode.html"
    cmd = ["inspect", str(ds), "--episode", "1", "--samples", "3", "--html", str(report)]
    result = runner.invoke(app, cmd)
    assert result.exit_code == 0, result.output
    page = report.read_text()
    assert page.count("data:image/jpeg;base64,") == 3
    assert page.count("Frame data (1 rows)") == 3
    assert "observation.state" in page and "action" in page
    assert "Frame 19" in page
    assert runner.invoke(app, cmd).exit_code == 2
    assert runner.invoke(app, [*cmd[:-1], str(ds / "new.html")]).exit_code == 2


def test_inspect_candidate_never_falls_back_to_previous_frames(tmp_path):
    ds = detached(tmp_path)
    cmd = ["inspect", str(ds), "--episode", "2", "--samples", "3", "--html"]
    before = tmp_path / "before.html"
    preview = tmp_path / "preview.html"
    assert runner.invoke(app, [*cmd, str(before)]).exit_code == 0
    assert before.read_text().count("Frame unavailable") == 3
    assert runner.invoke(app, [*cmd, str(preview), "--candidate"]).exit_code == 0
    html = preview.read_text()
    assert "CANDIDATE" in html and html.count("data:image/jpeg;base64,") == 3
    assert "file-001.mp4" in html
    assert load_snapshot(ds).episodes[-1][FILE] == 0


def test_sparse_inspect_matches_sequential_across_shared_shard(tmp_path):
    from tailor.inspector import _rows, _sample

    root = make_fixture(tmp_path, fmt="v3.0", frames=90)
    video = next(root.rglob("*.mp4"))
    offsets = [0, 0.2, 3.6, 6.8, 8.9, 9.1]
    sparse = _sample(video, 9, 18, offsets, 10)
    assert list(sparse) == list(range(5))
    assert sparse == _sample(video, 9, 18, offsets, 10, sparse=False)
    ep = load_snapshot(root, metadata_only=True).episodes[1]
    before = _rows(root, ep, True, [0, 36, 89])
    assert [len(v) for v in before.values()] == [1, 1, 1]
    file = next((root / "data").rglob("*.parquet"))
    pq.write_table(pq.read_table(file), file, row_group_size=30)
    assert _rows(root, ep, True, [0, 36, 89]) == before
