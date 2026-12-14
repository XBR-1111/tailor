"""Guard dataset integrity and the amount of work done by metadata commands."""

import json
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from tailor.cli import app
from tailor.diff import diff_datasets
from tailor.expectations import _decode_edge_frames, run_all
from tailor.loader import load_snapshot
from tailor.model import DatasetSnapshot, Status
from tailor.profile import ProfileError, parse_profile
from tailor.stats import RunningStats
from test_expectations import make_fixture

runner = CliRunner()


@pytest.mark.parametrize("fmt", ["v2.1", "v3.0"])
def test_metadata_commands_never_read_frames(tmp_path, monkeypatch, fmt):
    root = make_fixture(tmp_path, fmt=fmt)
    seen = []
    read = pd.read_parquet

    def record(path, *args, **kwargs):
        seen.append(path)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", record)
    path = str(root)
    commands = [["diff", path, path], ["provenance", path], ["check", path, "--metadata-only"]]
    if fmt == "v3.0":
        commands.append(["filter", path, "--dry-run", "--drop-episodes", "1"])
    for command in commands:
        result = runner.invoke(app, command)
        assert result.exit_code == 0, result.output
    assert all(p.is_relative_to(root / "meta") for p in seen)


def test_metadata_preflight_is_explicit_and_incomplete(tmp_path):
    ds = make_fixture(tmp_path, "missing-file")
    args = ["check", str(ds), "--json"]
    result = runner.invoke(app, [*args, "--metadata-only", "--fail-on-skip"])
    assert result.exit_code == 3
    report = json.loads(result.stdout)
    assert report["scope"] == {
        "metadata_only": True,
        "episodes_loaded": 0,
        "episodes_total": 3,
        "sample": None,
    }
    assert runner.invoke(app, args).exit_code == 1
    result = runner.invoke(app, [*args, "--max-episodes", "1"])
    assert json.loads(result.stdout)["scope"]["episodes_loaded"] == 1


@pytest.mark.parametrize(
    "extra",
    [
        ["--sample", "unknown"],
        ["--profile", "missing.yaml"],
        ["--metadata-only", "--full"],
        ["--metadata-only", "--max-episodes", "1"],
        [],
    ],
)
def test_cli_input_error_as_json(tmp_path, extra):
    result = runner.invoke(app, ["check", str(tmp_path), "--json", *extra])
    assert result.exit_code == 2
    assert json.loads(result.stdout)["checks"][0]["name"] == "input_error"


@pytest.mark.parametrize("value", [0, -1])
def test_invalid_sample_count(tmp_path, value):
    with pytest.raises(ValueError, match="positive"):
        load_snapshot(tmp_path, value, sample="last")
    assert runner.invoke(app, ["check", str(tmp_path), "--max-episodes", str(value)]).exit_code == 2


@pytest.mark.parametrize(
    "row",
    [
        None,
        [],
        {"episode_index": -1, "length": 3},
        {"episode_index": 1, "length": "3"},
        {"episode_index": 1, "length": 3},
    ],
)
def test_invalid_or_duplicate_episode_metadata(tmp_path, row):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text('{"codebase_version":"v2.1"}')
    (meta / "episodes.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(row))
    assert not load_snapshot(tmp_path).readable


@pytest.mark.parametrize(
    ("name", "key", "value"),
    [
        ("fps", "allowed", [True]),
        ("fps", "allowed", "30"),
        ("timestamps", "spacing_tolerance", float("nan")),
        ("episode_lengths", "min", 2.5),
        ("training_readiness", "chunk_size", 0),
        ("video_content", "frozen_ignore", ["wrong"]),
        ("video_black", "dark_share", 1.1),
        ("video_black", "head_frames", 0),
        ("video_streams", "duration_tol", -1),
        ("portability", "allowed_extra", [""]),
        ("nan_inf", "mask_suffix", 5),
        ("codebase_version", "allowed", [3]),
    ],
)
def test_invalid_thresholds(name, key, value):
    with pytest.raises(ProfileError, match=key):
        parse_profile({"checks": {name: {key: value}}})


@pytest.mark.parametrize("stats", ["[]", "{", '{"action":{"min":[1]}}'])
def test_bad_stats_are_reported(tmp_path, stats):
    ds = make_fixture(tmp_path)
    (ds / "meta/stats.json").write_text(stats)
    results = {r.name: r.status for r in run_all(load_snapshot(ds))}
    assert results["stats_recompute"] == Status.FAIL


def test_inconsistent_rows_and_negative_task_do_not_crash(tmp_path):
    snap = load_snapshot(make_fixture(tmp_path))
    snap.frames[0].at[3, "action"] = np.array([2, 3])
    snap.frames[0]["timestamp"] = "bad"
    snap.episodes[0]["task_index"] = -1
    failed = {r.name for r in run_all(snap) if r.status == Status.FAIL}
    assert {"timestamps", "state_action_dims", "task_indices"} <= failed


def test_digest_preserves_column_identity(tmp_path):
    snap = DatasetSnapshot(
        tmp_path,
        frames={
            0: pd.DataFrame({"action": [1.0, 2.0]}),
            1: pd.DataFrame({"observation.state": [1.0, 2.0]}),
        },
    )
    assert snap.trajectory_digest(0) != snap.trajectory_digest(1)


def test_video_removal_detected(tmp_path):
    a = make_fixture(tmp_path / "a")
    b = make_fixture(tmp_path / "b", "missing-video")
    assert any("removed" in msg for msg in diff_datasets(a, b).video_resized)


def test_merge_after_read_matches_numpy():
    stats = RunningStats()
    x = np.random.default_rng(0).normal(size=(500, 3)) + 1e6
    for i, batch in enumerate(np.array_split(x, 100)):
        stats.update(batch)
        assert stats.count[0] == (i + 1) * 5
    np.testing.assert_allclose(stats.std, x.std(axis=0))
    with pytest.raises(ValueError, match="width"):
        stats.update(np.ones((2, 1)))


def test_black_tail_after_long_keyframe_interval(tmp_path: Path):
    path = tmp_path / "closing.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width = stream.height = 32
        stream.options = {"x264-params": "keyint=250:scenecut=0"}
        for i in range(150):
            rgb = np.full((32, 32, 3), 127 if i < 126 else 0, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    assert _decode_edge_frames(path, 24, 24, None) == ([False] * 24, [True] * 24)


@pytest.mark.parametrize("spec", ["0:4", "2:1", "invalid", None])
def test_single_split_is_validated(tmp_path, spec):
    snap = load_snapshot(make_fixture(tmp_path), metadata_only=True)
    snap.info["splits"] = {"train": spec}
    snap.info["total_episodes"] = 8
    failed = {r.name for r in run_all(snap) if r.status == Status.FAIL}
    assert {"episodes_metadata", "splits"} <= failed


def test_frame_indices_are_checked_before_arithmetic(tmp_path):
    snap = load_snapshot(make_fixture(tmp_path))
    snap.frames[0]["frame_index"] = "bad"
    snap.frames[0]["task_index"] = -1
    failed = {r.name for r in run_all(snap) if r.status == Status.FAIL}
    assert {"frame_continuity", "index_column", "task_indices"} <= failed
