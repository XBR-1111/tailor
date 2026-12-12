import json
import os
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from tailor import expectations as checks
from tailor.cli import app
from tailor.loader import load_snapshot
from tailor.model import Status
from tailor.video_cache import cached_measures
from test_expectations import make_fixture

runner = CliRunner()
profile = Path(__file__).resolve().parents[1] / "examples/video-review.yaml"
cfg = {"enabled": True, "flicker_enabled": True}


@pytest.mark.parametrize("fmt", ["v2.1", "v3.0"])
def test_targeted_recheck(tmp_path, fmt):
    root = make_fixture(tmp_path, "video-flicker", fmt)
    snap = load_snapshot(root, episode_ids={1})
    assert set(snap.frames) == {1}
    result = checks.check_video_content(snap, cfg)
    assert result.status == Status.WARN
    assert result.details["flicker_segments_scanned"] == 1
    assert result.details["flicker"][0]["episode"] == 1
    assert (
        checks.check_video_content(load_snapshot(root, episode_ids={0, 2}), cfg).status
        == Status.PASS
    )


def test_window_preserves_blur_phase_and_freeze_boundary(tmp_path, monkeypatch):
    root = make_fixture(tmp_path, "video-flicker", "v3.0")
    video = next(root.rglob("*.mp4"))
    decode = checks._decode_content_measures
    full = decode(video, flicker=True)
    part = decode(video, flicker=True, intervals=[(2.3, 3.9)])
    assert part["t"] == full["t"][22:39]
    for key in ("ident", "exact", "mad", "flicker_luma", "mean", "std", "dark"):
        assert part[key][1:] == full[key][23:39]
    for key in ("lap_t", "lap99"):
        assert part[key] == full[key][5:8]

    split = decode(video, intervals=[(4, 6), (0, 2)])
    assert split["t"] == full["t"][:20] + full["t"][39:]
    assert split["exact"][21:] == full["exact"][40:]

    def failed_seek(*args):
        raise ValueError("irregular timestamps")

    monkeypatch.setattr(checks, "_measure_window", failed_seek)
    assert decode(video, intervals=[(2.3, 3.9)])["t"] == full["t"]


def test_partial_parquet_still_validates_whole_index(tmp_path):
    root = make_fixture(tmp_path, fmt="v3.0")
    table = next((root / "data").rglob("*.parquet"))
    df = pd.read_parquet(table)
    df[df.episode_index != 0].to_parquet(table, index=False)
    snap = load_snapshot(root, episode_ids={2})
    assert set(snap.frames) == {2}
    assert "missing rows" in next(iter(snap.frame_errors.values()))


@pytest.mark.parametrize(
    "args", [["-1"], ["1,,2"], ["99"], ["1", "--metadata-only"], ["1", "--max-episodes", "1"]]
)
def test_bad_selection_is_an_input_error(tmp_path, args):
    root = make_fixture(tmp_path)
    result = runner.invoke(app, ["check", str(root), "--json", "--episodes", *args])
    assert result.exit_code == 2
    assert json.loads(result.stdout)["checks"][0]["name"] == "input_error"


def test_rechecks_reapply_thresholds_and_recover_corrupt_entries(tmp_path, monkeypatch):
    root = make_fixture(tmp_path, "video-flicker", "v3.0")
    snap = load_snapshot(root)
    cache = tmp_path / "cache"
    initial = checks.check_video_content(snap, cfg, cache_dir=cache)
    assert initial.status == Status.WARN
    (entry,) = cache.iterdir()
    with monkeypatch.context() as patch:
        patch.setattr(
            checks, "_decode_content_measures", lambda *a, **kw: pytest.fail("unexpected decode")
        )
        assert checks.check_video_content(snap, cfg, cache_dir=cache) == initial
        strict = cfg | {"flicker_min_rms": 100}
        assert checks.check_video_content(snap, strict, cache_dir=cache).status == Status.PASS
    entry.write_bytes(b"truncated")
    assert checks.check_video_content(snap, cfg, cache_dir=cache) == initial
    assert entry.stat().st_size > 32
    checks.check_video_content(load_snapshot(root, episode_ids={1}), cfg, cache_dir=cache)
    checks.check_video_content(snap, {"enabled": True}, cache_dir=cache)
    assert len(list(cache.iterdir())) == 3


def test_cache_tracks_bytes_and_source_races(tmp_path):
    video = tmp_path / "v"
    video.write_bytes(b"one")
    stamp = video.stat()

    def read(path):
        return {"t": [0.0], "value": path.read_text()}

    def lookup(decode):
        return cached_measures(
            video, directory=tmp_path / "cache", variant=(), decode=decode, progress=None
        )

    assert lookup(read)["value"] == "one"
    video.write_bytes(b"two")
    os.utime(video, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert lookup(read)["value"] == "two"
    video.write_bytes(b"three")

    def changed(path):
        path.write_bytes(b"four")
        return read(path)

    with pytest.raises(OSError, match="changed"):
        lookup(changed)


def test_worker_and_batch_forward_options(tmp_path):
    root = make_fixture(tmp_path, "video-flicker", "v3.0")
    cache = tmp_path / "video cache"
    args = [
        "--json",
        "--episodes",
        "1, 1",
        "--cache-dir",
        str(cache),
        "-p",
        str(profile),
        "--io-timeout",
        "20",
    ]
    result = runner.invoke(app, ["check", str(root), *args])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["scope"]["episode_ids"] == [1]
    assert report["scope"]["episodes_loaded"] == 1
    assert "cache miss" in result.stderr
    assert "cache hit" in runner.invoke(app, ["check", str(root), *args]).stderr
    batch = runner.invoke(app, ["batch", str(root), str(root), "--jobs", "2", *args])
    assert batch.exit_code == 0, batch.output
    assert json.loads(batch.stdout)["results"] == [report | {"exit_code": 0}] * 2


def test_no_writes_inside_source_or_when_disabled(tmp_path):
    root = make_fixture(tmp_path, fmt="v3.0")
    link = tmp_path / "alias"
    link.symlink_to(root, target_is_directory=True)
    for command in ("check", "batch"):
        result = runner.invoke(app, [command, str(root), "--cache-dir", str(link / "cache")])
        assert result.exit_code == 2
    cache = tmp_path / "cache"
    assert runner.invoke(app, ["check", str(root), "--cache-dir", str(cache)]).exit_code == 0
    assert not cache.exists() and not (root / "cache").exists()


def test_batch_cache_preflight_timeout_disables_writes(tmp_path, monkeypatch):
    from tailor import watchdog

    root = make_fixture(tmp_path)
    cache = tmp_path / "cache"
    monkeypatch.setattr(watchdog, "supervise_check", lambda *args, **kw: None)
    result = runner.invoke(
        app,
        [
            "batch",
            str(root),
            "--cache-dir",
            str(cache),
            "-p",
            str(profile),
            "--io-timeout",
            "20",
            "--json",
        ],
    )
    assert result.exit_code == 0
    assert json.loads(result.stdout)["accepted"] == 1
    assert "without caching" in result.stderr
    assert not cache.exists()


def test_write_failure_preserves_findings(tmp_path, monkeypatch):
    from tailor import video_cache

    root = make_fixture(tmp_path, "video-flicker", "v3.0")
    snap = load_snapshot(root, episode_ids={1})
    snap.frames.clear()
    expected = checks.check_video_content(snap, cfg)
    assert expected.details["flicker_segments_scanned"] == 1
    assert expected.status == Status.WARN

    def disk_full(*args):
        raise OSError("disk full")

    monkeypatch.setattr(video_cache, "_save", disk_full)
    messages = []
    assert (
        checks.check_video_content(
            snap, cfg, cache_dir=tmp_path / "cache", on_progress=messages.append
        )
        == expected
    )
    assert any("write failed" in msg for msg in messages)
