"""Video file discovery and v3 timestamp pointers."""

import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tailor.expectations import (
    check_video_black,
    check_video_content,
    check_video_files,
    check_video_streams,
)
from tailor.filtering import collect_drops
from tailor.loader import load_snapshot
from tailor.model import DatasetSnapshot, Status

VIDEO_KEY = "observation.images.top"
VIDEO_START = "videos/observation.images.top/from_timestamp"
VIDEO_END = "videos/observation.images.top/to_timestamp"


def _make_video_dataset(root: Path, *args: str) -> Path:
    make_fixture = Path(__file__).resolve().parents[1] / "scripts" / "make_fixture.py"
    subprocess.run(
        [sys.executable, str(make_fixture), str(root), "--format", "v3.0", *args], check=True
    )
    return root


@pytest.fixture(scope="module")
def video_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_video_dataset(tmp_path_factory.mktemp("video-intervals"))


@pytest.fixture(scope="module")
def short_video_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_video_dataset(
        tmp_path_factory.mktemp("short-video"), "--corrupt", "video-mismatch"
    )


@pytest.mark.parametrize(
    ("start", "end"),
    [(None, 2.0), (float("nan"), 2.0), (0.0, float("inf")), (-1.0, 2.0), (1.0, 1.0), (2.0, 1.0)],
)
def test_video_files_reject_invalid_timestamp_pair(
    video_dataset: Path, start: float | None, end: float
) -> None:
    snap = load_snapshot(video_dataset)
    assert snap.episodes is not None
    snap.episodes[0].update({VIDEO_START: start, VIDEO_END: end})

    result = check_video_files(snap)

    assert result.status == Status.FAIL
    assert "ep 0: invalid video timestamps" in result.details["problems"][0]


def test_out_of_bounds_intervals_fail_stream_and_deep_checks(video_dataset: Path) -> None:
    snap = load_snapshot(video_dataset)
    assert snap.episodes is not None
    for episode in snap.episodes:
        episode[VIDEO_START] += 3600.0
        episode[VIDEO_END] += 3600.0

    streams = check_video_streams(snap)
    content = check_video_content(snap, {"enabled": True})

    assert streams.status == Status.FAIL
    assert (
        "ep 0: video span [3600, 3602)s outside stream duration 6s"
        in streams.details["problems"][0]
    )
    assert streams.details["episodes"] == [0, 1, 2]
    assert content.status == Status.FAIL
    assert "ep 0: no decoded frames in [3600, 3602)s" in content.details["problems"][0]
    from tailor.review import review_html

    page = review_html(snap.root, [content], "test")
    assert "No playable interval" in page
    assert "no decoded frames in [3600, 3602)s" in page
    assert 'href="file:' not in page


def test_shared_short_shard_attributes_only_out_of_bounds_episode(
    short_video_dataset: Path,
) -> None:
    snap = load_snapshot(short_video_dataset)

    result = check_video_streams(snap)

    assert result.status == Status.FAIL
    assert "55 frames vs 60 episode frames" in result.details["problems"][0]
    assert result.details["episodes"] == [2]
    decision = collect_drops(snap, from_check=[result])
    assert decision.drop == {2: ["video_streams (FAIL)"]}
    assert decision.keep == {0, 1}


def test_aggregate_frame_shortfall_does_not_guess_episode(short_video_dataset: Path) -> None:
    snap = load_snapshot(short_video_dataset)
    assert snap.episodes is not None
    snap.episodes[-1][VIDEO_END] = 5.5  # all spans fit despite the shard-wide deficit

    result = check_video_streams(snap)

    assert result.status == Status.FAIL
    assert "55 frames vs 60 episode frames" in result.details["problems"][0]
    assert "episodes" not in result.details


def test_actionable_video_episodes_are_not_truncated_with_diagnostics(video_dataset: Path) -> None:
    snap = load_snapshot(video_dataset)
    assert snap.episodes is not None
    template = snap.episodes[0]
    episode_ids = list(range(12))
    snap.episodes = [
        {
            **template,
            "episode_index": idx,
            VIDEO_START: 6.0 + 2 * idx,
            VIDEO_END: 8.0 + 2 * idx,
        }
        for idx in reversed(episode_ids)
    ]

    result = check_video_streams(snap)

    assert result.status == Status.FAIL
    assert len(result.details["problems"]) == 10
    assert result.details["episodes"] == episode_ids


def test_video_stream_bounds_respect_frame_tolerance(video_dataset: Path) -> None:
    snap = load_snapshot(video_dataset)
    assert snap.episodes is not None
    snap.episodes[-1][VIDEO_END] += 0.1  # one frame at 10 fps

    assert check_video_streams(snap).status == Status.PASS
    assert check_video_streams(snap, {"frame_tolerance": 0}).status == Status.FAIL

    snap.episodes[-1].update({VIDEO_START: 6.0, VIDEO_END: 6.1})
    assert check_video_streams(snap).status == Status.FAIL  # starting at EOF selects no frames


def test_retained_v3_video_gap_is_only_a_warning(video_dataset: Path) -> None:
    snap = load_snapshot(video_dataset)
    assert snap.episodes is not None
    del snap.episodes[1]  # retain the original video after removing the middle episode
    del snap.frames[1]

    files = check_video_files(snap)
    streams = check_video_streams(snap)
    content = check_video_content(snap, {"enabled": True})

    assert files.status == Status.WARN
    assert streams.status == Status.PASS
    assert content.status == Status.PASS


def _video_paths(root: Path, version: str) -> tuple[DatasetSnapshot, Path, list[Path]]:
    info = {"codebase_version": version, "features": {VIDEO_KEY: {"dtype": "video"}}}
    episodes = [
        {
            "episode_index": idx,
            f"videos/{VIDEO_KEY}/chunk_index": 0,
            f"videos/{VIDEO_KEY}/file_index": 0,
            VIDEO_START: idx,
            VIDEO_END: idx + 1,
        }
        for idx in range(2)
    ]
    if version == "v3.0":
        directory = root / "videos" / VIDEO_KEY / "chunk-000"
        files = [directory / "file-000.mp4"]
    else:
        directory = root / "videos" / "chunk-000" / VIDEO_KEY
        files = [directory / f"episode_{idx:06d}.mp4" for idx in range(2)]
    directory.mkdir(parents=True)
    for file in files:
        file.touch()
    return DatasetSnapshot(root=root, info=info, episodes=episodes), directory, files


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
def test_video_files_scans_chunk_directory_once(
    tmp_path: Path, version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap, directory, _ = _video_paths(tmp_path, version)
    scandir = os.scandir
    scans = []
    old_is_file = Path.is_file

    def record_scan(path):
        scans.append(path)
        return scandir(path)

    def reject_per_file_stat(path):
        assert path.suffix != ".mp4"
        return old_is_file(path)

    with monkeypatch.context() as m:
        m.setattr(os, "scandir", record_scan)
        m.setattr(Path, "is_file", reject_per_file_stat)
        result = check_video_files(snap)

    assert result.status == Status.PASS
    assert scans.count(directory) == 1


def test_video_files_reports_progress_during_large_scan(tmp_path: Path) -> None:
    (tmp_path / "videos").mkdir()
    snap = DatasetSnapshot(
        root=tmp_path,
        info={"codebase_version": "v2.1", "features": {VIDEO_KEY: {"dtype": "video"}}},
        episodes=[{"episode_index": idx} for idx in range(10_001)],
    )
    progress: list[str] = []

    assert check_video_files(snap, on_progress=progress.append).status == Status.FAIL
    assert progress == ["video_files: checked 10,000/10,001 video paths"]


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
def test_video_files_requires_regular_files_and_follows_symlinks(
    tmp_path: Path, version: str
) -> None:
    snap, _, files = _video_paths(tmp_path, version)
    path = files[0]
    target = path.with_suffix(".target")
    path.rename(target)
    path.symlink_to(target.name)
    assert check_video_files(snap).status == Status.PASS

    target.unlink()
    assert check_video_files(snap).status == Status.FAIL

    path.unlink()
    path.mkdir()
    result = check_video_files(snap)
    assert result.status == Status.FAIL
    assert result.details["missing"] == [f"{VIDEO_KEY}: {path.relative_to(tmp_path)}"]


def test_video_scans_report_directory_io_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap, directory, _ = _video_paths(tmp_path, "v3.0")
    scandir = os.scandir

    def deny_chunk(path):
        if path == directory:
            raise OSError(errno.EIO, "simulated read failure", str(path))
        return scandir(path)

    with monkeypatch.context() as m:
        m.setattr(os, "scandir", deny_chunk)
        for check in (
            check_video_files,
            check_video_streams,
            check_video_black,
            check_video_content,
        ):
            result = check(snap, {"enabled": True})
            assert result.status == Status.FAIL
            assert "unable to verify video storage" in result.message
            assert "simulated read failure" in result.message
            assert "missing" not in result.details


@pytest.fixture(scope="module")
def start_offset_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_video_dataset(
        tmp_path_factory.mktemp("start-offset"), "--corrupt", "video-start-offset"
    )


def test_first_frame_after_declared_start_fails_with_episode_attribution(
    start_offset_dataset: Path,
) -> None:
    """An mp4 edit list presents frame 0 at 0.6 s while the episode metadata
    still addresses it at 0 s; readers then lag every frame or raise."""
    snap = load_snapshot(start_offset_dataset)

    result = check_video_streams(snap)

    assert result.status == Status.FAIL
    assert "first frame at 0.6s but episode timestamps start at 0s" in result.details["problems"][0]
    offset = result.details["start_offset"][0]
    assert offset["stream_start_s"] == pytest.approx(0.6)
    assert offset["declared_start_s"] == 0.0
    assert offset["episodes"] == result.details["episodes"] == [0, 1, 2]
    decision = collect_drops(snap, from_check=[result])
    assert decision.drop == {idx: ["video_streams (FAIL)"] for idx in (0, 1, 2)}


def test_declared_start_matching_the_stream_passes(start_offset_dataset: Path) -> None:
    """A writer that folds the offset into from_timestamp is consistent: the
    metadata addresses the first frame where the container presents it."""
    snap = load_snapshot(start_offset_dataset)
    for episode in snap.episodes:
        episode[VIDEO_START] += 0.6
        episode[VIDEO_END] += 0.6

    result = check_video_streams(snap)

    assert result.status == Status.PASS
    assert "start_offset" not in result.details


def test_start_time_tolerance_is_configurable(start_offset_dataset: Path) -> None:
    snap = load_snapshot(start_offset_dataset)
    assert check_video_streams(snap, {"start_time_tol": 1.0}).status == Status.PASS


def test_backup_of_referenced_shard_warns_instead_of_failing(tmp_path: Path) -> None:
    """A transcoder's `file-000.pts_orig.mp4` sits next to the shard it rewrote
    and trains nothing; it must not reject the dataset."""
    dataset = _make_video_dataset(tmp_path, "--corrupt", "backup-shard")
    snap = load_snapshot(dataset)

    result = check_video_files(snap)

    assert result.status == Status.WARN
    assert result.details["backups"] == [f"videos/{VIDEO_KEY}/chunk-000/file-000.pts_orig.mp4"]
    assert "unreferenced backup" in result.message
    assert "unparsable" not in result.message
    # only referenced shards are probed, so streams stay clean
    assert check_video_streams(snap).status == Status.PASS

    # the name alone is no licence: without the original it is a pointer error
    directory = dataset / "videos" / VIDEO_KEY / "chunk-000"
    (directory / "file-000.pts_orig.mp4").rename(directory / "file-009.pts_orig.mp4")
    result = check_video_files(load_snapshot(dataset))
    assert result.status == Status.FAIL
    assert any("unparsable name" in problem for problem in result.details["problems"])
