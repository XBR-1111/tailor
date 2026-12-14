"""Generate tiny synthetic LeRobot datasets (v2.1 or v3.0) for tests and dev.

Fixtures are deterministic (seeded), run in milliseconds and fit in git.
Corruptions are injected with --corrupt to build negative test cases: each
corruption must be caught by at least one expectation, on both formats.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 10
N_EPISODES = 3
EP_LENGTH = 20
STATE_DIM = 6
ACTION_DIM = 6


def set_scale(episodes: int, frames: int) -> None:
    """Override fixture scale (bench / dev datasets bigger than unit-test size)."""
    global N_EPISODES, EP_LENGTH
    N_EPISODES = episodes
    EP_LENGTH = frames


CORRUPTIONS = (
    "nan",  # NaN in observation.state of episode 1
    "extra-feature-nan-inf",  # non-finite values in two custom features of episode 1
    "masked-placeholder",  # NOT corruption: a sensor declared unavailable
    # (observation.placeholder all NaN, observation.placeholder_mask all False)
    "state-dims",  # observation.state is declared one dimension wider than the data
    "missing-file",  # delete episode 1's parquet (v2) / the data shard (v3)
    "unreadable-parquet",  # leave a present but truncated parquet file
    "frame-mismatch",  # info total_frames off by 7
    "bad-version",  # codebase_version set to v9.9
    "short-episode",  # episode 2 declared length set to 1
    "dup-timestamp",  # episode 0 timestamps all zero (non-monotonic)
    "frozen-action",  # episode 1: 12 consecutive identical actions
    "stats-mismatch",  # stats.json action mean shifted by 0.5
    "missing-video",  # delete one video file (v2: ep1 / v3: the only shard)
    "video-mismatch",  # video shard short by 5 frames vs episode lengths
    "video-fps",  # container encoded at half the declared fps (5 vs 10)
    "video-blackout",  # video starts black (lens cap on / camera never started)
    "video-freeze",  # mid-video repeated frames (deep content check only)
    "video-blur",  # defocused lens: smooth gradient frames, no sharp edges
    "video-flicker",  # coherent three-frame brightness cycle in episode 1
    "zero-variance",  # state dim 0 frozen at a constant (dead sensor)
    "schema-drop",  # v2 only: episode 1 parquet loses the observation.state column
    "dropped-frames",  # episode 0 loses frames 8-10: holes in frame_index, rows<length
    "multi-task",  # v3 only, NOT corruption: episode 0 carries 2 task texts (regression
    # for the loader crash: ndarray truth-value ambiguity made the dataset unreadable)
    "reordered-rows",  # episode 1 rows shuffled (complete permutation, values intact per row)
    "reordered-episodes",  # v3: swap the first two complete episodes in one shard
    "overlapping-window",  # v3: first episode's metadata extends into the second
    "index-mislabel",  # episode 1 index column restarts at 0 instead of the global offset
    "duplicate-episode",  # episode 2 copies episode 0's state/action trajectories
    "portability-junk",  # stray debug.log in data/ + top-level notes.txt
    "video-detached",  # v3: final episode occupies a separate unreferenced file
    "video-desync",  # v3 only: second camera's to_timestamp drifts 0.3s in ep 1
    "orphan-shard",  # v3 only: unreferenced file-001 copies (data + video) on disk
    "backup-shard",  # v3 only, NOT corruption: a transcoder's file-000.pts_orig.mp4
    # sits next to the referenced file-000.mp4; it must warn, not reject
    "video-start-offset",  # first frame PTS 0.6s into the file (mp4 edit list):
    # readers address frames by timestamp, so every frame lags the metadata by 0.6s
    "video-freeze-suffix",  # tail stall: recorder holds ~1.1s after success
)


def _trajectory(rng: np.random.Generator, ep: int, corrupt: str | None) -> pd.DataFrame:
    length = EP_LENGTH
    t = np.arange(length) / FPS
    # plausible joint trajectories: sine per joint + small noise
    state = np.stack(
        [
            np.sin(2 * np.pi * (t * 0.2 + j * 0.1)) + 0.01 * rng.standard_normal(length)
            for j in range(STATE_DIM)
        ],
        axis=1,
    )
    action = state + 0.005 * rng.standard_normal((length, ACTION_DIM))
    if corrupt == "nan" and ep == 1:
        state[5, 2] = np.nan
    if corrupt == "zero-variance" and ep == 0:
        state[:, 0] = 0.5
    if corrupt == "frozen-action" and ep == 1:
        action[5:17] = action[5]
    if corrupt == "dup-timestamp" and ep == 0:
        t = np.zeros(length)
    frames = pd.DataFrame(
        {
            "timestamp": t,
            "episode_index": ep,
            "frame_index": np.arange(length),
            "task_index": 0,
            "observation.state": list(state),
            "action": list(action),
        }
    )
    if corrupt == "extra-feature-nan-inf":
        grip_force = np.ones(length)
        pose = np.ones((length, 2, 2))
        if ep == 1:
            grip_force[0] = np.nan
            pose[-1, 1, 1] = np.inf
        frames["eef.grip_force"] = grip_force
        frames["eef.pose"] = [row.tolist() for row in pose]
    if corrupt == "masked-placeholder":
        # a tracking sensor that was never active: NaN placeholders, and a
        # per-frame mask that declares every frame invalid (1 = valid)
        frames["observation.placeholder"] = list(np.full((length, 2), np.nan))
        frames["observation.placeholder_mask"] = np.zeros(length, dtype=bool)
    return frames


def make_v2(out: Path, corrupt: str | None) -> Path:
    rng = np.random.default_rng(42)
    meta = out / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    total_frames = 0
    ep0_df = None
    for ep in range(N_EPISODES):
        df = _trajectory(rng, ep, corrupt)
        df["index"] = np.arange(total_frames, total_frames + EP_LENGTH)
        if ep == 0:
            ep0_df = df
        if corrupt == "duplicate-episode" and ep == 2 and ep0_df is not None:
            df["observation.state"] = ep0_df["observation.state"]
            df["action"] = ep0_df["action"]
        if corrupt == "schema-drop" and ep == 1:
            df = df.drop(columns=["observation.state"])
        if corrupt == "dropped-frames" and ep == 0:
            df = df.drop(index=[8, 9, 10]).reset_index(drop=True)
        if corrupt == "reordered-rows" and ep == 1:
            # whole-row shuffle: every value travels with its row, so the
            # dataset is complete but stored out of time order
            df = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
        if corrupt == "index-mislabel" and ep == 1:
            # rewrite accident: global offset forgotten, index restarts at 0
            df["index"] = np.arange(EP_LENGTH)
        df.to_parquet(out / "data" / "chunk-000" / f"episode_{ep:06d}.parquet", index=False)
        total_frames += EP_LENGTH

    episodes = [
        {"episode_index": i, "tasks": ["pick up the cube"], "length": EP_LENGTH}
        for i in range(N_EPISODES)
    ]
    if corrupt == "short-episode":
        episodes[2]["length"] = 1

    _write_info(meta, "v2.1", corrupt, total_frames)
    (meta / "episodes.jsonl").write_text("\n".join(json.dumps(e) for e in episodes) + "\n")
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "pick up the cube"}) + "\n"
    )

    if corrupt == "missing-file":
        (out / "data" / "chunk-000" / "episode_000001.parquet").unlink()
    _write_videos(out, "v2.1", corrupt)
    _write_stats(out, corrupt)
    if corrupt == "portability-junk":
        (out / "data" / "chunk-000" / "debug.log").write_text("oops")
        (out / "notes.txt").write_text("packing notes")
    return out


def make_v3(out: Path, corrupt: str | None) -> Path:
    rng = np.random.default_rng(42)
    meta = out / "meta"
    (meta / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    frames = []
    episodes_meta = []
    total_frames = 0
    ep0_df = None
    for ep in range(N_EPISODES):
        df = _trajectory(rng, ep, corrupt)
        df["index"] = np.arange(total_frames, total_frames + EP_LENGTH)
        df["next.done"] = False
        if corrupt == "reordered-rows" and ep == 1:
            # whole-row shuffle: every value travels with its row, so the
            # dataset is complete but stored out of time order
            df = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
        if corrupt == "index-mislabel" and ep == 1:
            # rewrite accident: global offset forgotten, index restarts at 0
            df["index"] = np.arange(EP_LENGTH)
        if ep == 0:
            ep0_df = df
        if corrupt == "duplicate-episode" and ep == 2 and ep0_df is not None:
            df["observation.state"] = ep0_df["observation.state"]
            df["action"] = ep0_df["action"]
        frames.append(df)
        # short-episode corrupts only the declared length, never the rows —
        # the mismatch stays inside metadata as in real broken datasets
        length = 1 if (corrupt == "short-episode" and ep == 2) else EP_LENGTH
        t0, t1 = total_frames / FPS, (total_frames + EP_LENGTH) / FPS
        episodes_meta.append(
            {
                "episode_index": ep,
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": total_frames,
                "dataset_to_index": total_frames + EP_LENGTH,
                f"videos/{VIDEO_KEY}/chunk_index": 0,
                f"videos/{VIDEO_KEY}/file_index": 0,
                f"videos/{VIDEO_KEY}/from_timestamp": t0,
                f"videos/{VIDEO_KEY}/to_timestamp": t1,
                **(
                    {
                        f"videos/{WRIST_KEY}/chunk_index": 0,
                        f"videos/{WRIST_KEY}/file_index": 0,
                        f"videos/{WRIST_KEY}/from_timestamp": t0,
                        # ep 1 drifts 0.3s: the desync the video_sync check catches
                        f"videos/{WRIST_KEY}/to_timestamp": t1 + (0.3 if ep == 1 else 0.0),
                    }
                    if corrupt == "video-desync"
                    else {}
                ),
                "tasks": (
                    ["pick up the cube", "place it down"]
                    if (corrupt == "multi-task" and ep == 0)
                    else ["pick up the cube"]
                ),
                "length": length,
            }
        )
        total_frames += EP_LENGTH

    if corrupt == "reordered-episodes":
        frames[0], frames[1] = frames[1], frames[0]
    if corrupt == "overlapping-window":
        episodes_meta[0]["dataset_to_index"] = 2 * EP_LENGTH
    shard = pd.concat(frames, ignore_index=True)
    if corrupt == "dropped-frames":
        shard = shard.drop(index=[8, 9, 10]).reset_index(drop=True)
    shard.to_parquet(out / "data" / "chunk-000" / "file-000.parquet", index=False)
    pd.DataFrame(episodes_meta).to_parquet(
        out / "meta" / "episodes" / "chunk-000" / "file-000.parquet", index=False
    )
    pd.DataFrame({"task_index": [0]}).to_parquet(meta / "tasks.parquet", index=False)

    _write_info(meta, "v3.0", corrupt, total_frames)

    if corrupt == "missing-file":
        (out / "data" / "chunk-000" / "file-000.parquet").unlink()
    if corrupt == "orphan-shard":
        # pointer-error aftermath: every episode points at file-000 while
        # real-looking shards sit in file-001 that no metadata references
        shutil.copy(
            out / "data" / "chunk-000" / "file-000.parquet",
            out / "data" / "chunk-000" / "file-001.parquet",
        )
    _write_videos(out, "v3.0", corrupt)
    _write_stats(out, corrupt)
    if corrupt == "portability-junk":
        (out / "data" / "chunk-000" / "debug.log").write_text("oops")
        (out / "notes.txt").write_text("packing notes")
    return out


VIDEO_KEY = "observation.images.top"
WRIST_KEY = "observation.images.wrist"  # only declared under video-desync
VIDEO_SIZE = 64


def _write_videos(out: Path, fmt: str, corrupt: str | None) -> None:
    # frames carry grey noise (rng-seeded, deterministic): the black-edge
    # check decodes real content, so clean fixtures must not look black
    import av

    def encode(
        path: Path,
        nframes: int,
        *,
        rate: int = FPS,
        black_prefix: int = 0,
        freeze_range: tuple[int, int] | None = None,
        blur: bool = False,
        flicker_range: range = range(0),
        pts_offset_s: float = 0.0,
    ) -> None:
        container = av.open(str(path), mode="w")
        stream = container.add_stream("libx264", rate=rate)
        stream.width = stream.height = VIDEO_SIZE
        stream.pix_fmt = "yuv420p"
        rng = np.random.default_rng(1234)
        frozen_arr = None
        pts_offset = round(pts_offset_s * rate)
        for i in range(nframes):
            if freeze_range and freeze_range[0] <= i < freeze_range[1] and frozen_arr is not None:
                arr = frozen_arr  # camera stall: the same picture re-encoded
            elif i < black_prefix:
                arr = np.zeros((VIDEO_SIZE, VIDEO_SIZE, 3), dtype=np.uint8)
            else:
                arr = rng.integers(60, 200, (VIDEO_SIZE, VIDEO_SIZE, 3), dtype=np.uint8)
                if blur:
                    # defocus: two wide box blurs leave only smooth gradients
                    # (Laplacian variance collapses below 2 — no edge anywhere)
                    f = arr.astype(np.float32)
                    k = np.ones(15, dtype=np.float32) / 15
                    for axis in (0, 1):
                        blur1d = lambda m, k=k: np.convolve(m, k, mode="same")  # noqa: E731
                        f = np.apply_along_axis(blur1d, axis, f)
                    arr = np.clip(f, 0, 255).astype(np.uint8)
                if i in flicker_range:
                    delta = (24, -12, -12)[i % 3]
                    arr = np.clip(arr.astype(np.int16) + delta, 0, 255).astype(np.uint8)
                frozen_arr = arr
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            if pts_offset:
                # the muxer keeps a non-zero first PTS as an edit list, so the
                # file presents its first frame pts_offset_s into the timeline
                frame.pts = pts_offset + i
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():  # flush
            container.mux(packet)
        container.close()

    if fmt == "v2.1":
        # real v2.x layout (verified on lerobot/pusht@v2.1): the chunk wraps
        # the video key — videos/chunk-000/{video_key}/episode_XXXXXX.mp4
        vdir = out / "videos" / "chunk-000" / VIDEO_KEY
        vdir.mkdir(parents=True, exist_ok=True)
        for ep in range(N_EPISODES):
            short = 5 if (corrupt == "video-mismatch" and ep == 0) else 0
            # fixtures are 20-frame episodes: with head_frames=24 the whole
            # file is the head window, so the entire episode must be black
            black = EP_LENGTH if (corrupt == "video-blackout" and ep == 0) else 0
            rate = FPS // 2 if (corrupt == "video-fps" and ep == 0) else FPS
            pts_offset = 0.6 if (corrupt == "video-start-offset" and ep == 1) else 0.0
            if corrupt == "video-freeze" and ep == 1:
                # mid-episode span, relative so any --frames keeps it mid
                freeze = (EP_LENGTH // 3, EP_LENGTH // 3 + 12)
            elif corrupt == "video-freeze-suffix" and ep == 1:
                freeze = (EP_LENGTH - 11, EP_LENGTH)
            else:
                freeze = None
            encode(
                vdir / f"episode_{ep:06d}.mp4",
                EP_LENGTH - short,
                rate=rate,
                black_prefix=black,
                freeze_range=freeze,
                blur=(corrupt == "video-blur" and ep == 0),
                flicker_range=range(EP_LENGTH)
                if corrupt == "video-flicker" and ep == 1
                else range(0),
                pts_offset_s=pts_offset,
            )
        if corrupt == "missing-video":
            (vdir / "episode_000001.mp4").unlink()
    else:
        # v3: all episodes share one shard, cut by from/to timestamps
        vdir = out / "videos" / VIDEO_KEY / "chunk-000"
        vdir.mkdir(parents=True, exist_ok=True)
        short = 5 if corrupt == "video-mismatch" else 0
        if corrupt == "video-detached":
            short = EP_LENGTH
            encode(vdir / "file-001.mp4", EP_LENGTH)
        # 30 black frames > head_frames(24): the shard's head window is black
        black = 30 if corrupt == "video-blackout" else 0
        rate = FPS // 2 if corrupt == "video-fps" else FPS
        # ep1 spans global frames 20-39 in the shared shard; freeze 28-39
        if corrupt == "video-freeze":
            freeze = (28, 40)
        elif corrupt == "video-freeze-suffix":
            freeze = (N_EPISODES * EP_LENGTH - 11, N_EPISODES * EP_LENGTH)
        else:
            freeze = None
        # v3 has no per-episode cut points in this fixture: blur the whole
        # shard (any long blurred span must trip the check)
        if corrupt == "orphan-shard":
            encode(vdir / "file-001.mp4", EP_LENGTH)  # written after file-000 below
        encode(
            vdir / "file-000.mp4",
            N_EPISODES * EP_LENGTH - short,
            rate=rate,
            black_prefix=black,
            freeze_range=freeze,
            blur=corrupt == "video-blur",
            flicker_range=range(EP_LENGTH, 2 * EP_LENGTH)
            if corrupt == "video-flicker"
            else range(0),
            pts_offset_s=0.6 if corrupt == "video-start-offset" else 0.0,
        )
        if corrupt == "missing-video":
            (vdir / "file-000.mp4").unlink()
        if corrupt == "backup-shard":
            shutil.copy(vdir / "file-000.mp4", vdir / "file-000.pts_orig.mp4")
        if corrupt == "video-desync":
            # wrist camera video is well-formed; only its METADATA timestamps
            # drift, so video_streams stays green and video_sync alone catches it
            wdir = out / "videos" / WRIST_KEY / "chunk-000"
            wdir.mkdir(parents=True, exist_ok=True)
            encode(wdir / "file-000.mp4", N_EPISODES * EP_LENGTH)


def _write_stats(out: Path, corrupt: str | None) -> None:
    # stats computed from the actual generated frames; corrupt shifts the
    # declared action mean so the recompute check has something to catch
    import numpy as np

    files = sorted(out.glob("data/chunk-*/episode_*.parquet")) or sorted(
        out.glob("data/chunk-*/file-*.parquet")
    )
    # aggregate every file per column: per-file stats would drift from what
    # the checker recomputes over all frames together
    per_col: dict[str, list] = {}
    for f in files:
        # Fixture files are tiny. Synchronous reads avoid Arrow's background
        # prefetch workers racing interpreter shutdown in short-lived CI jobs.
        df = pd.read_parquet(f, engine="pyarrow", use_threads=False, pre_buffer=False)
        for col in ("observation.state", "action"):
            if col in df.columns:  # schema-drop corrupts by removing a column
                per_col.setdefault(col, []).extend(np.asarray(v, dtype=float) for v in df[col])
    stats = {}
    for col, rows in per_col.items():
        arr = np.stack(rows)
        stats[col] = {
            "min": arr.min(axis=0).tolist(),
            "max": arr.max(axis=0).tolist(),
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0).tolist(),
        }
    if corrupt == "stats-mismatch":
        stats["action"]["mean"] = [m + 0.5 for m in stats["action"]["mean"]]
    (out / "meta" / "stats.json").write_text(json.dumps(stats, indent=2))


def _write_info(meta: Path, fmt: str, corrupt: str | None, total_frames: int) -> None:
    version = "v9.9" if corrupt == "bad-version" else fmt
    declared_frames = total_frames + (7 if corrupt == "frame-mismatch" else 0)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": version,
                "robot_type": "fixture-arm",
                "fps": FPS,
                "total_episodes": N_EPISODES,
                "total_frames": declared_frames,
                "total_tasks": 1,
                "chunks_size": 1000,
                "splits": {"train": f"0:{N_EPISODES}"},
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": (
                    "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
                ),
                "features": {
                    "observation.state": {
                        "dtype": "float32",
                        "shape": [STATE_DIM + (corrupt == "state-dims")],
                    },
                    **(
                        {
                            "eef.grip_force": {"dtype": "float32", "shape": [1]},
                            "eef.pose": {"dtype": "float32", "shape": [2, 2]},
                        }
                        if corrupt == "extra-feature-nan-inf"
                        else {}
                    ),
                    **(
                        {
                            "observation.placeholder": {"dtype": "float32", "shape": [2]},
                            "observation.placeholder_mask": {"dtype": "bool", "shape": [1]},
                        }
                        if corrupt == "masked-placeholder"
                        else {}
                    ),
                    "observation.images.top": {
                        "dtype": "video",
                        "shape": [VIDEO_SIZE, VIDEO_SIZE, 3],
                        "names": ["height", "width", "channel"],
                        "fps": FPS,
                    },
                    **(
                        {
                            WRIST_KEY: {
                                "dtype": "video",
                                "shape": [VIDEO_SIZE, VIDEO_SIZE, 3],
                                "names": ["height", "width", "channel"],
                                "fps": FPS,
                            }
                        }
                        if corrupt == "video-desync"
                        else {}
                    ),
                    "timestamp": {"dtype": "float32", "shape": [1]},
                    "frame_index": {"dtype": "int64", "shape": [1]},
                    "episode_index": {"dtype": "int64", "shape": [1]},
                    "index": {"dtype": "int64", "shape": [1]},
                    "task_index": {"dtype": "int64", "shape": [1]},
                    **({"next.done": {"dtype": "bool", "shape": [1]}} if fmt == "v3.0" else {}),
                    "action": {"dtype": "float32", "shape": [ACTION_DIM]},
                },
            },
            indent=2,
        )
    )


def generate(out: Path, fmt: str, corrupt: str | None) -> None:
    maker = make_v2 if fmt == "v2.1" else make_v3
    maker(out, corrupt)
    if corrupt == "unreadable-parquet":
        sorted((out / "data").rglob("*.parquet"))[0].write_bytes(b"incomplete Parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="output dataset directory")
    parser.add_argument("--format", choices=("v2.1", "v3.0"), default="v2.1")
    parser.add_argument("--corrupt", choices=CORRUPTIONS, default=None)
    parser.add_argument("--episodes", type=int, default=3, help="episode count (default 3)")
    parser.add_argument("--frames", type=int, default=20, help="frames per episode (default 20)")
    args = parser.parse_args()
    if args.corrupt == "video-detached" and (args.format != "v3.0" or args.episodes < 2):
        parser.error("video-detached requires v3.0 and at least 2 episodes")
    set_scale(args.episodes, args.frames)
    if args.out.exists():
        shutil.rmtree(args.out)
    generate(args.out, args.format, args.corrupt)
    tag = f" (format={args.format}" + (f", corrupt={args.corrupt})" if args.corrupt else ")")
    print(f"fixture written: {args.out}{tag}")


if __name__ == "__main__":
    main()
