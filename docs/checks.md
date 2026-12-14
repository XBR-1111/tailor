# The 26 acceptance checks

Results are PASS, WARN, FAIL or SKIP. Skips do not change the default verdict.
Use `--fail-on-skip` to exit 3 on an incomplete run unless a failure or
`--fail-on-warn` rejection takes priority. See the [CLI reference](cli.md#check).

Tunables for each check live in [configuration.md](configuration.md). Reproduce
any corruption locally with the fixture generator:

```bash
python scripts/make_fixture.py /tmp/probe --corrupt <name>   # v2.1 by default
python scripts/make_fixture.py /tmp/probe --corrupt <name> --format v3.0
tailor check /tmp/probe
```

## Verdict capability

Some checks can only produce WARN or only FAIL by design — severity remaps
work in either direction (see configuration.md).

| can WARN and FAIL | only WARN natively |
| --- | --- |
| `fps`, `episode_lengths`, `timestamps`, `portability`, `stats_recompute`, `video_files`, `video_content` | `action_quality`, `zero_variance`, `duplicate_episodes`, `video_sync` |

All other checks fail closed (FAIL on any finding); promote the WARN-only
checks to hard rejects with `severity: fail`.

## Structure and metadata

**`info_json`** checks for a readable metadata object and requires feature
declarations, when present, to map names to objects. Separate checks validate
FPS and dimensions. The CLI stops on unreadable dataset metadata.

**`codebase_version`** — format version inside v2.0 / v2.1 / v3.0 (pin one
version per org with `allowed`). Reproduce: `--corrupt bad-version` (v9.9).

**`fps`** — positive, plausible frame rate; unusual values WARN, a missing or
non-positive fps FAILs. Reproduce an off-spec fps with a profile
(`fps: {allowed: [50]}` on a 10 fps fixture).

**`episodes_metadata`** — episode metadata parses and carries the fields the
rest of the suite reads (episode_index, length; v3: the index pointers).

**`total_frames`** — declared `total_frames` equals the sum of episode
lengths. Reproduce: `--corrupt frame-mismatch` (declared count off by 7).

**`episode_lengths`** — no zero or negative lengths; episodes below `min`
WARN (and FAIL once you set `severity: fail`). Reproduce: `--corrupt
short-episode` (episode 2 declared as 1 frame).

**`task_indices`** — task references resolve; declared task count matches the
task table.

**`splits`** — declared train/eval splits don't overlap (leakage) and indexes
exist. Gate for anyone who trains and evaluates from one artifact.

## Data columns (parquet)

**`episode_files`** checks that all referenced Parquet files exist and that
files loaded for the selected episodes are readable. In v3, each loaded shard
must contain exactly its declared episodes in episode-index order. Shards
must follow the same order when read by path, and every shard on disk must
have a reference. Remote metadata-only runs skip these checks. Reproduce with
`--corrupt missing-file`, `--corrupt unreadable-parquet`, `--corrupt orphan-shard`,
or `--corrupt reordered-episodes`.

**`state_action_dims`** — vector dims of `observation.state` / `action`
match the declared feature shapes. Each declared column is checked independently.

**`nan_inf`** — no NaN or infinity in numeric feature columns, including custom
columns declared in `info.json`. A column with a sibling mask
(`<column>_mask`, 1 = valid) whose non-finite values all fall on frames the
mask marks invalid only WARNs: a declared placeholder, not corruption. A NaN
on a frame the mask calls valid still FAILs, and `mask_suffix: null` turns the
convention off. Reproduce: `--corrupt nan` (NaN at frame 5, dim 2 of episode
1); the placeholder: `--corrupt masked-placeholder` (not a corruption — the
WARN is the expected outcome).

**`timestamps`** — monotonically increasing; frame spacing within
`spacing_tolerance` of 1/fps. Reproduce: `--corrupt dup-timestamp`
(episode 0 stamped all-zero).

**`stats_recompute`** — declared state and action mean, std, min and max in `meta/stats.json` match values
recomputed from the parquet, within `mean_tolerance`. Severity tracks
coverage: below `coverage_threshold` (default 95%) of `total_frames` sampled,
drift downgrades to WARN naming the coverage — a subset cannot indict the
full-dataset stats. Catches stats generated for a different data revision.
Reproduce: `--corrupt stats-mismatch` (action mean shifted by 0.5).

**`action_quality`** — three trajectory defect classes, all WARN-level by
default: frozen runs (`frozen_frames` consecutive unchanged transitions), range
edge pegging (`clip_run` frames at the declared min/max), sudden jumps beyond
`jump_sigma` std in more than `jump_ratio` of frames. Reproduce: `--corrupt
frozen-action` (12 identical actions in episode 1).

**`zero_variance`** — no dim whose std stays below `eps`; a dead sensor or
constant column would divide by zero in normalization. Reproduce:
`--corrupt zero-variance` (state dim 0 pinned at 0.5).

**`schema_consistency`** — column names, order and dtypes identical across loaded
episodes. A schema that drifts between episodes breaks
training-loop concatenation. Reproduce: `--corrupt schema-drop` (v2: episode 1
loses `observation.state`).

**`frame_continuity`** — row count matches declared length and `frame_index`
is intact. Findings come in three classes with different repairs:
`length_mismatch` (rows vs declared), `reordering` (a complete permutation
stored out of order — FAIL, because official readers use row position as
frame identity), `holes` (values genuinely missing). Reproduce: `--corrupt
dropped-frames`, `--corrupt reordered-rows`.

**`index_column`** — every row satisfies `index == episode_offset +
frame_index` (order-free, per row). Each v3 episode's declared window
`[dataset_from_index, dataset_to_index)` must equal
`[episode_offset, episode_offset + length)`, including in metadata-only runs.
This catches rewrite/concat accidents that mislabel global row identity while leaving frame_index
and timestamps untouched. Offsets accumulate declared lengths, so the verdict
holds under `--max-episodes`. Reproduce with `--corrupt index-mislabel` or
`--corrupt overlapping-window`.

**`duplicate_episodes`** — no identical state/action trajectories after float64 conversion
across loaded episodes (WARN; says which episodes pair up). Reproduce: `--corrupt
duplicate-episode`.

**`training_readiness`** requires at least `chunk_size + 1` frames per episode.
It skips until you configure `chunk_size` (the policy action horizon).

## Video

Video checks probe containers through PyAV metadata first and decode pixels
only where a metadata signal can't answer the question.

**`video_files`** — every declared video stream exists on disk. v2: one file
per episode; v3: shard pointers (`videos/<key>/chunk_index` + `file_index`),
plus the reverse direction: orphan video shards nobody references FAIL.
Transcoder backups that name a referenced shard (`file-000.pts_orig.mp4`) only
WARN: they train nothing, but they are not a pointer error. Reproduce:
`--corrupt backup-shard`.
Episode timestamp spans must be finite, non-negative, ordered, and disjoint
within each shard. Gaps inside a shared shard only WARN — deleting
episodes legally leaves unreferenced spans. Reproduce: `--corrupt orphan-shard`.
Reproduce: `--corrupt missing-video`.

**`video_streams`** — six container-level sub-checks, one row each finding:

| sub-check | catches | reproduce |
| --- | --- | --- |
| decodability | file opens, stream present | truncate the file by hand |
| frame count | frame count matches the episode length in v2; v3 requires at least as many frames as the referenced episodes need (within `frame_tolerance`) because a shard may retain deleted footage | `--corrupt video-mismatch` (short by 5) |
| start time | the first frame is presented no later than `start_time_tol` after the earliest episode `from_timestamp` (after 0 in v2) — an mp4 edit list that presents frame 0 at 0.6 s shifts every frame against the action and state columns, and the official LeRobot reader raises on its 1e-4 s tolerance | `--corrupt video-start-offset` (0.6 s) |
| resolution | stream size vs declared feature shape | re-encode at another resolution |
| container fps | stream rate vs declared fps (± `fps_rel_tol`) | `--corrupt video-fps` (5 vs declared 10) |
| duration | header duration vs decodable content (± `duration_tol`) — truncated recordings | truncate by hand |

For v3, the episode span must start before the end of the referenced stream.
Its end can exceed the stream duration by at most `frame_tolerance` frames.
A stream that starts *earlier* than the declared window passes: deleted leading
episodes leave the same signature, and only the metadata knows which it is.
Findings name every episode the file serves, so `filter --from-check` can
remove them; re-muxing the container is the repair that keeps the footage.

Rotation metadata and interlaced streams are also flagged: rotated drones or
sideways-mounted cameras produce datasets that train but never converge on.
Those two sub-checks have no fixture injection (PyAV cannot write the flags) —
they're unit-tested against synthesized stream objects.

**`video_black`** — decodes the first/last `head_frames`/`tail_frames` of each
file: a black opening (lens cap on, camera started late) or black closing
(recorder stopped early) fails when ≥`dark_share` of the window is dark.
Reproduce: `--corrupt video-blackout`. `tail_frames: 0` keeps the opening
check only: the closing seek lands on the previous keyframe and reads from
there, which on cold network storage can take longer than the whole rest of
the run.

**`video_content`** — the deep scan, **OFF by default** (full decode, minutes
per GB — enable with `video_content: {enabled: true}`). Content findings:

| class | signal |
| --- | --- |
| frozen | repeated frames: near-identical run (≤0.05% pixels differing by >2 grey levels) lasting `frozen_min_s`, with ≥25% of those bit-exact — a still scene has noise, a stalled camera has none |
| mid-file black | ≥98% dark pixels for ≥0.5 s, away from the file edges (edges belong to `video_black`), and only when the scene was lit (≥`black_onset`) just before — a wrist camera dimming into occlusion is not a recorder failure |
| covered lens | flat frame (`std < 8`) that is also darker than 70% of the camera's own lit median — blocked optic, not a dark scene |
| over-exposure | mean > 245 with std < 10, ≥1 s |
| blur | \|Laplacian\| p99 below `blur_p99` for ≥`blur_cover` of the segment — a working camera sees something sharp at some point; only a broken or dirty lens is edge-free throughout. Variance-based per-span detection was abandoned after a real wrist camera produced 404 false positives (a close-up against a plain surface is legitimately flat) |

Optional flicker screening uses the same decode. Enable it with
`video_content: {enabled: true, flicker_enabled: true}`. It warns when most of
the frame brightens and darkens together in a sustained cycle. Each flagged
window needs at least 12 frames, four cycles and a sufficiently regular
presentation timestamp cadence. Shorter episodes may be analyzed using all
available frames. The estimated frequency is the visible frequency in the
recording and can be aliased by the camera's sampling rate. Local or static
rolling-shutter bands are outside this detector's scope. Repeated whole-frame
changes from the scene can also trigger warnings, so review flagged spans.

With `--json`, `video_content.details.flicker` lists all flagged spans with camera,
episode index, episode-relative times, observed frequency in Hz and RMS
brightness change in 8-bit grayscale levels. The counts include all spans
and show how many video segments could and could not be assessed. A flicker
finding produces WARN unless another content problem already produces FAIL.
Reproduce with `--corrupt video-flicker`.

v3 shards are decoded once; each episode is judged on its metadata timestamp
segment. Segments that select no decoded frames fail. Reproduce:
`--corrupt video-freeze` (12 repeated frames mid-episode).

**`video_sync`** compares per-camera episode durations in v3 metadata.
Each duration is `to_timestamp - from_timestamp`. A difference above
`tolerance` seconds warns. Camera files can roll over at different times, so
the file-local start offsets have no common origin. Equal durations cannot
rule out a constant offset. v2.x has no per-camera
timestamps in metadata, so this check SKIPs there — the v2 substitutes are
`video_streams` frame-count accounting and the deep `video_content` scan.
Use `tailor sync` with matched events to test timing beyond metadata boundaries. Reproduce: `--corrupt video-desync`
(second camera's `to_timestamp` drifts 0.3 s in episode 1; the video file
itself stays well-formed so only this check fires).

### Detached video fixture

Use a new path. The fixture generator replaces an existing directory.

```bash
python scripts/make_fixture.py ./source --format v3.0 --corrupt video-detached
tailor relink ./source
tailor inspect ./source --episode 2 --candidate --html proposed.html
```

The final episode spans 4–6 seconds but the first file ends at 4 seconds.
The next file contains the missing two seconds. See [relink](cli.md#relink)
for the output procedure.

## Portability

**`portability`** — the dataset survives a file transfer: no symlinks in
`data/` or `videos/` (they dangle after upload), no stray files where the
format expects data, no unexpected top-level entries. Reproduce: `--corrupt
portability-junk` (debug.log in data/, notes.txt at root). Derived files
your training stack keeps inside the dataset (`layout.yaml`) go in
`allowed_extra` so they stop warning on every run; stray files inside
`data/` are never covered.

## What tailor deliberately does not check

- **Licenses** — a curation concern, tracked upstream in LeRobot metadata.
- **Camera swap / cross-camera identity** — needs full decodes on both
  streams plus optical-flow voting; the failure is visible to the naked eye
  and batch-consistent, so it belongs to manual review, not a per-commit gate.
- **Content richness scoring** — a curation scorecard, not an acceptance
  verdict. tailor answers "is this dataset trainable", not "is this episode
  interesting".
