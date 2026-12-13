# CLI reference

```
tailor alignment PATH    measure event offsets across sensor and camera signals
tailor idle PATH         find sustained stationary intervals
tailor coverage PATH     compare task and label counts with quotas
tailor view PATH         build a linked local episode player
tailor rework PATH       export findings and manual decisions
tailor inspect PATH      compare sampled camera views with episode rows
tailor relink PATH       verify an unreferenced final video shard
tailor batch PATH...     check a list of local datasets
tailor sync EVENTS.csv   compare matched physical-event timestamps
tailor check PATH        run the acceptance suite (read-only)
tailor filter PATH       drop episodes, auto re-check the output
tailor run RECIPE        preview or apply a versioned YAML recipe
tailor clean PATH        deterministic repairs (dry-run by default)
tailor provenance PATH   show the dataset's processing ledger
tailor diff OLD NEW      compare two dataset versions
tailor datasheet PATH    generate a delivery document
tailor version           print the installed version
```

For `check`, PATH can be a local dataset directory, a `.zip` archive (wrapper
directories are peeled), or a Hugging Face repo id — `lerobot/pusht`
(latest format), `lerobot/pusht@v2.1` (pinned revision). Remote paths default
to a metadata-only pull (`meta/*`, seconds, cached under `~/.cache/tailor-hf/`);
`--full` downloads everything.

Every command exits **0** on success, **2** when the input is unreadable.

## check

```bash
tailor check PATH [--profile FILE] [--json] [--markdown FILE] [--html FILE]
                  [--fail-on-warn] [--fail-on-skip]
                  [--episodes IDS | --max-episodes N [--sample first|last]] [--cache-dir DIR]
                  [--full | --metadata-only] [--io-timeout SECONDS]
```

| flag | effect |
| --- | --- |
| `--profile FILE` | apply a YAML acceptance profile (see [configuration.md](configuration.md)) |
| `--json` | emit machine-readable JSON on stdout |
| `--html FILE` | create a searchable local review page outside the dataset. The file must be new and end in .html |
| `--markdown FILE` | write a PR/dataset-card friendly report |
| `--fail-on-warn` | treat WARN as failure for the exit code (strict CI gate) |
| `--fail-on-skip` | exit **3** when any check was SKIPped — a remote meta-only run leaves file-dependent checks unjudged, and a green exit there is not a full pass |
| `--episodes IDS` | select frame data and deep video checks by episode ID, e.g. `--episodes 0,17,37`. Unknown IDs, metadata-only mode and combinations with `--max-episodes` return exit 2. JSON lists the selected IDs in `scope.episode_ids` |
| `--cache-dir DIR` | reuse video measurements in a trusted local directory outside the inputs. Requires a profile enabling `video_content` to have any effect |
| `--max-episodes N` | load frame data for up to N episodes (N ≥ 1). Dataset-wide checks such as `video_files`, `video_streams` and `video_black` still run |
| `--sample first\|last` | choose which N episodes supply frames. The default `last` covers the tail, where corruption can occur |
| `--metadata-only` | check metadata without inspecting frame files or videos. ZIP inputs are still extracted. Incompatible with `--full` and `--max-episodes` |
| `--full` | download all remote files. Required for remote frame sampling |
| `--io-timeout SECONDS` | set a total deadline for the check, including input loading |

For example, recheck episodes flagged in a previous report with
`tailor check ./dataset --episodes 0,17,37 -p examples/video-review.yaml --cache-dir ./review-cache`.
Global metadata, video file, stream and edge checks still run. A v3 sample
checks the entire episode index of each selected Parquet shard. On regular
video timelines the decoder seeks to the selected interval in each shard,
including a preceding frame for freeze detection. The decoder merges nearby intervals and
seeks separately across long gaps. Uncertain seeks fall back to sequential
decoding. A sample cannot certify unselected content.

Caching is off by default. Each lookup reads the video bytes for SHA-256.
Keys also distinguish decoder versions, time intervals and flicker extraction.
Changing thresholds reuses measurements and recomputes verdicts. Hits and misses
appear on stderr for single checks. Damaged entries are recomputed. Cache files
include timestamps and brightness statistics. Keep them private and remove
the cache directory when no longer needed. There is no automatic eviction.
On slow network storage the extra read on a miss may increase elapsed time.

The exit codes are **0** for accepted, **1** for rejected (including WARN with
`--fail-on-warn`), **2** for unreadable input, **3** for SKIP with
`--fail-on-skip`, and **124** when the deadline expires.
On timeout, `--json` reports a single `check_timeout` failure and the
acceptance verdict is incomplete. The supervisor returns without waiting for
a worker that the operating system still has blocked on storage.

`--json` payload:

```json
{
  "dataset": "/data/ds",
  "verdict": "accepted",          // or "rejected"
  "scope": {"metadata_only": false, "episodes_loaded": 38, "episodes_total": 38, "sample": null},
  "summary": {"passed": 22, "warn": 1, "failed": 0, "skipped": 2},
  "checks": [
    {"name": "fps", "status": "PASS", "message": "30", "details": {...}}
  ]
}
```

`status` is one of `PASS`, `WARN`, `FAIL`, `SKIP`. A SKIP means the check was
not applicable (missing config, metadata-only run, or disabled by profile) —
it never counts against the verdict. Note that `verdict` follows FAILs only;
`--json` does not change that, and `--fail-on-warn` affects the exit code,
not the payload.

The scope counts episodes with loaded frame tables. A sampled or metadata-only
verdict applies only to the work shown. A preflight skips file and portability checks.
With `--json`, input resolution, metadata and profile errors produce an
`input_error` check and exit 2. Argument parsing errors use CLI diagnostics on stderr.

Metadata-only runs skip file checks. Local inputs and remote runs with
`--full` fail when required data or video files are missing.

Input loading and check progress go to stderr as each stage starts. With
`--json`, the completed suite writes its report to stdout.

### Inspect video findings

```bash
tailor check ./source -p examples/video-review.yaml --html review.html --json > report.json
```

Open the HTML on the same machine. Search by episode, camera, or issue.
The page includes all checks and links to local MP4 files with media time fragments.
Browser support for seeking varies. Times shown in the table are relative to the episode.
For a shared shard, add `video_offset_s` to get the file position. The report includes
local paths. Keep it private if those are sensitive. A suspect flicker span alone
does not automatically select a trajectory for removal.

## inspect

```bash
tailor inspect ./source --episode 37 --samples 7 --html episode.html
```

For a local v2.x or v3 dataset, select an episode by its recorded ID. The
standalone HTML embeds JPEG thumbnails and any available `timestamp`,
`observation.state` and `action` fields for each sampled frame index. The
report contains dataset content. Use a new file outside the source tree.

Use `--candidate` to preview proposed relink pointers without changing any files.
For sparse targets the reader seeks backwards to a nearby keyframe and decodes
forward. Dense targets share one decode. The default is seven samples. Choose 2–60 with `--samples`. Short episodes
can have fewer distinct indices. The nominal time is frame index divided
by the dataset FPS. Each camera uses its own file-local origin. A frame
outside the declared interval or more than half a frame from the requested
time appears as unavailable. Unavailable video can still be reviewed against
the recorded rows. This is an inspection page, not a pass/fail test.

## relink

```bash
tailor relink ./source --json
tailor inspect ./source --episode 37 --candidate --html proposed.html
tailor relink ./source --apply -o ./recovered -p examples/video-review.yaml
tailor diff ./source ./recovered --json
```

If the final v3 episode starts exactly where a video ends, a writer may have
continued into a new file without updating the pointer. `check` suggests
`relink` when that camera also has a single orphan. The suggestion uses
metadata only. Preview with `relink` to decode the candidate and compute
its SHA-256 digest. Compare the proposed frames against another view or
an independent recording before applying. Matching length, timestamps and
dimensions do not establish that a clip belongs to an episode.

The command only considers a complete final episode in the next numbered
MP4 within the same camera and chunk. It requires a single unreferenced
candidate with the expected resolution, FPS, number of decoded frames and
zero-based cadence. Ambiguous files, partial overlaps and symlinks are
refused. A preview never writes the dataset. Applying requires a new
`--output` directory outside the input. Allow space for one complete copy.

Tailor revalidates the copied candidate, updates the final row's file index and
file-local time bounds, checks the Parquet round trip, then runs acceptance
with the optional `--profile`. File, stream, data and global index checks must
pass. An unsuccessful recheck discards the staged copy. The ledger stores the
old and new pointers, candidate hash and metadata hashes. Videos and frame
tables are copied without re-encoding. Exit codes are 0 for a plan or an
accepted output, 1 for no matching defect or a rejected recheck, and 2 for
invalid inputs or a blocked repair. An expected pointer change gives `diff`
exit code 1.

See [detached video fixture](checks.md#detached-video-fixture) for a synthetic example.

## batch

```bash
tailor batch ./day1 ./day2 --jobs 2 --io-timeout 120 --json > batch.json
```

Supply one or more local dataset paths. The batch reuses up to
`--jobs` worker processes. Workers read each dataset afresh and report in input order.
With `--io-timeout`, each dataset gets a dedicated subprocess and its own deadline.
`--jobs` limits concurrency (1 by default, up to 16). The timeout applies to
each dataset independently. `--episodes` selects the same IDs in every input.
A shared `--cache-dir` must be outside every dataset. With a timeout, the batch
allows up to one additional timeout interval to validate cache paths before
starting workers. If validation times out, checks proceed without caching.
A failed check does not cancel later inputs.
`--metadata-only`, `--profile`, `--fail-on-warn` and `--fail-on-skip` apply to every input.
Results preserve input order and include individual exit codes. The combined
exit code prioritizes timeout (124), input or process errors (2), rejection (1),
incomplete checks (3), then acceptance (0).

## sync

```bash
tailor sync examples/events.csv --reference ego --tolerance-ms 20 --json
```

Use one CSV row per stream and physical event. The required columns are
`stream,event_id,timestamp_s`. Match the same event across devices, such as an
LED edge, and convert readings to seconds on a common time base before comparison.
Row order is irrelevant. Duplicate event IDs within a stream are invalid.

Offset in milliseconds is 1000 times the stream timestamp minus the reference
timestamp in seconds. Positive means the stream reports a later time. The report
lists individual offsets, median signed offset, absolute p95 and maximum, and
the slope of signed offsets versus reference time in parts per million (ppm).
The estimate uses ordinary least squares. Two matches permit a slope but give
no independent validation. Supply your own tolerance. The example is synthetic.
The command measures the supplied events only. It cannot infer exposure time,
claim hardware synchronization or repair clocks from nominal FPS.

Any absolute offset above tolerance or nonmonotonic stream fails (1).
Missing events, extra events or fewer than two matches return incomplete (3)
unless another stream fails. Invalid inputs exit 2.

## filter

```bash
tailor filter PATH [-o OUT] [--drop-episodes 3,17,23] [--min-length N]
                   [--dedupe] [--from-check [--drop-warn]] [-p PROFILE]
                   [--dry-run [--json]]
```

| flag | effect |
| --- | --- |
| `-o, --output` | output directory (default: `<path>_filtered`) |
| `--drop-episodes` | explicit indices to drop, comma-separated |
| `--min-length N` | drop episodes shorter than N frames |
| `--dedupe` | drop later members of byte-identical duplicate groups |
| `--from-check` | run the suite first and drop episodes that FAIL checks pin to an episode |
| `--drop-warn` | with `--from-check`: WARN-pinned episodes too |
| `-p, --profile` | acceptance profile for `--from-check` and for the output recheck |
| `--dry-run` | show the episode plan before writing the output |
| `--json` | emit the dry-run plan as JSON, including the full keep and drop lists and unassigned failures |

Rewrites via lerobot's official `delete_episodes` engine, so parquet, videos,
stats and metadata are rebuilt consistently. The output is re-checked
automatically and the verdict printed. Every drop is printed with its reason.
The command exits **1** if the acceptance verdict is rejected or the rules
select every episode for removal. An unknown explicit episode index exits **2**.
Dry-run exits **1** for a plan that would remove every episode or has no drops
and a rejected source. An applicable plan still needs to pass the output recheck.
Requires `pip install 'lerobot-tailor[lerobot]'`; v3.0 datasets only.

## run

```bash
tailor run RECIPE [--apply] [--json]
```

`run` loads a version 1 YAML recipe and runs acceptance on a complete LeRobot
v3.0 dataset. The default prints the episode plan. `--apply` writes to a
staging directory, rechecks the result with the same rules, and publishes the
dataset at `output` after acceptance. Rejected outputs are discarded. An
existing output is an error. The optional LeRobot extra is needed for a rewrite
that removes episodes. A clean source with no removals can be copied directly.

Paths are relative to the YAML file. The `dataset` field accepts a local
directory, a ZIP archive, or a Hugging Face dataset with an exact commit SHA.
Remote recipes fetch the complete snapshot, including when previewing.
Use either inline `checks` or `profile` with the path to a profile file.

```yaml
version: 1
dataset: ./raw-dataset
output: ./filtered-dataset
checks:
  episode_lengths: {min: 100, severity: fail}
filter:
  from_check: true
  drop_warn: false
  drop_episodes: []
```

`filter` also accepts `min_length` and `dedupe`. `--json` includes the plan,
source and output checks, and hashes of the recipe and effective profile.
The output ledger records those hashes, the source, and the planned removals.
Exit **1** means the plan cannot be applied or the output failed recheck.
An invalid recipe or an unavailable input exits **2**.

### Optional staged repairs and video encoding

```yaml
version: 1
dataset: ./source
output: ./prepared
clean: {timestamps: true, stats: true}
reencode: {crf: 18}
```

Preview with `tailor run recipe.yaml --json`. Add `--apply` to filter into a
temporary directory, run the selected repairs, encode the videos, then recheck
before publishing. Both operations default to off. Requested timestamp and
statistics repairs defer the corresponding source failures to the recheck.
Other selection rules still apply. Use timestamp rebuilding only when the
intended clock is frame index divided by FPS. This loses irregular timing.
Numeric statistics are computed before video encoding. Image statistics are
not regenerated. The output ledger and JSON include operation counts.

Encoding uses H.264 with YUV 4:2:0. CRF is an integer from 0 to 51.
Larger values generally reduce quality and file size. Use this only for a
delivery copy. It does not correct flicker. Each MP4 must contain one
unrotated video stream with even dimensions and zero-based constant frame
cadence. Audio and additional streams are rejected. The encoder verifies
dimensions, frame count, rate and presentation timestamps by decoding the output.
The preview does not test codec support. A failed operation discards the staged
output and leaves the original data in place.

## clean

```bash
tailor clean PATH [--apply] [--no-stats] [--no-timestamps]
```

Dry-run by default: prints what would change, writes nothing. `--apply`
writes, backing up every replaced file to `<dataset>_pre_clean/` outside the
dataset root, then re-checks and prints the verdict. Repairs are deterministic
and rebuild timestamps as `frame_index / fps`. When stats recomputation is
enabled, it uses the repaired timestamps and preserves entries for features it
does not process. The command exits **1** if the re-check rejects the dataset.
No lerobot dependency.

## provenance

```bash
tailor provenance PATH
```

Prints every event in `meta/tailor_ledger.jsonl` — the ledger `filter` and
`clean --apply` append to, so the processing history travels with the data.
`check` never writes.

## diff

```bash
tailor diff OLD NEW [--json]
```

Meta-level comparison of two dataset versions, without decoding video or reading
frame Parquet files (v3 metadata still uses Parquet). This covers structure (version, fps, counts, splits), feature-schema drift,
episode set and length changes, video pointer and file-size changes (a
re-encode signal), stats.json drift. Exit **0** when identical, **1** when
versions differ, **2** when either side is unreadable. `--json` emits the full
report (structural, feature, episode, video, stats sections).

## datasheet

```bash
tailor datasheet PATH [--output FILE] [--profile PROFILE]
```

Emits a delivery document — overview (scale, footage hours), feature table,
acceptance verdicts, ledger lineage — from one run of the check suite. Default
stdout. The short forms are `-o` for output and `-p` for profile. Feed it to a dataset card or a handoff ticket.

## Field workflows

These local LeRobot v2/v3 commands leave the dataset unchanged. Use new output
paths outside the dataset. Invalid inputs exit 2. JSON reports and HTML may
contain private paths, readings or annotations.

### idle

```bash
tailor idle ./source --min-seconds 1 --epsilon 0 --signal both --json > idle.json
```

Each interval between adjacent rows counts as stationary when the absolute
change of **every** selected component is at most epsilon in its native units.
Choose a numeric column or `both` (state and action). Duration runs from the
first to the last sample, excluding an extrapolated final frame. Head, middle,
tail and whole-episode runs must meet the minimum duration. Missing columns,
invalid numbers, broken frame order and timestamp gaps over 1.5 nominal frame
periods make the episode unassessed (exit 3). Inspect intentional waits and
grasp holds manually. A constant velocity command can still move a robot.

### coverage

```bash
tailor coverage ./source --labels examples/labels.csv --quotas examples/quotas.json --json
```

Reads metadata only. Optional UTF-8 CSV uses one row per unique episode_index,
one column per label. The reserved task field uses declared tasks or task IDs.
Blank labels count as missing. Share divides by all episodes. Multi-task
episodes contribute once to each distinct task. JSON quotas map fields to
category counts. The plan lists positive deficits independently, including
unseen categories. One new episode may satisfy several deficits. Counts
include rejected episodes unless you supply a filtered dataset.

### alignment

```bash
tailor alignment ./source --episode 0 --config examples/alignment.json --tolerance-ms 20 --json > events.json
```

Adapt the example to real calibration signals. The example assumes two trigger
pulses and the same LED pulses in a camera. A signal uses a numeric column
(zero-based vector index, default 0) or camera with a pixel ROI [x,y,width,height].
The threshold is in column units or 8-bit grayscale mean. Edge defaults to
rising (below to at least threshold), or use falling. For a gripper, choose
the documented channel, direction and a matching independent event. Camera
times are file presentation times relative to the declared episode segment.
Column times use timestamp or an explicit time_column in the same episode
seconds. No clock conversion or physical synchronization is assumed.

Named disjoint [start,end) windows in seconds each require one crossing per
signal. The first sample after each crossing supplies the event time. Crossings
over gaps above 1.5 nominal periods are ignored. Positive offset means later
than reference. See sync for drift and quantiles. Exits 1 on measured failure,
3 on incomplete evidence (including ambiguous events or fewer than two matches),
0 otherwise. Omit episode to process each episode independently. Select tolerance
for your task and sampling precision. Use sync for externally matched CSV events.

### view

```bash
tailor view ./source --episode 0 --html player.html --report events.json
```

View defaults to the first episode and a new tailor-ID.html in the current
directory. Open locally in a browser supporting the source video codec.
Curves are embedded, MP4s remain local. Arrow keys step, space toggles playback.
Each camera seeks to its segment start plus frame index divided by FPS.
Browser seeks are approximate. Supply one optional check, alignment or idle
JSON report for jump buttons. For relative check paths run from the same directory.
Save marks before closing the page.

### rework

```bash
tailor rework ./source --marks review-0.json --output review.xlsx --profile examples/video-review.yaml
tailor rework ./source --json
```

The short forms are `-o` for output and `-p` for profile. With `--json` the
report goes to stdout even when a workbook is requested. Rework accepts one optional marks file,
reruns checks, and writes an optional Excel queue with source, version, profile
hash and skipped checks. Manual decisions and automatic findings stay separate.
The fingerprint uses metadata and file sizes, not a full content checksum.
Export success is independent of acceptance. Use check for the acceptance exit code.
