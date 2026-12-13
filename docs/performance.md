# Local performance measurements

These results compare the code after the network storage fixes (`bd3b4a2`)
with the subsequent changes on the quality-speed branch. Both revisions ran
on the same Apple silicon Mac with Python 3.12.12 and the locked dependencies.
The figures describe this machine and these inputs. They exclude network I/O.

Both synthetic datasets have 300 episodes of 500 frames with generated video.
The local Unitree H1 fold-clothes dataset has 38 episodes, 19,000 frames and
two cameras. All three acceptance reports matched the baseline, including
check messages and details. Unitree still failed `video_files` and `video_streams`.
The deep video scan was off in both revisions.

## Standalone commands

Each invocation started a new Python interpreter. Values are median elapsed
milliseconds over three runs after one warmup, with output redirected. The
comparison used the same path on both sides of `diff --json`.

| Data | Command | Before (ms) | After (ms) | Speedup |
| --- | --- | ---: | ---: | ---: |
| v2.1 | diff | 1113 | 127 | 8.8× |
| v2.1 | provenance | 583 | 80 | 7.3× |
| v3.0 | diff | 660 | 155 | 4.3× |
| v3.0 | provenance | 452 | 153 | 3.0× |
| Unitree | diff | 446 | 153 | 2.9× |
| Unitree | provenance | 390 | 152 | 2.6× |
| Unitree | check --json | 989 | 700 | 1.4× |

## Repeated calls in one process

Each cell shows baseline → updated median milliseconds for five calls after
one warmup. The CLI runner invoked diff and provenance. The check measurement
includes loading, running the default checks and saving the JSON report.
Startup cost matters especially for small metadata reads.

| Data | diff | provenance | check |
| --- | ---: | ---: | ---: |
| v2.1 | 741 → 19.05 | 183.29 → 1.39 | 5205.57 → 3997.81 |
| v3.0 | 251.16 → 4.47 | 63.59 → 2.11 | 313.60 → 246.07 |
| Unitree | 70.71 → 4.30 | 17.55 → 2.17 | 382.00 → 165.76 |

## Running the benchmark

Run the same benchmark script in each checkout against the same local inputs.
The script reports one JSON line per dataset. It times loading and checks
separately and together, excluding report serialization. The total is the
median of paired runs. Compare loaded counts and statuses before interpreting
speedups. On long keyframe intervals the current edge check may decode more
frames to reach the actual end of the video.

```bash
uv run python scripts/bench.py --dataset /path/to/dataset --repeat 5
uv run python scripts/bench.py --episodes 3 --frames 20 --repeat 1
```

Without a dataset path, the benchmark builds fresh v2.1 and v3.0 fixtures in
temporary directories. Generation time is excluded. Defaults encode 300,000
video frames across both formats and can take several minutes.

## Targeted and repeated video review

These measurements use the local **relinked copy** of Unitree H1 above.
The copy has 38 ten-second episodes at 50 fps, with two cameras and three
video files. The right camera shares one 380-second file. The baseline is
`1a65991`. Both versions use the same profile with flicker screening enabled.
Each timed invocation includes process startup and the other acceptance checks.

| Deep video check | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Last episode, no measurement cache, median of 3 each | 28.822 s | 2.082 s | 13.8× |
| All episodes, first cache fill vs. baseline without cache, 1 each | 60.618 s | 55.511 s | 1.1× |
| All episodes, existing cache, median of 3 vs. same single baseline | 60.618 s | 1.373 s | 44.1× |

For each matching scope the JSON output was byte-identical to the baseline.
The small first-run difference may be ordinary timing variation. The last
row requires unchanged videos and a compatible measurement cache. All runs
can benefit from the operating system's file cache. No network storage was
measured. A separate uncached run with `--episodes 0,17,37 --io-timeout 45`
took 5.019 s and scanned all six selected camera segments.

To reproduce, set DATA to the relinked directory. Use the same path string
for both revisions. Run the second command once to measure the baseline.
Start with an empty cache outside the dataset for the third command, then
repeat it three times to measure reuse.

```bash
time tailor check "$DATA" -p examples/video-review.yaml --json --max-episodes 1 > last.json
time tailor check "$DATA" -p examples/video-review.yaml --json > full.json
time tailor check "$DATA" -p examples/video-review.yaml --json --cache-dir ./review-cache > cached.json
cmp full.json cached.json
```

## Batch worker reuse versus `dc32ae9`

On the same arm64 Mac with Python 3.12.12, each run started a fresh
`python -m tailor.cli` process. Times include startup and captured JSON output.
The table gives the median of three runs per revision, without a video cache
or an I/O deadline. Deep video analysis was off. All four JSON outputs matched
the baseline byte for byte.

| Workload | Before (s) | After (s) | Speedup |
| --- | ---: | ---: | ---: |
| 65 directories, batch, metadata only | 23.302 | 0.318 | 73.3× |
| 65 directories, batch, default settings | 35.123 | 1.492 | 23.5× |
| 65 directories, batch, four workers | 11.013 | 1.047 | 10.5× |
| One local Unitree H1 relinked copy, check | 0.772 | 0.728 | 1.06× |

To reproduce the batch inputs, use `scripts/make_fixture.py` to generate
one clean dataset and one per `CORRUPTIONS` entry for each of v2.1 and v3.0.
Skip v2.1 with `video-detached`. Pass the same sorted paths to
`batch PATHS... --json`, adding `--metadata-only` or `--jobs 4` as indicated.
The default batch accepted 24 datasets, rejected 40 and reported one input
error (exit 2). Each worker imports dependencies once. Startup savings matter
most for small datasets. A deadline still requires a separate process per input.

For an in-memory `check_nan_inf` test, each of 300 episodes contained 500
float32 vectors of length seven in the declared `observation.velocity` column.
Both revisions found the injected NaN and infinity in episode 3. After one
warmup, median time over five calls fell from 216.5 to 16.7 ms (13.0×).
This measurement excludes file loading and other checks.

## Sparse previews and event alignment versus `5653498`

On the same arm64 Mac with Python 3.12.12, each value is a median over three
runs with the same local files, dependencies and configuration on both sides.
The two preview cases timed a fresh CLI process including HTML generation.
All six generated HTML files matched their baseline counterparts byte for byte.

| Workload | Before (s) | After (s) | Speedup |
| --- | ---: | ---: | ---: |
| inspect, 300 s synthetic episode, seven samples | 7.475 | 0.561 | 13.32× |
| inspect, Unitree H1 relinked episode 37, seven samples | 1.899 | 1.621 | 1.17× |
| alignment_report, 30,000 event windows, two numeric channels | 1.792 | 0.046 | 38.94× |

The long v2.1 fixture had one 9,000-row Parquet group, timestamps
`frame_index / 30` and one 1280×720, 30 FPS H.264 camera. Its FFmpeg input
was `testsrc2=duration=300:size=1280x720:rate=30` with
`-c:v libx264 -preset ultrafast -g 60 -crf 26`. Run
`tailor inspect PATH --episode 0 --html NEW_FILE.html` with a new output name
each time. Keyframe spacing, clip length and the number of samples affect
the benefit. This changes contact-sheet generation only, not full video checks.

The alignment stress test timed the Python function including JSON configuration
parsing with an already loaded 120,000-row episode. At 200 Hz, channel A was
high at frame indices congruent to 1 modulo 4, B at 2 modulo 4. Use threshold
0.5, rising edges, A as reference, 10 ms tolerance and consecutive 20 ms windows
starting at zero. Both runs matched all 30,000 events and their report hashes
agreed. This measures event search and reporting on synthetic data. It excludes
interpreter startup, dataset loading, video decoding and final serialization.
