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
