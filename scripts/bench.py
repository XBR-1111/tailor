"""Measure local checks and metadata commands, excluding interpreter startup.

With --dataset, read the same existing dataset across revisions. Otherwise
build fresh fixtures outside the timed region. One warmup precedes each median.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))


def measure(root: Path, repeat: int) -> dict:
    from typer.testing import CliRunner

    from tailor.cli import app
    from tailor.expectations import run_all
    from tailor.loader import load_snapshot

    runner = CliRunner()
    timings: dict[str, float] = {}
    for command, args in (
        ("diff", ["diff", str(root), str(root), "--json"]),
        ("provenance", ["provenance", str(root)]),
    ):
        samples = []
        for _ in range(repeat + 1):
            start = time.perf_counter()
            response = runner.invoke(app, args)
            samples.append(time.perf_counter() - start)
            if response.exit_code:
                raise RuntimeError(response.output) from response.exception
        timings[command] = median(samples[1:])

    loads, checks, totals = [], [], []
    for _ in range(repeat + 1):
        start = time.perf_counter()
        snap = load_snapshot(root)
        loaded = time.perf_counter()
        results = run_all(snap)
        finished = time.perf_counter()
        loads.append(loaded - start)
        checks.append(finished - loaded)
        totals.append(finished - start)
        episodes = len(snap.frames)
        frames = sum(map(len, snap.frames.values()))
        del snap
    timings.update(load=median(loads[1:]), checks=median(checks[1:]), total=median(totals[1:]))
    return {
        "dataset": root.name,
        "episodes_loaded": episodes,
        "frames_loaded": frames,
        "repeat": repeat,
        "median_ms": {k: round(v * 1000, 3) for k, v in timings.items()},
        "status": {r.name: r.status for r in results},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--frames", type=int, default=500)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--dataset", type=Path, action="append")
    args = parser.parse_args()
    if args.repeat < 1 or args.frames < 1 or not 1 <= args.episodes <= 1000:
        parser.error("repeat and frames must be positive, episodes must be in [1, 1000]")
    if args.dataset:
        for root in args.dataset:
            print(json.dumps(measure(root, args.repeat)), flush=True)
        return
    import make_fixture

    make_fixture.set_scale(args.episodes, args.frames)
    for fmt in ("v2.1", "v3.0"):
        with TemporaryDirectory(prefix="tailor-bench-") as tmp:
            root = Path(tmp) / fmt
            make_fixture.generate(root, fmt, None)
            report = measure(root, args.repeat)
            if (report["episodes_loaded"], report["frames_loaded"]) != (
                args.episodes,
                args.episodes * args.frames,
            ):
                raise RuntimeError(f"fixture scale mismatch: {report}")
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
