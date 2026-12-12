"""Isolate independent checks in bounded child processes."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from threading import Lock


def batch_check(paths: list[Path], jobs: int, options: list[str]) -> dict:
    pending = iter(enumerate(paths))
    lock = Lock()
    results: list[dict] = [{} for _ in paths]
    args = [sys.executable, "-m", "tailor.batch", *options]

    def worker(_: int) -> None:
        child = None
        with ExitStack() as stack:
            while True:
                with lock:
                    item = next(pending, None)
                if item is None:
                    return
                i, path = item
                try:
                    if child is None or child.poll() is not None:
                        stack.close()
                        child = subprocess.Popen(
                            args,
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                        )
                        stack.enter_context(child)
                    assert child.stdin and child.stdout
                    child.stdin.write((json.dumps(str(path)) + "\n").encode())
                    child.stdin.flush()
                    row = json.loads(child.stdout.readline())
                    if not isinstance(row, dict) or "exit_code" not in row:
                        raise ValueError("invalid check report")
                    results[i] = row
                except (OSError, ValueError) as exc:
                    if child is not None and child.poll() is None:
                        child.kill()
                    child = None
                    results[i] = {"dataset": str(path), "exit_code": 2, "error": str(exc)}

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(worker, range(min(jobs, len(paths)))))
    codes = [row["exit_code"] for row in results]
    return {
        "total": len(paths),
        "accepted": codes.count(0),
        "rejected": codes.count(1),
        "timed_out": codes.count(124),
        "incomplete": codes.count(3),
        "errors": sum(c not in (0, 1, 3, 124) for c in codes),
        "results": results,
    }


if __name__ == "__main__":
    from typer.main import get_command

    from tailor.cli import app

    command = get_command(app)
    args = ["check", "--json", *sys.argv[1:], "--"]
    for line in sys.stdin:
        path = json.loads(line)
        try:
            with redirect_stdout(StringIO()) as output:
                code = command.main(args=[*args, path], standalone_mode=False)
            row = {"exit_code": code, **json.loads(output.getvalue())}
        except Exception as exc:
            row = {"dataset": path, "exit_code": 2, "error": str(exc)}
        print(json.dumps(row), flush=True)
