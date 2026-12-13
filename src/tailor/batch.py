"""Isolate independent checks in bounded child processes."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from subprocess import DEVNULL, PIPE, Popen
from threading import Lock, local


def batch_check(paths: list[Path], jobs: int, options: list[str]) -> dict:
    state = local()
    lock = Lock()
    args = [sys.executable, "-m", "tailor.batch", *options]

    def initialize() -> None:
        state.child = None
        with lock:
            state.stack = workers.enter_context(ExitStack())

    def check(path: Path) -> dict:
        child: Popen[bytes] | None = state.child
        try:
            if child is None or child.poll() is not None:
                state.stack.close()
                child = Popen(args, stdin=PIPE, stdout=PIPE, stderr=DEVNULL)
                state.child = state.stack.enter_context(child)
            assert child.stdin and child.stdout
            child.stdin.write((json.dumps(str(path)) + "\n").encode())
            child.stdin.flush()
            row = json.loads(child.stdout.readline())
            if not isinstance(row, dict) or "exit_code" not in row:
                raise ValueError("invalid check report")
            return row
        except (OSError, ValueError) as exc:
            if child is not None and child.poll() is None:
                child.kill()
            state.child = None
            return {"dataset": str(path), "exit_code": 2, "error": str(exc)}

    with ExitStack() as workers, ThreadPoolExecutor(jobs, initializer=initialize) as pool:
        results = list(pool.map(check, paths))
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
