"""Run a deadline-bound check outside the process that touches the dataset."""

import codecs
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

import typer


def supervise_check(args: list[str], timeout: int, *, module: str = "tailor.cli") -> int | None:
    """Relay worker output and return None if the overall deadline expires."""
    # A worker stuck in the kernel can keep inherited pipes open after it is
    # killed. Spool to temporary files so neither this process nor its
    # caller needs to wait for EOF from the worker.
    with tempfile.TemporaryDirectory(prefix="tailor-check-", ignore_cleanup_errors=True) as tmp:
        stdout_path = Path(tmp) / "stdout"
        stderr_path = Path(tmp) / "stderr"
        with (
            stdout_path.open("wb") as child_stdout,
            stderr_path.open("wb") as child_stderr,
            stdout_path.open(encoding="utf-8", errors="replace") as stdout,
            stderr_path.open("rb") as stderr,
        ):
            deadline = time.monotonic() + timeout
            separate_session = os.name == "posix"
            process = subprocess.Popen(
                [sys.executable, "-u", "-m", module, *args],
                stdin=subprocess.DEVNULL,
                stdout=child_stdout,
                stderr=child_stderr,
                env=os.environ | {"PYTHONIOENCODING": "utf-8"},
                start_new_session=separate_session,
            )
            decode = codecs.getincrementaldecoder("utf-8")(errors="replace")
            try:
                while (exit_code := process.poll()) is None:
                    remaining = deadline - time.monotonic()
                    timed_out = remaining <= 0
                    text = decode.decode(stderr.read(65536), final=timed_out)
                    if text:
                        typer.echo(text, nl=False, err=True)
                    if timed_out:
                        return None
                    time.sleep(min(0.1, remaining))
                typer.echo(decode.decode(stderr.read(), final=True), nl=False, err=True)
                typer.echo(stdout.read(), nl=False)
                return exit_code if exit_code >= 0 else 128 - exit_code
            finally:
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        if separate_session:
                            os.killpg(process.pid, signal.SIGKILL)
                        else:
                            process.kill()
                    # Reap if already gone, without blocking on hard-mounted I/O.
                    process.poll()
