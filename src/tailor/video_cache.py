"""Opt-in local cache of measurements. Always evaluate policy on the current run."""

import hashlib
import json
import os
import tempfile
import zlib
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path


def validate_directory(directory: Path, root: Path) -> None:
    if directory.resolve().is_relative_to(root.resolve()):
        raise ValueError("choose a --cache-dir outside the dataset")
    if directory.exists() and not directory.is_dir():
        raise ValueError("--cache-dir must be a directory")


def _stamp(path: Path) -> tuple[int, ...]:
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _save(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            name = Path(tmp.name)
            tmp.write(data)
        os.replace(name, target)
    finally:
        if name is not None:
            name.unlink(missing_ok=True)


def cached_measures(
    path: Path,
    *,
    directory: Path,
    variant: tuple,
    decode: Callable[[Path], dict | None],
    progress: Callable[[str], None] | None,
) -> dict | None:
    def report(message: str) -> None:
        if progress:
            progress(f"video_content cache {message}: {path.name}")

    import av
    import numpy as np

    variant = (av.__version__, av.library_versions, np.__version__, *variant)
    # Bump schema whenever the extracted features or sampling algorithm change.
    digest = hashlib.sha256(json.dumps(["tailor-video-v1", variant], sort_keys=True).encode())
    before = _stamp(path)
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    key = digest.digest()
    target = directory / (digest.hexdigest() + ".tvz")
    try:
        raw = target.read_bytes()
        if hashlib.sha256(key + raw[32:]).digest() != raw[:32]:
            raise ValueError("checksum mismatch")
        cached = json.loads(zlib.decompress(raw[32:]))
        if not isinstance(cached, dict) or not cached.get("t"):
            raise ValueError("invalid entry")
    except FileNotFoundError:
        report("miss")
    except (ValueError, OSError, zlib.error, RecursionError):
        report("unreadable, recomputing")
    else:
        if before != _stamp(path):
            raise OSError("video changed during cache lookup")
        report("hit")
        return cached
    result = decode(path)
    if before != _stamp(path):
        raise OSError("video changed during decode")
    if result and result["t"] and all(a <= b for a, b in pairwise(result["t"])):
        try:
            payload = zlib.compress(json.dumps(result, separators=(",", ":")).encode(), 1)
            _save(target, hashlib.sha256(key + payload).digest() + payload)
        except (OSError, TypeError, ValueError) as exc:
            report(f"write failed ({exc})")
    return result


def validate_batch(directory: Path, paths: list[Path]) -> None:
    for root in paths:
        validate_directory(directory, root)


if __name__ == "__main__":
    # Keep potentially blocking symlink resolution under the batch watchdog.
    import sys

    try:
        validate_batch(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
    except (OSError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(2)
