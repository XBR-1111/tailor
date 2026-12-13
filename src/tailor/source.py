"""Resolve local directories, archives and Hugging Face dataset revisions."""

import re
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path


def looks_like_repo_id(value: str) -> bool:
    return bool(re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", value)) and not Path(value).exists()


def unpack_zip(zip_path: Path, dest: Path) -> Path:
    """Extract a zip and return the dataset root (peels a single wrapper dir)."""
    dest.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(str(zip_path), str(dest))
    root = _peel_wrapper(dest)
    if not (root / "meta" / "info.json").is_file():
        raise NotADirectoryError(f"no meta/info.json found inside {zip_path}")
    return root


def _peel_wrapper(root: Path) -> Path:
    """descend while a directory wraps exactly one child that holds the dataset"""
    while True:
        children = [c for c in root.iterdir() if c.name != "__MACOSX"]
        if len(children) == 1 and children[0].is_dir() and not (root / "meta").is_dir():
            root = children[0]
            continue
        return root


def download_repo(
    repo_id: str, dest: Path, full: bool = False, revision: str | None = None
) -> Path:
    """Download metadata or a full snapshot at the requested Hub revision."""
    from huggingface_hub import HfApi, snapshot_download

    # Resolve movable refs once and materialize each commit in its own local
    # directory. Hub local_dir downloads overlay files, including deleted ones.
    sha = revision if revision and re.fullmatch(r"[0-9a-f]{40}", revision) else None
    if sha is None:
        sha = HfApi().repo_info(repo_id, repo_type="dataset", revision=revision).sha
    if not sha or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"could not resolve a commit for {repo_id}")
    patterns = None if full else ["meta/*"]
    checkout = dest / sha
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=sha,
        local_dir=str(checkout),
        allow_patterns=patterns,
    )
    return checkout


def resolve_input(value: str, download_dir: Path | None = None, full: bool = False) -> Path:
    """Prefer existing paths (including literal @) over Hub org/name@ref syntax."""
    # local paths win BEFORE '@' splitting: a cache dir literally named
    # 'repo__name@v2.1' (tailor's own cache slug) is a path, not a ref spec
    raw_path = Path(value)
    if raw_path.exists():
        if raw_path.is_dir():
            return raw_path
        if raw_path.suffix.lower() == ".zip":
            tmp = download_dir or Path(tempfile.mkdtemp(prefix="tailor-zip-"))
            return unpack_zip(raw_path, tmp)
        raise NotADirectoryError(f"{raw_path} is neither a dataset directory nor a .zip")
    repo_id, _, revision = value.partition("@")
    used_ref = revision or None
    if looks_like_repo_id(repo_id):
        base = download_dir or (Path.home() / ".cache" / "tailor-hf")
        # cache key must include the ref: v2.1 and v3.0 of one repo are
        # different datasets and must not overwrite each other
        slug = repo_id.replace("/", "__") + (f"@{revision}" if revision else "")
        dest = base / slug
        return download_repo(repo_id, dest, full=full, revision=used_ref)
    raise FileNotFoundError(f"not a local path, zip, or 'org/name[@ref]' repo id: {value}")


@contextmanager
def stage_dataset(
    source: Path, target: Path, writer: Callable[[Path], None] | None = None
) -> Iterator[Path]:
    """Keep the copy private until the caller explicitly publishes a verified result."""
    if target.resolve().is_relative_to(source):
        raise ValueError("output must be outside the source dataset")
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tailor-stage-", dir=target.parent) as temp:
        staged = Path(temp) / "dataset"
        if writer:
            writer(staged)
        else:
            shutil.copytree(source, staged, symlinks=True, ignore=shutil.ignore_patterns(".cache"))
        if staged.is_symlink() or any(p.is_symlink() for p in staged.rglob("*")):
            raise ValueError("refusing to modify a staged dataset with symbolic links")
        yield staged
