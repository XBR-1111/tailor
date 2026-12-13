"""CLI entry point: `tailor check <path>` runs the acceptance suite."""

import json
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, redirect_stdout
from functools import partial
from pathlib import Path
from typing import Any, Never

import typer
from rich.console import Console
from typer import Argument, Option

from tailor import __version__
from tailor.ledger import dataset_fingerprint
from tailor.loader import load_snapshot
from tailor.model import CheckResult, DatasetSnapshot, Status
from tailor.report import render_json, render_terminal

app = typer.Typer(
    name="tailor",
    help="Refine distributed robot datasets into training-ready data.",
    no_args_is_help=True,
)
console = Console()
# human-facing status lines that must never land in a --json stream on
# stdout (json.load / jq choke on any extra line: "Extra data")
err_console = Console(stderr=True)


def _abort(message: str) -> Never:
    err_console.print(f"[red]{message}[/red]")
    raise typer.Exit(2)


def _dataset(path: Path, *, metadata_only: bool = False) -> DatasetSnapshot:
    snap = load_snapshot(path, metadata_only=metadata_only)
    if not snap.readable:
        _abort("dataset unreadable")
    return snap


def _profile(path: Path | None, fail: Callable[[str], Never] = _abort) -> dict | None:
    from tailor.profile import ProfileError, load_profile

    try:
        return load_profile(path) if path else None
    except ProfileError as exc:
        fail(f"invalid profile: {exc}")


def _json(value: Any) -> None:
    typer.echo(json.dumps(value, indent=2, ensure_ascii=False))


def _findings(rows: list[dict], prefix: str = "") -> None:
    for row in rows:
        if row["status"] in (Status.FAIL, Status.WARN):
            typer.echo(f"{prefix}{row['status']} {row['name']}: {row['message']}")


def _write_html(root: Path, html: Path, build: Callable[[], str]) -> None:
    if html.resolve().is_relative_to(root.resolve()) or html.suffix.lower() != ".html":
        raise ValueError("choose an .html file outside the dataset")
    page = build()
    with html.open("x", encoding="utf-8") as file:
        file.write(page)


def _options(ctx: typer.Context, *exclude: str) -> list[str]:
    args = []
    for key, value in ctx.params.items():
        if key not in exclude and value is not None and value is not False:
            flag = "--json" if key == "json_output" else "--" + key.replace("_", "-")
            args.append(flag if value is True else f"{flag}={value}")
    return args


@app.command()
def version() -> None:
    """Print the installed tailor version."""
    console.print(__version__)


@app.command()
def check(
    ctx: typer.Context,
    path: Path = Argument(..., help="LeRobot dataset directory."),
    profile: Path | None = Option(None, "--profile", "-p", help="Acceptance YAML."),
    full: bool = Option(False, "--full", help="Fetch all Hub files, including videos."),
    metadata_only: bool = Option(False, "--metadata-only", help="Skip frames and videos."),
    json_output: bool = Option(False, "--json", help="Output JSON."),
    html: Path | None = Option(None, "--html", help="Create an HTML review."),
    markdown: Path | None = Option(None, "--markdown", help="Write a Markdown report."),
    fail_on_warn: bool = Option(False, "--fail-on-warn", help="Exit 1 on warnings."),
    fail_on_skip: bool = Option(False, "--fail-on-skip", help="Exit 3 on skipped checks."),
    episodes: str | None = Option(None, "--episodes", help="Comma-separated IDs."),
    cache_dir: Path | None = Option(None, "--cache-dir", help="External video cache."),
    max_episodes: int | None = Option(None, "--max-episodes", min=1, help="Sample N episodes."),
    sample: str = Option("last", "--sample", help="Sample first or last N episodes."),
    io_timeout: int | None = Option(
        None, "--io-timeout", min=1, metavar="SECONDS", help="Total deadline (exit 124)."
    ),
) -> None:
    """Run acceptance checks on a dataset.

    Exit codes: 0 accepted (no FAIL) · 1 rejected (>=1 FAIL) · 2 unreadable dataset
    · 3 --fail-on-skip with SKIPped checks (verdict incomplete) · 124 timed out.
    """
    if io_timeout is not None:
        from tailor.watchdog import supervise_check

        args = _options(ctx, "path", "io_timeout")
        exit_code = supervise_check(["check", *args, "--", str(path)], io_timeout)
        if exit_code is None:
            message = f"check timed out after {io_timeout}s; acceptance could not be determined"
            typer.echo(f"tailor: {message}", err=True)
            if json_output:
                result = CheckResult(
                    "check_timeout", Status.FAIL, message, {"timeout_seconds": io_timeout}
                )
                typer.echo(render_json([result], str(path)))
            exit_code = 124
        raise typer.Exit(code=exit_code)

    from tailor.expectations import run_all
    from tailor.source import resolve_input

    def input_error(message: str) -> Never:
        typer.echo(message, err=True)
        if json_output:
            typer.echo(render_json([CheckResult("input_error", Status.FAIL, message)], str(path)))
        raise typer.Exit(2)

    prof = _profile(profile, input_error)
    if html and markdown and html.resolve() == markdown.resolve():
        input_error("--html and --markdown must use different output files")
    selected = None
    if episodes is not None:
        if metadata_only or max_episodes is not None:
            input_error("--episodes cannot be combined with --max-episodes or --metadata-only")
        try:
            parts = [part.strip() for part in episodes.split(",")]
            if not all(part.isdecimal() for part in parts):
                input_error("expected comma-separated nonnegative IDs for --episodes")
            selected = {int(part) for part in parts}
        except ValueError as exc:
            input_error(str(exc))
    if metadata_only and (full or max_episodes is not None):
        input_error("--metadata-only cannot be combined with --full or --max-episodes")
    if sample not in ("first", "last"):
        input_error(f"--sample must be 'first' or 'last', got {sample!r}")
    typer.echo("Resolving dataset input", err=True)
    # A successful input resolution without a local path is a Hub snapshot.
    try:
        metadata_only = metadata_only or (not full and not path.exists())
        if metadata_only and (selected is not None or max_episodes is not None):
            raise ValueError("remote frame sampling requires --full")
        root = resolve_input(str(path), full=full)
    except Exception as e:  # Hub errors also obey the input error contract.
        local = isinstance(e, (FileNotFoundError, NotADirectoryError))
        input_error(str(e) if local else f"input failed: {e}")

    typer.echo(
        "Metadata only: frames and videos excluded"
        if metadata_only
        else "Loading dataset metadata and frames",
        err=True,
    )
    try:
        if cache_dir is not None:
            from tailor.video_cache import validate_directory

            validate_directory(cache_dir, root)
        snap = load_snapshot(
            root,
            max_episodes=max_episodes,
            sample=sample,
            metadata_only=metadata_only,
            episode_ids=selected,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        input_error(str(exc))
    if not snap.readable:
        reason = snap.metadata_error
        if not snap.info:
            reason = "missing or invalid meta/info.json"
        elif not reason:
            location = "meta/episodes/chunk-*/file-*.parquet" if snap.v3 else "meta/episodes.jsonl"
            reason = f"missing or invalid {location}"
        input_error(f"dataset unreadable: {reason}")
    results = run_all(snap, prof, cache_dir=cache_dir, on_progress=partial(typer.echo, err=True))
    scope: dict = {
        "metadata_only": metadata_only,
        "episodes_total": len(snap.episodes or []),
        "episodes_loaded": len(snap.frames),
        "sample": sample if max_episodes is not None else None,
    }
    label = str(path)
    count = f"{len(snap.frames)}/{len(snap.episodes or [])}"
    if selected is not None:
        scope["episode_ids"] = sorted(selected)
        ids = ",".join(map(str, scope["episode_ids"]))
        label += f" (episodes {ids}, frames loaded for {count})"
    elif metadata_only:
        label += " (metadata only)"
    elif max_episodes is not None:
        label += f" ({sample} sample, frames loaded for {count} episodes)"
    if html is not None:
        from tailor.review import review_html

        try:
            _write_html(root, html, lambda: review_html(root, results, label))
        except (ValueError, OSError) as exc:
            input_error(f"cannot create review: {exc}")
    if json_output:
        typer.echo(render_json(results, str(path), scope=scope))
    else:
        render_terminal(results, label)
        if profile is not None:
            console.print(f"[dim]profile: {profile}[/dim]")
    if markdown is not None:
        from tailor.report import render_markdown

        markdown.write_text(render_markdown(results, label))
        err_console.print(f"[dim]markdown report: {markdown}[/dim]")
    statuses = {r.status for r in results}
    if Status.FAIL in statuses or (fail_on_warn and Status.WARN in statuses):
        raise typer.Exit(1)
    raise typer.Exit(3 if fail_on_skip and Status.SKIP in statuses else 0)


def _recheck(path: Path, profile: dict | None = None) -> int:
    from tailor.expectations import run_all

    results = run_all(load_snapshot(path), profile)
    render_terminal(results, str(path))
    return int(any(r.status == Status.FAIL for r in results))


@app.command(name="filter")
def filter_(
    path: Path = Argument(..., help="Path to a LeRobot-format dataset directory (v3.0)."),
    output: Path = Option(None, "--output", "-o", help="Default: <path>_filtered."),
    drop_episodes: str | None = Option(None, "--drop-episodes", help="IDs to drop, e.g. 3,17."),
    min_length: int | None = Option(None, "--min-length", help="Drop shorter episodes."),
    dedupe: bool = Option(False, "--dedupe", help="Drop later duplicates."),
    from_check: bool = Option(False, "--from-check", help="Drop failed episodes."),
    drop_warn: bool = Option(False, "--drop-warn", help="Include WARN with --from-check."),
    profile: Path | None = Option(None, "--profile", "-p", help="YAML for --from-check."),
    dry_run: bool = Option(False, "--dry-run", help="Preview the plan without writing data."),
    json_output: bool = Option(False, "--json", help="Print the dry-run plan as JSON."),
) -> None:
    """Filter episodes out of a dataset into a new dataset (the Cut stage).

    Applying a plan requires `pip install "lerobot-tailor[lerobot]"`.
    The output is re-checked after the rewrite; its verdict is printed.
    """
    if json_output and not dry_run:
        _abort("filter --json requires --dry-run")
    if not (drop_episodes or min_length is not None or dedupe or from_check):
        _abort(
            "no filter rule given (see --drop-episodes / --min-length / --dedupe / --from-check)"
        )
    from tailor import filtering
    from tailor.expectations import run_all

    snap = _dataset(path, metadata_only=dry_run and not (dedupe or from_check))
    if not snap.v3:
        version = (snap.info or {}).get("codebase_version")
        _abort(f"filter currently supports v3.0 datasets (this is {version}); convert first")
    prof = _profile(profile)
    results = run_all(snap, profile=prof) if from_check else None
    try:
        explicit = filtering.parse_episode_list(drop_episodes) if drop_episodes else None
        decision = filtering.collect_drops(
            snap,
            explicit=explicit,
            min_length=min_length,
            dedupe=dedupe,
            from_check=results,
            drop_warn=drop_warn,
        )
    except ValueError as e:
        _abort(f"cannot plan filter: {e}")
    plan = filtering.FilterPlan(decision, results)
    out = output or path.parent / f"{path.name}_filtered"
    if json_output:
        _json(plan.as_dict(path, out))
    else:
        console.print(filtering.render_decision(decision, len(snap.episodes or [])))
        if plan.blockers and (dry_run or not decision.n_drop):
            render_terminal(plan.blockers, str(path))
        if plan.error:
            err_console.print(f"[red]{plan.error}[/red]")
        elif dry_run:
            console.print("[bold]dry-run — nothing written[/bold]")
    if plan.error or dry_run:
        raise typer.Exit(int(bool(plan.error)))
    if not decision.n_drop:
        console.print("[green]nothing to drop — dataset unchanged[/green]")
        raise typer.Exit(code=0)

    if out.exists():
        console.print(f"[red]output exists:[/red] {out}")
        raise typer.Exit(code=2)
    try:
        filtering.rewrite_filtered_dataset(path, out, decision)
    except ImportError:
        _abort("lerobot not installed: pip install 'lerobot-tailor[lerobot]'")
    console.print(f"[green]wrote[/green] {out}")

    rejected = _recheck(out, prof)
    from tailor.ledger import append_event, event_for_filter

    append_event(out, event_for_filter(path, snap, decision.drop, out))
    raise typer.Exit(rejected)


@app.command()
def run(
    recipe: Path = Argument(..., help="Path to a versioned YAML recipe."),
    apply: bool = Option(False, "--apply", help="Write and recheck the recipe output."),
    json_output: bool = Option(False, "--json", help="Emit the run report as JSON."),
) -> None:
    """Preview or apply a dataset recipe."""
    from tailor.profile import ProfileError
    from tailor.recipe import load_recipe, run_recipe

    try:
        with redirect_stdout(sys.stderr) if json_output else nullcontext():
            result, code = run_recipe(load_recipe(recipe), apply=apply)
    except (OSError, ValueError, ProfileError, ImportError) as exc:
        typer.echo(f"recipe error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if json_output:
        _json(result)
    else:
        plan = result["plan"]
        typer.echo(
            f"{result['status'].upper()} · keep {len(plan['keep'])}, drop {len(plan['drop'])}"
        )
        for repair, enabled in plan["clean"].items():
            if enabled:
                typer.echo(f"  clean {repair}")
        if plan["reencode"]:
            typer.echo(f"  reencode H.264 CRF {plan['reencode']['crf']}")
        for item in plan["drop"]:
            typer.echo(f"  drop ep {item['episode_index']}: {', '.join(item['reasons'])}")
        _findings(result["output_checks"] or result["source_checks"], "  ")
        if result["error"]:
            typer.echo(result["error"], err=True)
        if result["status"] == "accepted":
            typer.echo(f"output: {plan['output']}")
    raise typer.Exit(code=code)


@app.command()
def clean(
    path: Path = Argument(..., help="LeRobot dataset directory."),
    apply: bool = Option(False, "--apply", help="Write repairs. Default is a dry run."),
    no_stats: bool = Option(False, "--no-stats", help="Skip stats recompute."),
    no_timestamps: bool = Option(False, "--no-timestamps", help="Keep timestamps."),
) -> None:
    """Deterministic repairs: recompute meta/stats.json, rebuild timestamps.

    Dry-run by default — shows what would change. With --apply, every replaced
    file is backed up to <dataset>_pre_clean/ outside the dataset root, then the
    dataset is re-checked and the verdict printed.
    """
    snap = _dataset(path)
    from tailor.cleaning import apply_clean, recompute_stats
    from tailor.expectations import check_episode_files

    do_stats, do_ts = not no_stats, not no_timestamps
    if not (do_stats or do_ts):
        _abort("nothing to do: both repairs disabled")
    data_files = check_episode_files(snap)
    if data_files.status == Status.FAIL:
        _abort(f"cannot clean dataset: {data_files.message}")

    if not apply:
        from tailor.cleaning import detect_timestamp_changes, stats_drift

        fps = snap.fps or 0
        files, rows = detect_timestamp_changes(snap, fps) if do_ts and fps else ([], 0)
        stats = snap.root / "meta" / "stats.json"
        stats_missing = do_stats and not stats.is_file()
        drift = []
        if do_stats and not stats_missing:
            try:
                fresh = recompute_stats(snap, timestamp_files=files, fps=fps)
                drift = stats_drift(json.loads(stats.read_text()), fresh)
            except (ValueError, OSError) as exc:
                _abort(f"cannot recompute stats: {exc}")
        console.print("[bold]dry-run — nothing written[/bold] (add --apply to repair)")
        if stats_missing:
            console.print(
                "  stats: [yellow]meta/stats.json missing — --apply would create it[/yellow]"
            )
        elif drift:
            console.print(
                f"  stats: [yellow]{len(drift)} drifted stat(s) would be rewritten[/yellow]"
            )
            for col, stat, delta in drift[:8]:
                console.print(f"    {col}.{stat}: {delta:.1%} off")
        elif do_stats:
            console.print("  stats: [green]no drift above 0.1%[/green] (round-trip noise floor)")
        if files:
            text = f"{rows} row(s) in {len(files)} file(s) would be rebuilt"
            console.print(f"  timestamps: [yellow]{text}[/yellow]")
        elif do_ts:
            console.print("  timestamps: [green]already consistent[/green]")
        raise typer.Exit(code=0)

    try:
        report = apply_clean(snap, stats=do_stats, timestamps=do_ts)
    except (ValueError, OSError) as e:
        _abort(f"cannot clean dataset: {e}")
    from tailor.ledger import append_event, event_for_clean

    ev = event_for_clean(report.stats_rewritten, len(report.timestamp_files), report.timestamp_rows)
    ev["result_fingerprint"] = dataset_fingerprint(path)
    append_event(path, ev)
    if report.backup_dir:
        console.print(f"[dim]backups: {report.backup_dir}[/dim]")
    if report.stats_rewritten:
        console.print("[green]stats.json rewritten[/green] from recomputed values")
    if report.timestamp_files:
        console.print(
            f"[green]timestamps rebuilt[/green] in {len(report.timestamp_files)} file(s), "
            f"{report.timestamp_rows} row(s) changed"
        )

    raise typer.Exit(_recheck(path))


@app.command()
def provenance(path: Path = Argument(..., help="Path to a dataset.")) -> None:
    """Show the tailor ledger: every filter/clean this dataset's lineage records."""
    from tailor.ledger import read_ledger, render_ledger

    _dataset(path, metadata_only=True)
    console.print(render_ledger(read_ledger(path)))


@app.command()
def diff(
    old: Path = Argument(..., help="Path to the older dataset version."),
    new: Path = Argument(..., help="Path to the newer dataset version."),
    json_out: bool = Option(False, "--json", help="Output JSON."),
) -> None:
    """Meta-level diff between two dataset versions (no decoding; exit 1 = differs)."""
    import dataclasses

    from tailor.diff import diff_datasets, render_diff

    try:
        report = diff_datasets(old, new)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    if json_out:
        _json(dataclasses.asdict(report))
    else:
        from rich.markdown import Markdown

        console.print(Markdown(render_diff(report)))
    raise typer.Exit(code=1 if report.has_differences() else 0)


@app.command()
def datasheet(
    path: Path = Argument(..., help="LeRobot dataset directory."),
    output: Path | None = Option(None, "--output", "-o", help="Datasheet path (default: stdout)."),
    profile: Path | None = Option(None, "--profile", "-p", help="Acceptance YAML."),
) -> None:
    """Generate a delivery datasheet: overview, features, acceptance, lineage."""
    from tailor.datasheet import build_datasheet
    from tailor.expectations import run_all

    prof = _profile(profile)
    snap = _dataset(path)
    text = build_datasheet(path, run_all(snap, prof))
    if output is None:
        console.print(text)
    else:
        output.write_text(text)
        console.print(f"datasheet written: {output}")


@app.command()
def sync(
    events: Path = Argument(..., help="CSV of matched physical events in seconds."),
    reference: str = Option(..., "--reference", help="Reference stream name."),
    tolerance_ms: float = Option(..., "--tolerance-ms", min=0),
    json_output: bool = Option(False, "--json"),
) -> None:
    """Measure clock offsets and drift relative to a reference stream."""
    from tailor.sync import diagnose

    try:
        report = diagnose(events, reference, tolerance_ms)
    except (ValueError, OSError) as exc:
        _abort(str(exc))
    if json_output:
        _json(report)
    else:

        def display(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.3f}"

        for row in report["streams"]:
            typer.echo(
                f"{row['stream']}  {row['status']}  matched={row['matched']} "
                f"max={display(row['max_abs_ms'])} ms  drift={display(row['drift_ppm'])} ppm  "
                f"missing={len(row['missing'])} extra={len(row['extra'])}"
            )
    states = {row["status"] for row in report["streams"]}
    raise typer.Exit(1 if "FAIL" in states else 3 if "INCOMPLETE" in states else 0)


@app.command()
def batch(
    ctx: typer.Context,
    paths: list[Path] = Argument(..., help="Dataset directories in reporting order."),
    jobs: int = Option(1, "--jobs", min=1, max=16),
    cache_dir: Path | None = Option(None, "--cache-dir"),
    episodes: str | None = Option(None, "--episodes"),
    profile: Path | None = Option(None, "--profile", "-p"),
    io_timeout: int | None = Option(None, "--io-timeout", min=1),
    metadata_only: bool = Option(False, "--metadata-only"),
    fail_on_warn: bool = Option(False, "--fail-on-warn"),
    fail_on_skip: bool = Option(False, "--fail-on-skip"),
    json_output: bool = Option(False, "--json"),
) -> None:
    """Check multiple local datasets, continuing after failures."""
    from tailor.batch import batch_check

    options = _options(ctx, "paths", "jobs", "json_output", "cache_dir")
    if cache_dir is not None:
        from tailor.video_cache import validate_batch
        from tailor.watchdog import supervise_check

        if io_timeout:
            code = supervise_check(
                [str(cache_dir), *map(str, paths)], io_timeout, module="tailor.video_cache"
            )
            if code is None:
                typer.echo("Cache path validation timed out. Continuing without caching.", err=True)
                cache_dir = None
            elif code:
                raise typer.Exit(2)
        else:
            try:
                validate_batch(cache_dir, paths)
            except (ValueError, OSError, RuntimeError) as exc:
                typer.echo(str(exc), err=True)
                raise typer.Exit(2) from exc
        if cache_dir is not None:
            options.append(f"--cache-dir={cache_dir}")
    report = batch_check([path.absolute() for path in paths], jobs, options)
    if json_output:
        _json(report)
    else:
        for row in report["results"]:
            failures = [r["name"] for r in row.get("checks", []) if r["status"] in ("WARN", "FAIL")]
            typer.echo(
                f"exit {row['exit_code']}  {row['dataset']}  "
                f"{row.get('error') or ', '.join(failures)}"
            )
        typer.echo(f"{report['accepted']}/{report['total']} accepted")
    for key, code in (("timed_out", 124), ("errors", 2), ("rejected", 1), ("incomplete", 3)):
        if report[key]:
            raise typer.Exit(code)


@app.command()
def relink(
    path: Path = Argument(..., help="Local LeRobot v3.0 directory."),
    output: Path | None = Option(None, "--output", "-o"),
    apply: bool = Option(False, "--apply", help="Publish a rechecked copy."),
    profile: Path | None = Option(None, "--profile", "-p", help="Additional output checks."),
    json_output: bool = Option(False, "--json"),
) -> None:
    """Find a final episode pointing beyond its video and verify a unique next shard."""
    from tailor.profile import ProfileError, load_profile
    from tailor.relink import relink as run_relink

    try:
        config = load_profile(profile) if profile else None
        report = run_relink(path, output, apply=apply, profile=config)
    except (ValueError, OSError, ProfileError) as exc:
        if json_output:
            typer.echo(json.dumps({"status": "blocked", "error": str(exc)}))
        else:
            typer.echo(f"relink: {exc}", err=True)
        raise typer.Exit(2) from exc
    if json_output:
        _json(report)
    else:
        typer.echo(report["status"].upper())
        for change in report["changes"]:
            typer.echo(
                f"ep {change['episode']}  {change['old_video']} {change['old_span_s']} -> "
                f"{change['new_video']} {change['new_span_s']} ({change['frames']} frames)"
            )
        if report["changes"]:
            typer.echo(report["notice"])
        _findings(report.get("checks", []))
        if "output" in report:
            typer.echo(f"output: {report['output']}")
    if report["status"] in ("rejected", "no_match"):
        raise typer.Exit(1)


@app.command()
def inspect(
    path: Path = Argument(..., help="Local dataset directory."),
    episode: int = Option(..., "--episode", min=0),
    html: Path = Option(..., "--html", help="New standalone HTML file outside the dataset."),
    samples: int = Option(7, "--samples", min=2, max=60),
    candidate: bool = Option(False, "--candidate", help="Preview proposed relink pointers."),
) -> None:
    """Compare camera frames alongside recorded state and action rows."""
    from tailor.inspector import inspect_episode

    try:
        _write_html(path, html, lambda: inspect_episode(path, episode, samples, candidate))
    except (ValueError, OSError) as exc:
        typer.echo(f"inspect: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"Episode {episode}: {html}")


@app.command()
def idle(
    path: Path,
    min_seconds: float = Option(1.0, "--min-seconds"),
    epsilon: float = Option(0.0, "--epsilon"),
    signal: str = Option("both", "--signal"),
    json_output: bool = Option(False, "--json"),
) -> None:
    """Locate sustained stationary intervals without trimming any frames."""
    from tailor.field import idle_report

    with _field_errors():
        report = idle_report(_dataset(path), min_seconds, epsilon, signal)
        _show(report, json_output)
        if report["unassessed"] or not report["observed_s"]:
            raise typer.Exit(3)


@app.command()
def coverage(
    path: Path,
    labels: Path | None = Option(None, "--labels"),
    quotas: Path | None = Option(None, "--quotas"),
    json_output: bool = Option(False, "--json"),
) -> None:
    """Count tasks and labels against per-category episode targets."""
    from tailor.field import coverage_report

    with _field_errors():
        report = coverage_report(_dataset(path, metadata_only=True), labels, quotas)
        _show(report, json_output)


@app.command()
def alignment(
    path: Path,
    config: Path = Option(..., "--config"),
    tolerance_ms: float = Option(..., "--tolerance-ms"),
    episode: int | None = Option(None, "--episode", min=0),
    json_output: bool = Option(False, "--json"),
) -> None:
    """Measure camera and sensor threshold events in specified time windows."""
    from tailor.alignment import alignment_report

    with _field_errors():
        report = alignment_report(_selected(path, episode), config, tolerance_ms)
        _show(report, json_output)
        states = {row["status"] for row in report["episodes"]}
        raise typer.Exit(1 if "FAIL" in states else 0 if states == {"PASS"} else 3)


@app.command()
def view(
    path: Path,
    episode: int | None = Option(None, "--episode", min=0),
    html: Path | None = Option(None, "--html"),
    report: Path | None = Option(None, "--report"),
) -> None:
    """Create linked local playback for one episode (first by default)."""
    from tailor.viewer import viewer

    with _field_errors():
        snap = _selected(path, episode, first=True)
        if episode is None:
            episode = (snap.episodes or [])[0]["episode_index"]
        target = html or Path(f"tailor-{episode}.html")
        _write_html(path, target, lambda: viewer(snap, int(episode), report))
        typer.echo(str(target.resolve()))


@app.command()
def rework(
    path: Path,
    output: Path | None = Option(None, "--output", "-o"),
    profile: Path | None = Option(None, "--profile", "-p"),
    marks: Path | None = Option(None, "--marks"),
    json_output: bool = Option(False, "--json"),
) -> None:
    """Export check findings and manual marks for repair or recapture review."""
    from tailor.rework import rework_report, save_queue

    with _field_errors():
        report = rework_report(_dataset(path), _profile(profile), marks)
        if output:
            save_queue(path, output, report)
        if json_output or not output:
            _show(report, json_output)
        else:
            typer.echo(f"{len(report['rows'])} findings · {output}")


def _selected(path: Path, episode: int | None, *, first: bool = False) -> DatasetSnapshot:
    snap = load_snapshot(
        path,
        episode_ids={episode} if episode is not None else None,
        max_episodes=1 if episode is None and first else None,
    )
    if not snap.readable or not snap.episodes:
        raise ValueError("unreadable or empty dataset")
    return snap


def _show(report: dict, as_json: bool) -> None:
    if as_json:
        _json(report)
    else:
        console.print_json(data=report)


@contextmanager
def _field_errors() -> Iterator[None]:
    try:
        yield
    except (ValueError, OSError, KeyError, TypeError, IndexError, OverflowError) as exc:
        typer.echo(f"invalid input: {exc}", err=True)
        raise typer.Exit(2) from exc


if __name__ == "__main__":
    app()
