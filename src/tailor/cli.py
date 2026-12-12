"""CLI entry point: `tailor check <path>` runs the acceptance suite."""

import json
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

import typer
from rich.console import Console

from tailor import __version__
from tailor.ledger import dataset_fingerprint
from tailor.loader import load_snapshot
from tailor.model import CheckResult, Status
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


@app.command()
def version() -> None:
    """Print the installed tailor version."""
    console.print(__version__)


@app.command()
def check(
    path: Path = typer.Argument(..., help="Path to a LeRobot-format dataset directory."),
    profile: Path | None = typer.Option(
        None, "--profile", "-p", help="YAML acceptance profile (per-check thresholds/severities)."
    ),
    full: bool = typer.Option(
        False,
        "--full",
        help=(
            "Remote repo id (org/name or org/name@ref, e.g. lerobot/pusht@v2.1):"
            " download the whole dataset, not just meta."
        ),
    ),
    metadata_only: bool = typer.Option(
        False,
        "--metadata-only",
        help="Preflight metadata without loading frame data or inspecting videos.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    html: Path | None = typer.Option(
        None, "--html", help="Write a searchable local review report."
    ),
    markdown: Path | None = typer.Option(
        None,
        "--markdown",
        help="Also write a PR/dataset-card friendly Markdown report to this file.",
    ),
    fail_on_warn: bool = typer.Option(
        False, "--fail-on-warn", help="Exit 1 on WARN findings too (strict CI gate)."
    ),
    fail_on_skip: bool = typer.Option(
        False,
        "--fail-on-skip",
        help=(
            "Exit 3 when any check was SKIPped (e.g. remote meta-only runs leave "
            "file-dependent checks unjudged — a green exit there is not a full pass)."
        ),
    ),
    episodes: str | None = typer.Option(
        None, "--episodes", help="Load frames for these comma-separated episode IDs."
    ),
    cache_dir: Path | None = typer.Option(
        None, "--cache-dir", help="Reuse video content measurements outside the dataset."
    ),
    max_episodes: int | None = typer.Option(
        None,
        "--max-episodes",
        min=1,
        help="Load frame data for N episodes. Dataset-wide metadata and video checks still run.",
    ),
    sample: str = typer.Option(
        "last",
        "--sample",
        help=(
            "With --max-episodes: load frames from the 'first' or 'last' (default) N episodes. "
            "Tail-end episodes are a common corruption site, so 'last' is the default."
        ),
    ),
    io_timeout: int | None = typer.Option(
        None,
        "--io-timeout",
        min=1,
        metavar="SECONDS",
        help="Set a total deadline for the check, including input loading (exit 124).",
    ),
) -> None:
    """Run acceptance checks on a dataset.

    Exit codes: 0 accepted (no FAIL) · 1 rejected (>=1 FAIL) · 2 unreadable dataset
    · 3 --fail-on-skip with SKIPped checks (verdict incomplete) · 124 timed out.
    """
    if io_timeout is not None:
        from tailor.watchdog import supervise_check

        args = ["check", f"--sample={sample}"]
        for flag, value in (
            ("--profile", profile),
            ("--markdown", markdown),
            ("--html", html),
            ("--max-episodes", max_episodes),
            ("--episodes", episodes),
            ("--cache-dir", cache_dir),
        ):
            if value is not None:
                args.append(f"{flag}={value}")
        for flag, enabled in (
            ("--full", full),
            ("--metadata-only", metadata_only),
            ("--json", json_output),
            ("--fail-on-warn", fail_on_warn),
            ("--fail-on-skip", fail_on_skip),
        ):
            if enabled:
                args.append(flag)
        args.extend(("--", str(path)))
        exit_code = supervise_check(args, io_timeout)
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
    from tailor.profile import ProfileError, load_profile
    from tailor.source import resolve_input

    def input_error(message: str) -> None:
        typer.echo(message, err=True)
        if json_output:
            typer.echo(render_json([CheckResult("input_error", Status.FAIL, message)], str(path)))

    prof = None
    if profile is not None:
        try:
            prof = load_profile(profile)
        except ProfileError as e:
            input_error(f"invalid profile: {e}")
            raise typer.Exit(code=2) from e
    if html and markdown and html.resolve() == markdown.resolve():
        input_error("--html and --markdown must use different output files")
        raise typer.Exit(2)
    selected = None
    if episodes is not None:
        try:
            parts = [part.strip() for part in episodes.split(",")]
            if not all(part.isdecimal() for part in parts):
                raise ValueError("expected comma-separated nonnegative IDs for --episodes")
            selected = {int(part) for part in parts}
            if metadata_only or max_episodes is not None:
                raise ValueError(
                    "--episodes cannot be combined with --max-episodes or --metadata-only"
                )
        except ValueError as exc:
            input_error(str(exc))
            raise typer.Exit(2) from exc
    if metadata_only and (full or max_episodes is not None):
        input_error("--metadata-only cannot be combined with --full or --max-episodes")
        raise typer.Exit(code=2)
    if sample not in ("first", "last"):
        input_error(f"--sample must be 'first' or 'last', got {sample!r}")
        raise typer.Exit(code=2)
    typer.echo("Resolving dataset input", err=True)
    # A successful input resolution without a local path is a Hub snapshot.
    try:
        metadata_only = metadata_only or (not full and not path.exists())
        if metadata_only and selected is not None:
            raise ValueError("remote frame sampling requires --full")
        root = resolve_input(str(path), full=full)
    except (FileNotFoundError, NotADirectoryError) as e:
        input_error(str(e))
        raise typer.Exit(code=2) from e
    except Exception as e:  # HF/network errors are many and varied; keep the
        # exit-code contract (2 = unreadable input) instead of a raw traceback
        input_error(f"input failed: {e}")
        raise typer.Exit(code=2) from e

    if metadata_only and max_episodes is not None:
        input_error("remote frame sampling requires --full")
        raise typer.Exit(code=2)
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
        raise typer.Exit(2) from exc
    if not snap.readable:
        reason = snap.metadata_error
        if not snap.info:
            reason = "missing or invalid meta/info.json"
        elif not reason:
            location = (
                "meta/episodes/chunk-*/file-*.parquet"
                if snap.info.get("codebase_version") == "v3.0"
                else "meta/episodes.jsonl"
            )
            reason = f"missing or invalid {location}"
        input_error(f"dataset unreadable: {reason}")
        raise typer.Exit(code=2)
    results = run_all(
        snap,
        profile=prof,
        cache_dir=cache_dir,
        on_progress=lambda message: typer.echo(message, err=True),
    )
    scope: dict = {
        "metadata_only": metadata_only,
        "episodes_total": len(snap.episodes or []),
        "episodes_loaded": len(snap.frames),
        "sample": sample if max_episodes is not None else None,
    }
    label = str(path)
    if selected is not None:
        scope["episode_ids"] = sorted(selected)
        ids = ",".join(map(str, sorted(selected)))
        count = f"{len(snap.frames)}/{len(snap.episodes or [])}"
        label += f" (episodes {ids}, frames loaded for {count})"
    elif metadata_only:
        label += " (metadata only)"
    elif max_episodes is not None:
        count = f"{len(snap.frames)}/{len(snap.episodes or [])}"
        label += f" ({sample} sample, frames loaded for {count} episodes)"
    if html is not None:
        from tailor.review import review_html

        try:
            if html.resolve().is_relative_to(root.resolve()) or html.suffix.lower() != ".html":
                raise ValueError("choose an .html file outside the dataset")
            with html.open("x", encoding="utf-8") as file:
                file.write(review_html(root, results, label))
        except (ValueError, OSError) as exc:
            input_error(f"cannot create review: {exc}")
            raise typer.Exit(2) from exc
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
    fails = sum(r.status == Status.FAIL for r in results)
    warns = sum(r.status == Status.WARN for r in results)
    skips = sum(r.status == Status.SKIP for r in results)
    if fails or (fail_on_warn and warns):
        exit_code = 1
    elif fail_on_skip and skips:
        exit_code = 3
    else:
        exit_code = 0
    raise typer.Exit(code=exit_code)


@app.command(name="filter")
def filter_(
    path: Path = typer.Argument(..., help="Path to a LeRobot-format dataset directory (v3.0)."),
    output: Path = typer.Option(
        None, "--output", "-o", help="Output directory (default: <path>_filtered)."
    ),
    drop_episodes: str | None = typer.Option(
        None, "--drop-episodes", help="Comma-separated episode indices to drop, e.g. '3,17,23'."
    ),
    min_length: int | None = typer.Option(
        None, "--min-length", help="Drop episodes shorter than this many frames."
    ),
    dedupe: bool = typer.Option(
        False, "--dedupe", help="Drop later members of duplicate episode groups."
    ),
    from_check: bool = typer.Option(
        False, "--from-check", help="Drop episodes flagged by FAIL checks (run the suite first)."
    ),
    drop_warn: bool = typer.Option(
        False, "--drop-warn", help="With --from-check: WARN-flagged episodes too."
    ),
    profile: Path | None = typer.Option(
        None, "--profile", "-p", help="YAML acceptance profile for --from-check."
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview the plan without writing data."),
    json_output: bool = typer.Option(False, "--json", help="Print the dry-run plan as JSON."),
) -> None:
    """Filter episodes out of a dataset into a new dataset (the Cut stage).

    Applying a plan requires `pip install "lerobot-tailor[lerobot]"`.
    The output is re-checked after the rewrite; its verdict is printed.
    """
    if json_output and not dry_run:
        err_console.print("[red]filter --json requires --dry-run[/red]")
        raise typer.Exit(code=2)
    if not any([drop_episodes, min_length is not None, dedupe, from_check]):
        err_console.print(
            "[red]no filter rule given[/red] "
            "(see --drop-episodes / --min-length / --dedupe / --from-check)"
        )
        raise typer.Exit(code=2)
    from tailor.expectations import run_all
    from tailor.filtering import (
        FilterPlan,
        collect_drops,
        parse_episode_list,
        render_decision,
        rewrite_filtered_dataset,
    )

    snap = load_snapshot(path, metadata_only=dry_run and not (dedupe or from_check))
    if not snap.readable:
        err_console.print("[red]dataset unreadable[/red]")
        raise typer.Exit(code=2)
    version = (snap.info or {}).get("codebase_version")
    if version != "v3.0":
        err_console.print(
            f"[red]filter currently supports v3.0 datasets (this is {version});[/red] "
            "convert first (lerobot's conversion scripts) or wait for v2 support"
        )
        raise typer.Exit(code=2)

    prof = None
    if profile is not None:
        from tailor.profile import ProfileError, load_profile

        try:
            prof = load_profile(profile)
        except ProfileError as e:
            err_console.print(f"[red]invalid profile:[/red] {e}")
            raise typer.Exit(code=2) from e
    results = None
    if from_check:
        results = run_all(snap, profile=prof)

    try:
        explicit = parse_episode_list(drop_episodes) if drop_episodes else None
        decision = collect_drops(
            snap,
            explicit=explicit,
            min_length=min_length,
            dedupe=dedupe,
            from_check=results,
            drop_warn=drop_warn,
        )
    except ValueError as e:
        err_console.print(f"[red]cannot plan filter:[/red] {e}")
        raise typer.Exit(code=2) from e
    plan = FilterPlan(decision, results)
    out = output or path.parent / f"{path.name}_filtered"
    if json_output:
        typer.echo(json.dumps(plan.as_dict(path, out), indent=2, ensure_ascii=False))
    else:
        console.print(render_decision(decision, len(snap.episodes or [])))
        if plan.blockers and (dry_run or not decision.n_drop):
            render_terminal(plan.blockers, str(path))
        if plan.error:
            err_console.print(f"[red]{plan.error}[/red]")
        elif dry_run:
            console.print("[bold]dry-run — nothing written[/bold]")
    if plan.error:
        raise typer.Exit(code=1)
    if dry_run:
        raise typer.Exit(code=0)
    if not decision.n_drop:
        console.print("[green]nothing to drop — dataset unchanged[/green]")
        raise typer.Exit(code=0)

    if out.exists():
        console.print(f"[red]output exists:[/red] {out}")
        raise typer.Exit(code=2)
    try:
        rewrite_filtered_dataset(path, out, decision)
    except ImportError:
        err_console.print("[red]lerobot not installed:[/red] pip install 'lerobot-tailor[lerobot]'")
        raise typer.Exit(code=2) from None
    console.print(f"[green]wrote[/green] {out}")

    # Re-check stage: the product must pass acceptance again — under the SAME
    # profile that drove the drops, or the verdict answers a different question
    new_snap = load_snapshot(out)
    recheck = run_all(new_snap, profile=prof)
    render_terminal(recheck, str(out))
    from tailor.ledger import append_event, event_for_filter

    append_event(out, event_for_filter(path, snap, decision.drop, out))
    raise typer.Exit(code=int(any(r.status == Status.FAIL for r in recheck)))


@app.command()
def run(
    recipe: Path = typer.Argument(..., help="Path to a versioned YAML recipe."),
    apply: bool = typer.Option(False, "--apply", help="Write and recheck the recipe output."),
    json_output: bool = typer.Option(False, "--json", help="Emit the run report as JSON."),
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
        typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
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
        for item in result["output_checks"] or result["source_checks"]:
            if item["status"] in (Status.FAIL, Status.WARN):
                typer.echo(f"  {item['status']} {item['name']}: {item['message']}")
        if result["error"]:
            typer.echo(result["error"], err=True)
        if result["status"] == "accepted":
            typer.echo(f"output: {plan['output']}")
    raise typer.Exit(code=code)


@app.command()
def clean(
    path: Path = typer.Argument(..., help="Path to a LeRobot-format dataset directory."),
    apply: bool = typer.Option(
        False, "--apply", help="Write the repairs (default is a dry-run that only reports)."
    ),
    no_stats: bool = typer.Option(False, "--no-stats", help="Skip stats recompute."),
    no_timestamps: bool = typer.Option(False, "--no-timestamps", help="Skip timestamp rebuild."),
) -> None:
    """Deterministic repairs: recompute meta/stats.json, rebuild timestamps.

    Dry-run by default — shows what would change. With --apply, every replaced
    file is backed up to <dataset>_pre_clean/ outside the dataset root, then the
    dataset is re-checked and the verdict printed.
    """
    snap = load_snapshot(path)
    if not snap.readable:
        console.print("[red]dataset unreadable[/red]")
        raise typer.Exit(code=2)
    from tailor.cleaning import _QUANTILE_KEY, apply_clean, recompute_stats
    from tailor.expectations import check_episode_files, run_all

    do_stats, do_ts = not no_stats, not no_timestamps
    if not (do_stats or do_ts):
        console.print("[red]nothing to do:[/red] both repairs disabled")
        raise typer.Exit(code=2)
    data_files = check_episode_files(snap)
    if data_files.status == Status.FAIL:
        err_console.print(f"[red]cannot clean dataset:[/red] {data_files.message}")
        raise typer.Exit(code=2)

    if not apply:
        fps = float((snap.info or {}).get("fps", 0))
        from tailor.cleaning import detect_timestamp_changes

        files, rows = (
            detect_timestamp_changes(snap, fps) if do_ts and 0 < fps < float("inf") else ([], 0)
        )
        stats = snap.root / "meta" / "stats.json"
        drift = None
        stats_missing = do_stats and not stats.is_file()
        if do_stats and stats.is_file():
            try:
                fresh = recompute_stats(snap, timestamp_files=files, fps=fps)
            except (ValueError, OSError) as e:
                err_console.print(f"[red]cannot recompute stats:[/red] {e}")
                raise typer.Exit(code=2) from e
            old = json.loads(stats.read_text())
            import numpy as np

            cols = [c for c in fresh if c in old and c not in ("timestamp",)]
            diffs = []
            for c in cols:
                for stat in fresh[c]:
                    if stat not in ("mean", "std") and not _QUANTILE_KEY.fullmatch(stat):
                        continue
                    if stat not in old[c]:
                        continue
                    a, b = np.asarray(old[c][stat], float), np.asarray(fresh[c][stat], float)
                    if a.shape != b.shape or not a.size:
                        continue
                    scale = np.maximum(np.abs(a), 1e-9)
                    d = float((np.abs(a - b) / scale).max())
                    # 0.1% is float round-trip noise, not drift. Note this is
                    # the "would rewriting change anything" bar — the
                    # stats_recompute CHECK judges quality against its own
                    # mean_tolerance (default 5%), so a dataset can sit between
                    # the two: clean sees nothing worth rewriting, check flags
                    # drift. Different questions, different bars.
                    if d > 1e-3:
                        diffs.append((c, stat, d))
            drift = diffs
        console.print("[bold]dry-run — nothing written[/bold] (add --apply to repair)")
        if stats_missing:
            console.print(
                "  stats: [yellow]meta/stats.json missing — --apply would create it"
                " from recomputation[/yellow]"
            )
        elif do_stats:
            if drift:
                console.print(
                    f"  stats: [yellow]{len(drift)} drifted stat(s) would be rewritten[/yellow]"
                )
                for c, stat, d in drift[:8]:
                    console.print(f"    {c}.{stat}: {d:.1%} off")
            else:
                console.print(
                    "  stats: [green]no drift above 0.1%[/green] "
                    "(round-trip noise floor — rewriting would not change anything real)"
                )
        if do_ts:
            if files:
                console.print(
                    f"  timestamps: [yellow]{rows} row(s) in {len(files)} file(s) would be rebuilt"
                )
            else:
                console.print("  timestamps: [green]already consistent[/green]")
        raise typer.Exit(code=0)

    try:
        report = apply_clean(snap, stats=do_stats, timestamps=do_ts)
    except (ValueError, OSError) as e:
        err_console.print(f"[red]cannot clean dataset:[/red] {e}")
        raise typer.Exit(code=2) from e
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

    new_snap = load_snapshot(path)
    recheck = run_all(new_snap)
    render_terminal(recheck, str(path))
    raise typer.Exit(code=int(any(r.status == Status.FAIL for r in recheck)))


@app.command()
def provenance(path: Path = typer.Argument(..., help="Path to a dataset.")) -> None:
    """Show the tailor ledger: every filter/clean this dataset's lineage records."""
    from tailor.ledger import read_ledger, render_ledger

    snap = load_snapshot(path, metadata_only=True)
    if not snap.readable:
        console.print("[red]dataset unreadable[/red]")
        raise typer.Exit(code=2)
    console.print(render_ledger(read_ledger(path)))


@app.command()
def diff(
    old: Path = typer.Argument(..., help="Path to the older dataset version."),
    new: Path = typer.Argument(..., help="Path to the newer dataset version."),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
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
        typer.echo(json.dumps(dataclasses.asdict(report), indent=2, ensure_ascii=False))
    else:
        from rich.markdown import Markdown

        console.print(Markdown(render_diff(report)))
    raise typer.Exit(code=1 if report.has_differences() else 0)


@app.command()
def datasheet(
    path: Path = typer.Argument(..., help="Path to a LeRobot-format dataset directory."),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Write the datasheet here (default: stdout)."
    ),
    profile: Path | None = typer.Option(
        None, "--profile", "-p", help="YAML acceptance profile used for the acceptance section."
    ),
) -> None:
    """Generate a delivery datasheet: overview, features, acceptance, lineage."""
    from tailor.datasheet import build_datasheet
    from tailor.expectations import run_all
    from tailor.profile import ProfileError, load_profile

    try:
        prof = load_profile(profile) if profile else None
    except ProfileError as exc:
        typer.echo(f"invalid profile: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    snap = load_snapshot(path)
    if not snap.readable:
        console.print("[red]dataset unreadable[/red]")
        raise typer.Exit(code=2)
    text = build_datasheet(path, run_all(snap, prof))
    if output is None:
        console.print(text)
    else:
        output.write_text(text)
        console.print(f"datasheet written: {output}")


@app.command()
def sync(
    events: Path = typer.Argument(..., help="CSV of matched physical events in seconds."),
    reference: str = typer.Option(..., "--reference", help="Reference stream name."),
    tolerance_ms: float = typer.Option(..., "--tolerance-ms", min=0),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Measure clock offsets and drift relative to a reference stream."""
    from tailor.sync import diagnose

    try:
        report = diagnose(events, reference, tolerance_ms)
    except (ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    if json_output:
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False))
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
    paths: list[Path] = typer.Argument(..., help="Dataset directories in reporting order."),
    jobs: int = typer.Option(1, "--jobs", min=1, max=16),
    cache_dir: Path | None = typer.Option(None, "--cache-dir"),
    episodes: str | None = typer.Option(None, "--episodes"),
    profile: Path | None = typer.Option(None, "--profile", "-p"),
    io_timeout: int | None = typer.Option(None, "--io-timeout", min=1),
    metadata_only: bool = typer.Option(False, "--metadata-only"),
    fail_on_warn: bool = typer.Option(False, "--fail-on-warn"),
    fail_on_skip: bool = typer.Option(False, "--fail-on-skip"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Check multiple local datasets, continuing after failures."""
    from tailor.batch import batch_check

    options = [
        flag
        for flag, on in (
            ("--metadata-only", metadata_only),
            ("--fail-on-warn", fail_on_warn),
            ("--fail-on-skip", fail_on_skip),
        )
        if on
    ]
    if io_timeout:
        options.append(f"--io-timeout={io_timeout}")
    if profile:
        options.append(f"--profile={profile}")
    if episodes is not None:
        options.append(f"--episodes={episodes}")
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
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False))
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
    path: Path = typer.Argument(..., help="Local LeRobot v3.0 directory."),
    output: Path | None = typer.Option(None, "--output", "-o"),
    apply: bool = typer.Option(False, "--apply", help="Publish a rechecked copy."),
    profile: Path | None = typer.Option(None, "--profile", "-p", help="Additional output checks."),
    json_output: bool = typer.Option(False, "--json"),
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
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        typer.echo(report["status"].upper())
        for change in report["changes"]:
            typer.echo(
                f"ep {change['episode']}  {change['old_video']} {change['old_span_s']} -> "
                f"{change['new_video']} {change['new_span_s']} ({change['frames']} frames)"
            )
        if report["changes"]:
            typer.echo(report["notice"])
        for check in report.get("checks", []):
            if check["status"] in ("FAIL", "WARN"):
                typer.echo(f"{check['status']} {check['name']}: {check['message']}")
        if "output" in report:
            typer.echo(f"output: {report['output']}")
    if report["status"] in ("rejected", "no_match"):
        raise typer.Exit(1)


@app.command()
def inspect(
    path: Path = typer.Argument(..., help="Local dataset directory."),
    episode: int = typer.Option(..., "--episode", min=0),
    html: Path = typer.Option(..., "--html", help="New standalone HTML file outside the dataset."),
    samples: int = typer.Option(7, "--samples", min=2, max=60),
    candidate: bool = typer.Option(False, "--candidate", help="Preview proposed relink pointers."),
) -> None:
    """Compare camera frames alongside recorded state and action rows."""
    from tailor.inspector import inspect_episode

    try:
        if html.resolve().is_relative_to(path.resolve()) or html.suffix.lower() != ".html":
            raise ValueError("choose an .html file outside the dataset")
        page = inspect_episode(path, episode, samples, candidate)
        with html.open("x", encoding="utf-8") as file:
            file.write(page)
    except (ValueError, OSError) as exc:
        typer.echo(f"inspect: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"Episode {episode}: {html}")


if __name__ == "__main__":
    app()
