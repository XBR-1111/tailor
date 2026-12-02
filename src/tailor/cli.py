"""CLI entry point: `tailor check <path>` runs the acceptance suite."""

import json
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

import typer
from rich.console import Console

from tailor import __version__
from tailor.expectations import run_all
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
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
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
    max_episodes: int | None = typer.Option(
        None,
        "--max-episodes",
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
            ("--max-episodes", max_episodes),
        ):
            if value is not None:
                args.append(f"{flag}={value}")
        for flag, enabled in (
            ("--full", full),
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

    from tailor.profile import ProfileError, load_profile
    from tailor.source import resolve_input

    typer.echo("Resolving dataset input", err=True)
    # A successful input resolution without a local path is a Hub snapshot.
    try:
        metadata_only = not full and not path.exists()
        root = resolve_input(str(path), full=full)
    except (FileNotFoundError, NotADirectoryError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=2) from e
    except Exception as e:  # HF/network errors are many and varied; keep the
        # exit-code contract (2 = unreadable input) instead of a raw traceback
        console.print(f"[red]input failed:[/red] {e}")
        raise typer.Exit(code=2) from e

    prof = None
    if profile is not None:
        try:
            prof = load_profile(profile)
        except ProfileError as e:
            console.print(f"[red]invalid profile:[/red] {e}")
            raise typer.Exit(code=2) from e
    if sample not in ("first", "last"):
        console.print(f"[red]--sample must be 'first' or 'last', got {sample!r}[/red]")
        raise typer.Exit(code=2)
    typer.echo("Loading dataset metadata and frames", err=True)
    snap = load_snapshot(
        root, max_episodes=max_episodes, sample=sample, metadata_only=metadata_only
    )
    if not snap.readable:
        console.print(
            "[red]dataset unreadable:[/red] missing meta/info.json or meta/episodes.jsonl"
        )
        raise typer.Exit(code=2)
    results = run_all(snap, profile=prof, on_progress=lambda message: typer.echo(message, err=True))
    if json_output:
        typer.echo(render_json(results, str(path)))
    else:
        render_terminal(results, str(path))
        if profile is not None:
            console.print(f"[dim]profile: {profile}[/dim]")
    if markdown is not None:
        from tailor.report import render_markdown

        markdown.write_text(render_markdown(results, str(path)))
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
    from tailor.filtering import (
        FilterPlan,
        collect_drops,
        parse_episode_list,
        render_decision,
        rewrite_filtered_dataset,
    )

    snap = load_snapshot(path)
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
    from tailor.expectations import check_episode_files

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

    snap = load_snapshot(path)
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

    for p in (old, new):
        snap = load_snapshot(p)
        if not snap.readable:
            console.print(f"[red]dataset unreadable: {p}[/red]")
            raise typer.Exit(code=2)
    report = diff_datasets(old, new)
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
    from tailor.profile import load_profile

    snap = load_snapshot(path)
    if not snap.readable:
        console.print("[red]dataset unreadable[/red]")
        raise typer.Exit(code=2)
    prof = load_profile(profile) if profile else None
    text = build_datasheet(path, run_all(snap, prof))
    if output is None:
        console.print(text)
    else:
        output.write_text(text)
        console.print(f"datasheet written: {output}")


if __name__ == "__main__":
    app()
