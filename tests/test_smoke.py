"""Smoke tests: package imports and CLI contract hold before any real feature exists."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

import tailor
from tailor.cli import app

runner = CliRunner()


def _pyproject_version() -> str:
    import tomllib
    from pathlib import Path as _P

    data = tomllib.loads((_P(__file__).parent.parent / "pyproject.toml").read_text())
    return str(data["project"]["version"])


def test_version_exports() -> None:
    """__version__ used to be a stale hardcoded string (0.5.0 through
    v0.9.0 releases). It must equal pyproject.toml, the release truth."""
    assert tailor.__version__ == _pyproject_version()


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert tailor.__version__ in result.stdout


def test_cli_check_exit_code_is_error_while_unimplemented() -> None:
    # exit 2 keeps scripts and CI from mistaking a stub for a passing check
    result = runner.invoke(app, ["check", "/nonexistent"])
    assert result.exit_code == 2


def test_version_command() -> None:
    from typer.testing import CliRunner

    from tailor import __version__
    from tailor.cli import app

    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_provenance_empty_ledger(tmp_path) -> None:
    from typer.testing import CliRunner

    from tailor.cli import app
    from test_expectations import make_fixture

    ds = make_fixture(tmp_path)
    result = CliRunner().invoke(app, ["provenance", str(ds)])
    assert result.exit_code == 0
    assert "has not been filtered" in result.stdout


def test_fail_on_skip_exit_code(tmp_path: Path) -> None:
    """--fail-on-skip turns a SKIP-laden green run into exit 3: a CI gate
    over a meta-only checkout is not a full pass."""
    from typer.testing import CliRunner

    from tailor.cli import app
    from test_expectations import make_fixture

    ds = make_fixture(tmp_path)
    runner = CliRunner()
    # clean dataset still SKIPs deep checks (video_content default-off) —
    # enough SKIPs that --fail-on-skip must flag the incomplete verdict
    r = runner.invoke(app, ["check", str(ds), "--fail-on-skip"])
    assert r.exit_code == 3, (r.exit_code, r.output)
    r2 = runner.invoke(app, ["check", str(ds)])
    assert r2.exit_code == 0  # without the flag a no-FAIL run stays green


def test_json_stdout_stays_pure_with_markdown(tmp_path: Path) -> None:
    """--json --markdown together: stdout must parse with plain json.load.
    The 'markdown report:' line used to follow the JSON on stdout, and every
    downstream json.load / jq in CI choked on it ("Extra data")."""
    import json as _json

    from typer.testing import CliRunner

    from tailor.cli import app
    from test_expectations import make_fixture

    ds = make_fixture(tmp_path)
    runner = CliRunner()  # click>=8.2: stdout/stderr already separated
    r = runner.invoke(app, ["check", str(ds), "--json", "--markdown", str(tmp_path / "r.md")])
    assert r.exit_code == 0, (r.exit_code, r.output)
    data = _json.loads(r.stdout)  # plain loads, no raw_decode crutch
    assert data["verdict"] in ("accepted", "rejected")
    assert "Loading dataset metadata and frames" in r.stderr
    assert "Checking video_files" in r.stderr
    assert (tmp_path / "r.md").is_file()


def test_cli_reports_check_start_before_the_check_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tailor.expectations import EXPECTATIONS
    from tailor.model import CheckResult, DatasetSnapshot
    from test_expectations import make_fixture

    def abort(_snap: DatasetSnapshot, _cfg: dict) -> CheckResult:
        raise RuntimeError("check did not finish")

    ds = make_fixture(tmp_path)
    monkeypatch.setitem(EXPECTATIONS, "video_files", abort)
    result = runner.invoke(app, ["check", str(ds), "--json"])

    assert isinstance(result.exception, RuntimeError)
    assert result.stdout == ""
    assert result.stderr.splitlines()[-1] == "Checking video_files"


def test_clean_returns_failure_if_recheck_rejects_dataset(tmp_path: Path) -> None:
    from test_expectations import make_fixture

    ds = make_fixture(tmp_path, "nan", fmt="v3.0")
    result = runner.invoke(app, ["clean", str(ds), "--apply", "--no-stats"])
    assert result.exit_code == 1, result.output
    assert "REJECTED" in result.stdout


def test_clean_keeps_stats_when_a_required_shard_is_missing(tmp_path: Path) -> None:
    from test_expectations import make_fixture

    ds = make_fixture(tmp_path, "missing-file", fmt="v3.0")
    stats = ds / "meta/stats.json"
    before = stats.read_bytes()
    result = runner.invoke(app, ["clean", str(ds), "--apply"])
    assert result.exit_code == 2, result.output
    assert "data shard(s) missing" in result.stderr
    assert stats.read_bytes() == before
