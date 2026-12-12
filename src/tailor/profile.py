"""Acceptance profiles: configurable dataset requirements.

The suite ships with sane defaults, but "what counts as acceptable" differs
per robot, task and training config. A profile (YAML) declares per-check
thresholds and severities; tailor is the engine that executes it.

    # my_requirements.yaml
    checks:
      episode_lengths:
        min: 10
      timestamps:
        spacing_tolerance: 0.2
      fps:
        allowed: [30, 50]

Unknown check names or keys are rejected loudly — a typo in a requirements
file must fail fast, not silently keep a default that was meant to change.
"""

import math
from pathlib import Path
from sys import float_info

import yaml

from tailor.expectations import EXPECTATIONS
from tailor.model import Status

DEFAULTS: dict = {
    "codebase_version": {"allowed": ["v2.0", "v2.1", "v3.0"]},
    "fps": {"allowed": None},  # None = any positive fps
    "episode_lengths": {"min": 2},
    "timestamps": {"spacing_tolerance": 0.1},
    "stats_recompute": {"mean_tolerance": 0.05},
    "video_streams": {"frame_tolerance": 1, "fps_rel_tol": 0.05, "duration_tol": 0.02},
    "video_black": {"head_frames": 24, "tail_frames": 24, "dark_share": 0.9},
    # full-decode scan: OFF by default (minutes per GB). Opt in with
    # `video_content: {enabled: true}` in your profile.
    "video_content": {
        "enabled": False,
        "frozen_min_s": 1.0,
        "frozen_edge_s": 2.0,
        "frozen_ignore": [],
        "flat_min_s": 1.0,
        "blur_p99": 40.0,
        "black_onset": 40.0,
        "blur_cover": 0.95,
        "flicker_enabled": False,
        "flicker_min_hz": 3.0,
        "flicker_min_rms": 4.0,
        "flicker_window_s": 2.0,
    },
    "video_sync": {"tolerance": 0.05},
    "zero_variance": {"eps": 1e-6},
    "training_readiness": {"chunk_size": None},
    "action_quality": {
        "frozen_frames": 10,
        "clip_run": 5,
        "jump_sigma": 8,
        "jump_ratio": 0.01,
    },
}

# severities a profile may remap; PASS is never remappable
_REMAPPABLE = {Status.WARN, Status.FAIL}


class ProfileError(Exception):
    """Raised when a profile is structurally invalid."""


def load_profile(path: Path) -> dict:
    """Parse and validate a profile file into a per-check config dict."""
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except (OSError, UnicodeError) as e:
        raise ProfileError(f"cannot read {path}: {e}") from e
    except yaml.YAMLError as e:
        raise ProfileError(f"invalid YAML: {e}") from e
    return parse_profile(raw)


def _validate_value(name: str, key: str, value: object) -> None:
    def number(x: object) -> bool:
        return (
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0
        )

    if key == "allowed":
        if name == "fps" and value is None:
            return
        if isinstance(value, list) and value:
            if name == "fps" and all(number(v) and v > 0 for v in value):
                return
            if name == "codebase_version" and all(isinstance(v, str) and v for v in value):
                return
        expected = "a nonempty list of positive rates" if name == "fps" else "a list of versions"
    elif key == "frozen_ignore":
        if isinstance(value, list) and all(v in ("prefix", "mid", "suffix") for v in value):
            return
        expected = "a list of prefix, mid or suffix"
    elif key in (
        "min",
        "chunk_size",
        "frozen_frames",
        "clip_run",
        "head_frames",
        "tail_frames",
        "frame_tolerance",
    ):
        if key == "chunk_size" and value is None:
            return
        lower = 0 if key in ("frame_tolerance", "min") else 1
        if type(value) is int and value >= lower:
            return
        expected = f"an integer >= {lower}"
    elif key in ("dark_share", "blur_cover", "jump_ratio"):
        if number(value) and isinstance(value, (int, float)) and value <= 1:
            return
        expected = "a fraction between 0 and 1"
    else:
        if number(value):
            return
        expected = "a finite nonnegative number"
    raise ProfileError(f"checks.{name}.{key} must be {expected}, got {value!r}")


def parse_profile(raw: object) -> dict:
    """Validate an already parsed profile, including inline recipe checks."""
    if not isinstance(raw, dict) or "checks" not in raw:
        raise ProfileError("profile must be a mapping with a top-level 'checks' key")
    checks = raw["checks"]
    if not isinstance(checks, dict):
        raise ProfileError("'checks' must be a mapping")

    profile: dict = {}
    for name, cfg in checks.items():
        if name not in EXPECTATIONS:
            known = ", ".join(EXPECTATIONS)
            raise ProfileError(f"unknown check '{name}' (known: {known})")
        if cfg is None:
            continue
        if not isinstance(cfg, dict):
            raise ProfileError(f"checks.{name} must be a mapping")
        defaults = DEFAULTS.get(name, {})
        merged = dict(defaults)
        for key, value in cfg.items():
            if key == "severity":
                sev = str(value).upper()
                if sev not in ("WARN", "FAIL"):
                    raise ProfileError(
                        f"checks.{name}.severity must be WARN or FAIL, got {value!r}"
                    )
                merged["severity"] = sev
            elif key == "enabled":
                # orthogonal to severity: a disabled check is not run at all
                # (its SKIP row names the profile as the reason)
                if not isinstance(value, bool):
                    raise ProfileError(
                        f"checks.{name}.enabled must be true or false, got {value!r}"
                    )
                merged["enabled"] = value
            elif key not in defaults:
                raise ProfileError(f"checks.{name} has no configurable key '{key}'")
            elif name == "video_content" and key == "flicker_enabled":
                if not isinstance(value, bool):
                    raise ProfileError(f"checks.{name}.{key} must be true or false, got {value!r}")
                merged[key] = value
            elif name == "video_content" and key.startswith("flicker_"):
                if type(value) not in (int, float) or not 0 < value <= float_info.max:
                    raise ProfileError(f"checks.{name}.{key} must be a positive finite number")
                merged[key] = value
            else:
                _validate_value(name, key, value)
                merged[key] = value
        profile[name] = merged
    return profile


def default_profile() -> dict:
    """The built-in defaults, same shape as load_profile output."""
    return {name: dict(cfg) for name, cfg in DEFAULTS.items()}


def remap(result_status: Status, cfg: dict) -> Status:
    """Apply a profile's severity remap to one result."""
    target = cfg.get("severity")
    if target and result_status in _REMAPPABLE:
        return Status(target)
    return result_status
