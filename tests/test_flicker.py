import numpy as np
import pytest

from tailor.flicker import FlickerSpan, detect_flicker
from tailor.profile import ProfileError, parse_profile


def _detect(times: np.ndarray, luma: np.ndarray) -> tuple[list[FlickerSpan], int]:
    return detect_flicker(times, luma, min_hz=3.0, min_rms=4.0, window_s=2.0)


@pytest.mark.parametrize("hz", [7.3, 10.0, 15.0])
def test_recovers_periodic_brightness_at_30_fps(hz: float) -> None:
    times = np.arange(180) / 30
    luma = np.array([80, 100, 120, 140]) + (12 * np.cos(2 * np.pi * hz * times))[:, None]
    hits, windows = _detect(times, luma)
    assert windows == 5
    assert len(hits) == 1
    assert hits[0].frequency_hz == pytest.approx(hz, abs=0.15)
    assert hits[0].start_s == 0
    assert hits[0].end_s == pytest.approx(times[-1])


@pytest.mark.parametrize("kind", ["drift", "cut", "local flash", "noise", "anti-phase stripes"])
def test_ignores_noncoherent_or_nonperiodic_brightness(kind: str) -> None:
    times = np.arange(180) / 30
    periodic = 20 * np.cos(2 * np.pi * 10 * times)
    perturbation = {
        "drift": 35 * times[:, None],
        "cut": 70 * (times[:, None] > 2.5),
        "local flash": periodic[:, None] * [1, 0, 0, 0],
        "noise": np.random.default_rng(5).normal(0, 12, (180, 4)),
        "anti-phase stripes": periodic[:, None] * [1, 1, -1, -1],
    }[kind]
    hits, windows = _detect(times, np.array([80, 100, 120, 140]) + perturbation)
    assert windows > 0
    assert hits == []


def test_inconsistent_timestamps_do_not_produce_a_frequency() -> None:
    times = np.cumsum(np.tile([0.01, 0.055], 90))
    luma = np.full((len(times), 4), 120.0)
    assert _detect(times, luma) == ([], 0)
    assert _detect(times[:5], luma[:5]) == ([], 0)


@pytest.mark.parametrize(
    "key,value",
    [
        ("flicker_enabled", "true"),
        ("flicker_min_hz", 0),
        ("flicker_min_rms", float("nan")),
        ("flicker_window_s", True),
    ],
)
def test_invalid_flicker_config_is_rejected(key: str, value: object) -> None:
    with pytest.raises(ProfileError, match=key):
        parse_profile({"checks": {"video_content": {key: value}}})
