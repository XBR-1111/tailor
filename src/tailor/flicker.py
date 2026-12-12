"""Conservative detection of periodic, spatially coherent video brightness changes."""

from dataclasses import dataclass

import numpy as np

MIN_FRAMES = 12
MIN_CYCLES = 4
MIN_EXPLAINED_POWER = 0.65
MIN_PHASE_AGREEMENT = 0.8


@dataclass(frozen=True)
class FlickerSpan:
    start_s: float
    end_s: float
    frequency_hz: float
    brightness_rms: float

    def as_dict(self) -> dict[str, float]:
        return {
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "frequency_hz": round(self.frequency_hz, 2),
            "brightness_rms": round(self.brightness_rms, 2),
        }


def quadrant_means(gray: np.ndarray) -> list[float]:
    """Use several regions so a local light or moving object alone cannot trigger a hit."""
    half_height, half_width = np.asarray(gray.shape) // 2
    return [
        float(region.mean())
        for rows in (gray[:half_height], gray[half_height:])
        for region in (rows[:, :half_width], rows[:, half_width:])
    ]


def _detrend(values: np.ndarray, x: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0)
    return centered - x[:, None] * ((x @ centered) / (x @ x))


def _window_peak(
    brightness: np.ndarray, dt: float, min_hz: float, min_rms: float
) -> tuple[float, float] | None:
    n = len(brightness)
    x = np.arange(n) - (n - 1) / 2
    regions = _detrend(brightness, x)
    global_signal = np.median(regions, axis=1)
    # Oversample the spectrum so the window need not contain an integer number
    # of cycles. Confirm the candidate using a sinusoid fit on the original data.
    fft_size = 8 * n
    hz = np.fft.rfftfreq(fft_size, dt)
    candidates = np.flatnonzero(hz >= max(min_hz, MIN_CYCLES / (n * dt)))
    if not candidates.size:
        return None
    spectrum = np.abs(np.fft.rfft(global_signal, n=fft_size))
    frequency = float(hz[candidates[np.argmax(spectrum[candidates])]])

    phase = (2 * np.pi * frequency * dt) * np.arange(n)
    basis = _detrend(np.column_stack((np.cos(phase), np.sin(phase))), x)
    signals = np.column_stack((global_signal, regions))
    fit = basis @ np.linalg.lstsq(basis, signals, rcond=1e-8)[0]
    power = np.sum(fit**2, axis=0)
    rms = np.sqrt(power / n)
    if rms[0] < min_rms:
        return None

    total_power = np.sum(signals**2, axis=0)
    strength = power >= MIN_EXPLAINED_POWER * total_power
    agreement = fit[:, 0] @ fit[:, 1:] >= MIN_PHASE_AGREEMENT * np.sqrt(power[0] * power[1:])
    if strength[0] and np.count_nonzero(strength[1:] & agreement & (rms[1:] >= min_rms)) >= 3:
        return frequency, float(rms[0])
    return None


def detect_flicker(
    times: np.ndarray, brightness: np.ndarray, *, min_hz: float, min_rms: float, window_s: float
) -> tuple[list[FlickerSpan], int]:
    """Return episode-relative flagged spans and the count of analyzable windows."""
    if len(times) < MIN_FRAMES:
        return [], 0
    spacing = np.diff(times)
    positive = spacing[np.isfinite(spacing) & (spacing > 0)]
    if not positive.size:
        return [], 0

    # Use timestamp cadence, not nominal FPS. Reject windows spanning a gap,
    # missing timestamp, or distinctly variable cadence before using an FFT.
    typical_dt = float(np.median(positive))
    size = max(MIN_FRAMES, round(min(window_s / typical_dt, len(times))))
    last = len(times) - size
    starts = list(range(0, last, size // 2))
    starts.append(last)
    findings: list[FlickerSpan] = []
    windows = 0
    for start in starts:
        stop = start + size
        pts = times[start:stop]
        dt = float((pts[-1] - pts[0]) / (size - 1))
        if (
            not np.isfinite(dt)
            or dt <= 0
            or max(min_hz, MIN_CYCLES / (size * dt)) > 0.5 / dt
            or not np.all(np.abs(spacing[start : stop - 1] - dt) <= 0.25 * dt)
            or not np.all(np.abs((pts - pts[0]) - dt * np.arange(size)) <= 0.35 * dt)
        ):
            continue
        windows += 1
        peak = _window_peak(brightness[start:stop], dt, min_hz, min_rms)
        if peak is None:
            continue
        frequency, rms = peak
        span = FlickerSpan(float(pts[0]), float(pts[-1]), frequency, rms)
        if (
            findings
            and span.start_s <= findings[-1].end_s + dt
            and abs(span.frequency_hz - findings[-1].frequency_hz) <= 1 / (size * dt)
        ):
            previous = findings[-1]
            strongest = max(previous, span, key=lambda hit: hit.brightness_rms)
            findings[-1] = FlickerSpan(
                previous.start_s, span.end_s, strongest.frequency_hz, strongest.brightness_rms
            )
        else:
            findings.append(span)
    return findings, windows
