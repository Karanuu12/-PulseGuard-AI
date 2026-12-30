"""Simple synthetic physiological pulse-signal generation.

This module creates a fake (synthetic) pulse signal for learning and demos.
It does NOT read real sensor data. Instead, it builds:
1) a clean pulse wave with a known frequency (default: 1.2 Hz),
2) random noise (like measurement/electrical noise),
3) slow baseline drift (like slow lighting changes).

The corrupted signal is the sum of these parts, so we can see how noise and
slow lighting changes can hide useful pulse information.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticPulseComponents:
    """Container for the generated synthetic signal and its parts.

    All arrays have the same shape: (n_samples,).
    Times are in seconds.
    """

    timestamps_s: np.ndarray
    clean_pulse: np.ndarray
    noise: np.ndarray
    baseline_drift: np.ndarray
    corrupted_signal: np.ndarray
    sampling_hz: float
    pulse_hz: float


def _validate_signal_params(
    *,
    duration_s: float,
    sampling_hz: float,
    pulse_hz: float,
    noise_std: float,
    drift_hz: float,
) -> int:
    """Validate inputs and return the number of samples."""
    for name, value in {
        "duration_s": duration_s,
        "sampling_hz": sampling_hz,
        "pulse_hz": pulse_hz,
        "noise_std": noise_std,
        "drift_hz": drift_hz,
    }.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
    if duration_s <= 0:
        raise ValueError("duration_s must be > 0")
    if sampling_hz <= 0:
        raise ValueError("sampling_hz must be > 0")
    if pulse_hz <= 0:
        raise ValueError("pulse_hz must be > 0")
    if noise_std < 0:
        raise ValueError("noise_std must be >= 0")
    if drift_hz < 0:
        raise ValueError("drift_hz must be >= 0")
    if drift_hz >= pulse_hz:
        raise ValueError("drift_hz must be slower than pulse_hz")

    n_samples = int(round(duration_s * sampling_hz))
    if n_samples < 2:
        raise ValueError("duration_s * sampling_hz must produce at least 2 samples")
    return n_samples


def make_timebase(duration_s: float = 10.0, sampling_hz: float = 30.0) -> np.ndarray:
    """Create evenly spaced timestamps in seconds.

    Example: duration_s=10.0 and sampling_hz=30.0 gives 300 samples.
    The timestamps start at 0.0 and step by 1/sampling_hz.
    """
    if not np.isfinite(duration_s) or not np.isfinite(sampling_hz):
        raise ValueError("duration_s and sampling_hz must be finite numbers")
    if duration_s <= 0:
        raise ValueError("duration_s must be > 0")
    if sampling_hz <= 0:
        raise ValueError("sampling_hz must be > 0")

    n_samples = int(round(duration_s * sampling_hz))
    if n_samples < 2:
        raise ValueError("duration_s * sampling_hz must produce at least 2 samples")
    return np.arange(n_samples, dtype=float) / float(sampling_hz)


def clean_pulse(
    timestamps_s: np.ndarray,
    pulse_hz: float = 1.2,
    amplitude: float = 1.0,
    phase_rad: float = 0.0,
) -> np.ndarray:
    """Generate a clean sinusoidal pulse signal.

    A 1.2 Hz signal repeats 1.2 times every second (72 beats per minute).
    We use a sine wave because it is simple and easy to visualize.
    """
    timestamps_s = np.asarray(timestamps_s, dtype=float)
    if timestamps_s.ndim != 1 or timestamps_s.size == 0:
        raise ValueError("timestamps_s must be a non-empty 1D array")
    if not np.all(np.isfinite(timestamps_s)):
        raise ValueError("timestamps_s must contain only finite values")
    if not np.isfinite(pulse_hz) or pulse_hz <= 0:
        raise ValueError("pulse_hz must be a finite number > 0")
    if not np.isfinite(amplitude):
        raise ValueError("amplitude must be a finite number")
    if not np.isfinite(phase_rad):
        raise ValueError("phase_rad must be a finite number")

    return amplitude * np.sin(2.0 * np.pi * pulse_hz * timestamps_s + phase_rad)


def random_noise(
    n_samples: int,
    noise_std: float = 0.25,
    seed: int = 42,
) -> np.ndarray:
    """Generate random Gaussian noise.

    "Gaussian noise" means random values centered around 0. Most values are small,
    and larger values are less common. The fixed seed makes the result reproducible
    (the same seed gives the same random numbers).
    """
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be a finite number >= 0")
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")

    rng = np.random.default_rng(int(seed))
    return rng.normal(loc=0.0, scale=float(noise_std), size=int(n_samples))


def baseline_drift(
    timestamps_s: np.ndarray,
    drift_amplitude: float = 0.4,
    drift_hz: float = 0.1,
    phase_rad: float = 0.0,
) -> np.ndarray:
    """Generate slow baseline drift (simulated lighting change).

    Baseline drift is a slow up-and-down change added to the signal. We use a
    low-frequency sine wave (default 0.1 Hz) so it changes much slower than the
    1.2 Hz pulse.
    """
    timestamps_s = np.asarray(timestamps_s, dtype=float)
    if timestamps_s.ndim != 1 or timestamps_s.size == 0:
        raise ValueError("timestamps_s must be a non-empty 1D array")
    if not np.all(np.isfinite(timestamps_s)):
        raise ValueError("timestamps_s must contain only finite values")
    for name, value in {
        "drift_amplitude": drift_amplitude,
        "drift_hz": drift_hz,
        "phase_rad": phase_rad,
    }.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
    if drift_hz < 0:
        raise ValueError("drift_hz must be >= 0")

    return drift_amplitude * np.sin(2.0 * np.pi * drift_hz * timestamps_s + phase_rad)


def generate_synthetic_pulse(
    duration_s: float = 10.0,
    sampling_hz: float = 30.0,
    pulse_hz: float = 1.2,
    pulse_amplitude: float = 1.0,
    noise_std: float = 0.25,
    drift_amplitude: float = 0.4,
    drift_hz: float = 0.1,
    seed: int = 42,
) -> SyntheticPulseComponents:
    """Generate a clean pulse, noise, drift, and the combined corrupted signal.

    Defaults are chosen for a clear demo:
    - 10 seconds at 30 samples/second (300 samples), similar to video frame rates.
    - 1.2 Hz pulse = 72 beats per minute.
    - 0.1 Hz drift = slow lighting change (much slower than the pulse).
    - fixed seed = reproducible noise.
    """
    n_samples = _validate_signal_params(
        duration_s=duration_s,
        sampling_hz=sampling_hz,
        pulse_hz=pulse_hz,
        noise_std=noise_std,
        drift_hz=drift_hz,
    )

    timestamps_s = make_timebase(duration_s=duration_s, sampling_hz=sampling_hz)
    clean = clean_pulse(timestamps_s, pulse_hz=pulse_hz, amplitude=pulse_amplitude)
    noise = random_noise(n_samples=n_samples, noise_std=noise_std, seed=seed)
    drift = baseline_drift(timestamps_s, drift_amplitude=drift_amplitude, drift_hz=drift_hz)
    corrupted = clean + noise + drift

    # Safety check: all outputs should line up sample-by-sample.
    if not (len(timestamps_s) == len(clean) == len(noise) == len(drift) == len(corrupted) == n_samples):
        raise RuntimeError("Internal error: generated component lengths do not match")

    return SyntheticPulseComponents(
        timestamps_s=timestamps_s,
        clean_pulse=clean,
        noise=noise,
        baseline_drift=drift,
        corrupted_signal=corrupted,
        sampling_hz=float(sampling_hz),
        pulse_hz=float(pulse_hz),
    )
