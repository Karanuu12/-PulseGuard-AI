import numpy as np
import pytest

from pulseguard.signal_processing.synthetic import (
    baseline_drift,
    clean_pulse,
    generate_synthetic_pulse,
    make_timebase,
    random_noise,
)


def test_make_timebase_shape_and_spacing():
    t = make_timebase(duration_s=10.0, sampling_hz=30.0)

    assert t.shape == (300,)
    assert t.dtype == float
    assert t[0] == 0.0
    assert np.isclose(np.median(np.diff(t)), 1.0 / 30.0)
    assert np.isclose(t[-1], (300 - 1) / 30.0)


def test_generate_synthetic_pulse_has_expected_length_and_shapes():
    result = generate_synthetic_pulse(duration_s=10.0, sampling_hz=30.0, pulse_hz=1.2, seed=42)

    assert result.timestamps_s.shape == (300,)
    assert result.clean_pulse.shape == (300,)
    assert result.noise.shape == (300,)
    assert result.baseline_drift.shape == (300,)
    assert result.corrupted_signal.shape == (300,)
    assert result.sampling_hz == 30.0
    assert result.pulse_hz == 1.2


def test_clean_pulse_has_1_2_hz_frequency():
    # 10 seconds * 1.2 cycles/second = 12 full cycles.
    t = make_timebase(duration_s=10.0, sampling_hz=100.0)
    signal = clean_pulse(t, pulse_hz=1.2, amplitude=1.0, phase_rad=0.0)

    # Check the dominant frequency using FFT (most energy should be at 1.2 Hz).
    freqs = np.fft.rfftfreq(len(t), d=1.0 / 100.0)
    magnitudes = np.abs(np.fft.rfft(signal))
    # Ignore DC (0 Hz) so we pick the pulse frequency.
    magnitudes[0] = 0.0
    dominant_hz = float(freqs[np.argmax(magnitudes)])
    assert np.isclose(dominant_hz, 1.2, atol=1e-6)

    # Also verify the sine formula directly at known points.
    idx_0_5s = int(round(0.5 * 100.0))
    assert np.isclose(signal[idx_0_5s], np.sin(2.0 * np.pi * 1.2 * 0.5), atol=1e-12)
    # At t=0, sin(0)=0.
    assert np.isclose(signal[0], 0.0, atol=1e-12)


def test_noise_is_reproducible_with_same_seed_and_differs_with_other_seed():
    noise_a = random_noise(n_samples=300, noise_std=0.25, seed=42)
    noise_b = random_noise(n_samples=300, noise_std=0.25, seed=42)
    noise_c = random_noise(n_samples=300, noise_std=0.25, seed=7)

    assert np.array_equal(noise_a, noise_b)
    assert not np.array_equal(noise_a, noise_c)
    assert np.isclose(np.mean(noise_a), 0.0, atol=0.1)


def test_corrupted_signal_contains_noise_and_baseline_drift():
    result = generate_synthetic_pulse(
        duration_s=10.0,
        sampling_hz=30.0,
        pulse_hz=1.2,
        noise_std=0.25,
        drift_amplitude=0.4,
        drift_hz=0.1,
        seed=42,
    )

    # Corrupted signal should be the exact sum of components.
    assert np.allclose(result.corrupted_signal, result.clean_pulse + result.noise + result.baseline_drift)

    # It should be different from clean pulse because noise/drift were added.
    assert not np.allclose(result.corrupted_signal, result.clean_pulse)
    assert np.max(np.abs(result.noise)) > 0
    assert np.max(np.abs(result.baseline_drift)) > 0


def test_baseline_drift_is_slower_than_pulse():
    # 10 seconds at 0.1 Hz => 1 full cycle (much slower than 1.2 Hz pulse).
    t = make_timebase(duration_s=10.0, sampling_hz=100.0)
    drift = baseline_drift(t, drift_amplitude=0.4, drift_hz=0.1)

    # One full cycle in 10 seconds means one peak.
    peaks = np.where((drift[1:-1] > drift[:-2]) & (drift[1:-1] > drift[2:]))[0]
    assert len(peaks) == 1


def test_generate_synthetic_pulse_reproducible_with_same_seed():
    a = generate_synthetic_pulse(seed=123)
    b = generate_synthetic_pulse(seed=123)
    c = generate_synthetic_pulse(seed=999)

    assert np.array_equal(a.noise, b.noise)
    assert np.array_equal(a.corrupted_signal, b.corrupted_signal)
    assert not np.array_equal(a.noise, c.noise)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"duration_s": 0}, "duration_s must be > 0"),
        ({"sampling_hz": 0}, "sampling_hz must be > 0"),
        ({"pulse_hz": 0}, "pulse_hz must be > 0"),
        ({"noise_std": -1}, "noise_std must be >= 0"),
        ({"drift_hz": 1.2}, "drift_hz must be slower than pulse_hz"),
    ],
)
def test_generate_synthetic_pulse_rejects_invalid_parameters(kwargs, message):
    params = dict(duration_s=10.0, sampling_hz=30.0, pulse_hz=1.2, seed=42)
    params.update(kwargs)
    with pytest.raises(ValueError, match=message):
        generate_synthetic_pulse(**params)
