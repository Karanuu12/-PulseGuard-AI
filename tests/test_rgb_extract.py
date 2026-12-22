"""Tests for timestamped RGB extraction (PG-W01-M2-02).

These tests use synthetic ``VideoFrame`` objects (NumPy arrays) and mock
the frame generator consumed by :mod:`pulseguard.video_processing.rgb_extract`.
No real/private video dataset is required, and no decoding library needs
to be exercised: ``extract_rgb_means`` is driven through the same
``iter_video_frames`` seam the real decoder plugs into.

Covered behaviour (prompt requirements 1-10):
    1. RGB extraction produces CSV output.
    2. CSV contains exactly ``timestamp, r_mean, g_mean, b_mean``.
    3. All measurements are numeric.
    4. Timestamps are preserved (actual ``timestamp_s``, not rebased).
    5. RGB values remain within 0-255.
    6. Correct RGB channel ordering (channel 0=R, 1=G, 2=B).
    7. A known synthetic RGB image produces the expected channel means.
    8. Invalid video input is handled.
    9. Empty or failed decoding is handled.
   10. Number of CSV rows matches successfully processed frames.
"""

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from pulseguard.contracts import VideoFrame
from pulseguard.video_processing import rgb_extract
from pulseguard.video_processing.rgb_extract import (
    calculate_frame_mean_rgb,
    extract_rgb_means,
    iter_rgb_samples,
    main,
)

EXPECTED_COLUMNS = ["timestamp", "r_mean", "g_mean", "b_mean"]


# ---------------------------------------------------------------------------
# Synthetic frames and a fake frame iterator (mock for the decoder output)
# ---------------------------------------------------------------------------


def make_frame(
    frame_index: int, timestamp_s: float, pixels, dtype=np.uint8
) -> VideoFrame:
    """Build a ``VideoFrame`` from a nested ``HxWx3`` pixel list."""
    return VideoFrame(
        frame_index=frame_index,
        timestamp_s=timestamp_s,
        rgb=np.array(pixels, dtype=dtype),
    )


def solid_frame(
    frame_index: int,
    timestamp_s: float,
    rgb_value: tuple[int, int, int],
    shape: tuple[int, int] = (2, 3),
) -> VideoFrame:
    """Build a frame filled with one solid RGB colour."""
    rgb = np.empty((*shape, 3), dtype=np.uint8)
    rgb[...] = rgb_value
    return VideoFrame(frame_index=frame_index, timestamp_s=timestamp_s, rgb=rgb)


class FakeFrames:
    """In-memory stand-in for the ``iter_video_frames`` generator.

    ``error_after`` optionally makes iteration raise ``ValueError`` after
    that many frames have been yielded, simulating a decoding failure.
    ``close()`` records that the extractor released the iterator.
    """

    def __init__(self, frames, error_after: int | None = None) -> None:
        self._frames = list(frames)
        self._error_after = error_after
        self.closed = False

    def __iter__(self):
        for index, frame in enumerate(self._frames):
            if self._error_after is not None and index >= self._error_after:
                raise ValueError("simulated decoding failure")
            yield frame
        if self._error_after is not None and self._error_after >= len(self._frames):
            raise ValueError("simulated decoding failure")

    def close(self) -> None:
        self.closed = True


def patch_frames(monkeypatch, frames, error_after: int | None = None) -> FakeFrames:
    """Replace the frame generator in ``rgb_extract`` with ``FakeFrames``."""
    fake = FakeFrames(frames, error_after=error_after)
    monkeypatch.setattr(rgb_extract, "iter_video_frames", lambda path: fake)
    return fake


@pytest.fixture()
def dummy_video(tmp_path: Path) -> Path:
    """An existing (but content-free) video path; decoding is mocked out."""
    video = tmp_path / "video.mp4"
    video.write_bytes(b"fake video bytes; decoding is mocked in these tests")
    return video


def read_csv(path: Path):
    """Return ``(fieldnames, rows)`` with rows as raw CSV string dicts."""
    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        return reader.fieldnames, list(reader)


def numeric_rows(rows) -> list[tuple[float, float, float, float]]:
    """Parse every CSV field as ``float`` (raises if any value is non-numeric)."""
    return [
        (
            float(row["timestamp"]),
            float(row["r_mean"]),
            float(row["g_mean"]),
            float(row["b_mean"]),
        )
        for row in rows
    ]


# ---------------------------------------------------------------------------
# 7 (helper level) + 6: known synthetic image / channel ordering
# ---------------------------------------------------------------------------


def test_calculate_frame_mean_rgb_known_synthetic_image():
    """A hand-computed 2x2 image yields the expected per-channel means.

    R = (0 + 30 + 60 + 90) / 4 = 45
    G = (10 + 40 + 70 + 100) / 4 = 55
    B = (20 + 50 + 80 + 110) / 4 = 65
    """
    rgb = np.array(
        [
            [[0, 10, 20], [30, 40, 50]],
            [[60, 70, 80], [90, 100, 110]],
        ],
        dtype=np.uint8,
    )
    assert calculate_frame_mean_rgb(rgb) == (45.0, 55.0, 65.0)


@pytest.mark.parametrize(
    "rgb_value,expected",
    [
        ((255, 0, 0), (255.0, 0.0, 0.0)),  # pure red -> r_mean only
        ((0, 255, 0), (0.0, 255.0, 0.0)),  # pure green -> g_mean only
        ((0, 0, 255), (0.0, 0.0, 255.0)),  # pure blue -> b_mean only
        ((200, 10, 30), (200.0, 10.0, 30.0)),  # asymmetric: catches R/B swaps
    ],
)
def test_calculate_frame_mean_rgb_channel_ordering(rgb_value, expected):
    """Channel 0 is Red, 1 is Green, 2 is Blue (RGB, not BGR)."""
    frame = solid_frame(0, 0.0, rgb_value)
    assert calculate_frame_mean_rgb(frame.rgb) == expected


@pytest.mark.parametrize(
    "bad_rgb",
    [
        np.zeros((4, 4), dtype=np.uint8),  # missing channel axis
        np.zeros((4, 4, 4), dtype=np.uint8),  # 4 channels, not RGB
        np.zeros((0, 4, 3), dtype=np.uint8),  # empty image
    ],
)
def test_calculate_frame_mean_rgb_rejects_invalid_arrays(bad_rgb):
    with pytest.raises(ValueError):
        calculate_frame_mean_rgb(bad_rgb)


def test_iter_rgb_samples_preserves_timestamps_and_order():
    """iter_rgb_samples yields (timestamp, r, g, b) in frame order."""
    frames = [
        solid_frame(0, 1.25, (10, 20, 30)),
        solid_frame(1, 1.333333, (40, 50, 60)),
    ]
    samples = list(iter_rgb_samples(frames))
    assert samples == [
        (1.25, 10.0, 20.0, 30.0),
        (1.333333, 40.0, 50.0, 60.0),
    ]


def test_iter_rgb_samples_rejects_non_finite_timestamp():
    frame = solid_frame(0, float("inf"), (1, 2, 3))
    with pytest.raises(ValueError, match="non-finite"):
        list(iter_rgb_samples([frame]))


# ---------------------------------------------------------------------------
# 1, 2, 3, 4, 5, 6, 7, 10: end-to-end (mocked generator) CSV extraction
# ---------------------------------------------------------------------------


def test_extraction_produces_csv_with_expected_rows(dummy_video, tmp_path, monkeypatch):
    frames = [
        solid_frame(0, 0.0, (100, 100, 100)),
        solid_frame(1, 0.04, (120, 110, 100)),
        solid_frame(2, 0.08, (140, 130, 120)),
    ]
    fake = patch_frames(monkeypatch, frames)
    output = tmp_path / "rgb.csv"

    count = extract_rgb_means(dummy_video, output)
    fieldnames, rows = read_csv(output)

    # 1. CSV output produced; 10. row count matches processed frames.
    assert output.is_file()
    assert count == 3
    assert len(rows) == count
    assert fake.closed, "frame iterator must be closed after extraction"


def test_csv_contains_exact_required_columns(dummy_video, tmp_path, monkeypatch):
    patch_frames(monkeypatch, [solid_frame(0, 0.0, (1, 2, 3))])
    output = tmp_path / "rgb.csv"

    extract_rgb_means(dummy_video, output)
    fieldnames, _rows = read_csv(output)

    # 2. Exactly these columns, in this order, and nothing else.
    assert fieldnames == EXPECTED_COLUMNS


def test_csv_measurements_are_numeric(dummy_video, tmp_path, monkeypatch):
    frames = [
        solid_frame(0, 0.0, (10, 20, 30)),
        solid_frame(1, 0.04, (40, 50, 60)),
    ]
    patch_frames(monkeypatch, frames)
    output = tmp_path / "rgb.csv"

    extract_rgb_means(dummy_video, output)
    _fieldnames, rows = read_csv(output)

    # 3. Every field parses as a finite float (float() raises otherwise).
    for timestamp, r_mean, g_mean, b_mean in numeric_rows(rows):
        assert all(math.isfinite(v) for v in (timestamp, r_mean, g_mean, b_mean))


def test_timestamps_are_preserved(dummy_video, tmp_path, monkeypatch):
    """Actual timestamps (non-zero start, irregular gaps) reach the CSV.

    Irregular, non-zero timestamps prove they are neither rebased to
    zero nor fabricated from the frame index / a nominal frame rate.
    """
    timestamps = [12.5, 12.54, 12.75, 13.5]
    frames = [solid_frame(i, ts, (10, 10, 10)) for i, ts in enumerate(timestamps)]
    patch_frames(monkeypatch, frames)
    output = tmp_path / "rgb.csv"

    extract_rgb_means(dummy_video, output)
    _fieldnames, rows = read_csv(output)

    csv_timestamps = [row[0] for row in numeric_rows(rows)]
    assert csv_timestamps == pytest.approx(timestamps, abs=1e-6)


def test_rgb_values_within_0_to_255(dummy_video, tmp_path, monkeypatch):
    """Extreme synthetic colours stay inside the valid [0, 255] range."""
    frames = [
        solid_frame(0, 0.0, (0, 0, 0)),  # all-black lower bound
        solid_frame(1, 0.04, (255, 255, 255)),  # all-white upper bound
        solid_frame(2, 0.08, (255, 0, 128)),  # mixed extremes
    ]
    patch_frames(monkeypatch, frames)
    output = tmp_path / "rgb.csv"

    extract_rgb_means(dummy_video, output)
    _fieldnames, rows = read_csv(output)

    for _timestamp, r_mean, g_mean, b_mean in numeric_rows(rows):
        assert 0.0 <= r_mean <= 255.0
        assert 0.0 <= g_mean <= 255.0
        assert 0.0 <= b_mean <= 255.0


def test_csv_rgb_channel_ordering_and_known_means(dummy_video, tmp_path, monkeypatch):
    """6+7 through the CSV: distinct R/G/B values land in the right columns."""
    known = make_frame(
        0,
        0.0,
        [
            [[0, 10, 20], [30, 40, 50]],
            [[60, 70, 80], [90, 100, 110]],
        ],
    )
    asymmetric = solid_frame(1, 0.04, (200, 10, 30))
    patch_frames(monkeypatch, [known, asymmetric])
    output = tmp_path / "rgb.csv"

    extract_rgb_means(dummy_video, output)
    _fieldnames, rows = read_csv(output)
    parsed = numeric_rows(rows)

    # Hand-computed means: R=45, G=55, B=65 for the known image.
    assert parsed[0][1:] == pytest.approx((45.0, 55.0, 65.0), abs=1e-6)
    # Solid (200, 10, 30) in RGB must not come out swapped as (30, 10, 200).
    assert parsed[1][1:] == pytest.approx((200.0, 10.0, 30.0), abs=1e-6)


def test_row_count_matches_processed_frames_with_max_frames(
    dummy_video, tmp_path, monkeypatch
):
    """10. With max_frames, returned count and CSV rows both equal the limit."""
    frames = [solid_frame(i, i * 0.04, (10 * i, 10 * i, 10 * i)) for i in range(5)]
    patch_frames(monkeypatch, frames)
    output = tmp_path / "rgb.csv"

    count = extract_rgb_means(dummy_video, output, max_frames=2)
    _fieldnames, rows = read_csv(output)

    assert count == 2
    assert len(rows) == 2


def test_cli_extracts_csv(dummy_video, tmp_path, monkeypatch, capsys):
    """main() returns 0 and reports the processed-frame count."""
    frames = [solid_frame(i, i * 0.04, (10, 20, 30)) for i in range(3)]
    patch_frames(monkeypatch, frames)
    output = tmp_path / "rgb.csv"

    exit_code = main([str(dummy_video), "-o", str(output)])
    fieldnames, rows = read_csv(output)

    assert exit_code == 0
    assert len(rows) == 3
    assert fieldnames == EXPECTED_COLUMNS
    assert "Processed 3 frames" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 8 + 9: invalid input, empty stream, and failed decoding
# ---------------------------------------------------------------------------


def test_missing_video_raises_and_creates_no_output(tmp_path):
    output = tmp_path / "rgb.csv"
    with pytest.raises(FileNotFoundError):
        extract_rgb_means(tmp_path / "does_not_exist.mp4", output)
    assert not output.exists()


def test_directory_as_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_rgb_means(tmp_path, tmp_path / "rgb.csv")


def test_invalid_max_frames_raises(dummy_video, tmp_path):
    with pytest.raises(ValueError, match="max_frames"):
        extract_rgb_means(dummy_video, tmp_path / "rgb.csv", max_frames=0)


def test_failed_decoding_propagates(dummy_video, tmp_path, monkeypatch):
    """A decoder error on an existing file is raised, not swallowed."""
    patch_frames(monkeypatch, [solid_frame(0, 0.0, (1, 2, 3))], error_after=0)
    with pytest.raises(ValueError, match="simulated decoding failure"):
        extract_rgb_means(dummy_video, tmp_path / "rgb.csv")


def test_midstream_decoding_failure_keeps_completed_rows(
    dummy_video, tmp_path, monkeypatch
):
    """Frames completed before a failure are already in the CSV (documented
    streaming behaviour), and the iterator is still closed."""
    frames = [solid_frame(i, i * 0.04, (10, 20, 30)) for i in range(3)]
    fake = patch_frames(monkeypatch, frames, error_after=1)
    output = tmp_path / "rgb.csv"

    with pytest.raises(ValueError, match="simulated decoding failure"):
        extract_rgb_means(dummy_video, output)

    _fieldnames, rows = read_csv(output)
    assert len(rows) == 1  # only the frame completed before the failure
    assert fake.closed


def test_empty_decoding_raises(dummy_video, tmp_path, monkeypatch):
    """9. A stream yielding zero frames raises ValueError (header only)."""
    patch_frames(monkeypatch, [])
    output = tmp_path / "rgb.csv"

    with pytest.raises(ValueError, match="No frames"):
        extract_rgb_means(dummy_video, output)

    fieldnames, rows = read_csv(output)
    assert fieldnames == EXPECTED_COLUMNS
    assert rows == []


def test_cli_missing_video_returns_error(dummy_video, tmp_path, capsys):
    """main() reports a handled error (exit 1) instead of raising."""
    exit_code = main([str(tmp_path / "missing.mp4"), "-o", str(tmp_path / "rgb.csv")])
    assert exit_code == 1
    assert "error" in capsys.readouterr().err.lower()
    assert not (tmp_path / "rgb.csv").exists()
