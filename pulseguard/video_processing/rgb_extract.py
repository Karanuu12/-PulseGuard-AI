"""Timestamped whole-frame RGB extraction (PG-W01-M2-02).

Frames are reused from the sequential generator in
:mod:`pulseguard.video_processing.frames`; this module does **not**
decode video itself. The decoder already supplies each frame's image as
an ``HxWx3`` ``uint8`` array in RGB channel order (see
:attr:`pulseguard.contracts.VideoFrame.rgb`), so no RGB->RGB conversion
is performed here.

For every frame, processed one at a time, the average intensity of each
channel is calculated with NumPy over the whole frame:

* ``r_mean`` -- mean of channel 0 (Red)
* ``g_mean`` -- mean of channel 1 (Green)
* ``b_mean`` -- mean of channel 2 (Blue)

The frame's actual presentation timestamp (``timestamp_s``, seconds) is
preserved unchanged and written as the ``timestamp`` column. Results are
streamed to a CSV file with exactly the columns
``timestamp,r_mean,g_mean,b_mean``; frames are never retained in memory,
so videos of any length can be processed.

Usage as a library::

    from pathlib import Path
    from pulseguard.video_processing.rgb_extract import extract_rgb_means

    frames_written = extract_rgb_means(
        Path("Sample_Video/Original_Video/Video2.mp4"),
        Path("experiments/rgb_sample.csv"),
    )

Usage from the command line::

    python -m pulseguard.video_processing.rgb_extract VIDEO
    python -m pulseguard.video_processing.rgb_extract VIDEO -o out.csv
    python -m pulseguard.video_processing.rgb_extract VIDEO --max-frames 50

Without ``-o``/``--output``, the default output path is
``experiments/rgb_sample.csv``.

Future facial ROI integration: :func:`calculate_frame_mean_rgb` takes any
``HxWx3`` RGB array, so a cropped/tagged facial ROI array can later be
passed instead of the whole frame without changing the CSV layer. An ROI
module will still need to supply :class:`~pulseguard.contracts.VideoFrame`
objects (or crop ``frame.rgb`` before calling), preserving timestamps.
"""

import argparse
import csv
import itertools
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from pulseguard.contracts import VideoFrame
from pulseguard.video_processing.frames import iter_video_frames

__all__ = [
    "DEFAULT_OUTPUT_PATH",
    "calculate_frame_mean_rgb",
    "extract_rgb_means",
    "iter_rgb_samples",
    "main",
]

DEFAULT_OUTPUT_PATH = Path("experiments/rgb_sample.csv")

CSV_COLUMNS = ("timestamp", "r_mean", "g_mean", "b_mean")


def calculate_frame_mean_rgb(rgb: np.ndarray) -> tuple[float, float, float]:
    """Calculate the per-channel mean intensity of an RGB array with NumPy.

    Args:
        rgb: Array of shape ``(height, width, 3)`` in RGB channel order,
            as supplied by the decoder via ``VideoFrame.rgb``. It must be
            non-empty. A cropped facial ROI with the same shape can be
            passed here in future instead of the whole frame.

    Returns:
        ``(r_mean, g_mean, b_mean)`` as plain Python floats, each the
        arithmetic mean (over all pixels) of channel 0/1/2 respectively.

    Raises:
        ValueError: If ``rgb`` is not a non-empty ``HxWx3`` array.
    """
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"Expected an HxWx3 RGB array, got shape {rgb.shape}")
    if rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError(f"Cannot average an empty RGB array with shape {rgb.shape}")

    means = np.mean(rgb, axis=(0, 1))
    return float(means[0]), float(means[1]), float(means[2])


def iter_rgb_samples(
    frames: Iterable[VideoFrame],
) -> Iterator[tuple[float, float, float, float]]:
    """Yield ``(timestamp_s, r_mean, g_mean, b_mean)`` for each frame, lazily.

    Args:
        frames: Frames in presentation order, e.g. from
            :func:`pulseguard.video_processing.frames.iter_video_frames`.
            Each frame's actual ``timestamp_s`` is preserved unchanged;
            timestamps are never derived from the frame index or frame
            rate.

    Yields:
        One ``(timestamp, r_mean, g_mean, b_mean)`` tuple per frame.
        Only the four scalars are yielded, so the frame image itself can
        be released as soon as the next frame is requested.

    Raises:
        ValueError: If a frame's timestamp is not finite, or its RGB
            array is not a non-empty ``HxWx3`` array.
    """
    for frame in frames:
        timestamp_s = float(frame.timestamp_s)
        if not np.isfinite(timestamp_s):
            raise ValueError(
                f"Frame {frame.frame_index} has a non-finite timestamp: {timestamp_s}"
            )
        r_mean, g_mean, b_mean = calculate_frame_mean_rgb(frame.rgb)
        yield timestamp_s, r_mean, g_mean, b_mean


def extract_rgb_means(
    video_path: Path | str,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    *,
    max_frames: int | None = None,
) -> int:
    """Extract whole-frame RGB means from a video and write them to CSV.

    Frames are streamed one at a time from
    :func:`pulseguard.video_processing.frames.iter_video_frames` and each
    row is written immediately; no frames are retained in memory.

    Args:
        video_path: Path to the input video file.
        output_path: Path of the CSV file to create/overwrite. Parent
            directories are created if needed. Defaults to
            ``experiments/rgb_sample.csv``.
        max_frames: Optional limit on the number of frames to process
            (useful for quick samples/demos). ``None`` processes the
            whole video.

    Returns:
        The number of frames successfully processed (rows written,
        excluding the header).

    Raises:
        FileNotFoundError: If ``video_path`` does not exist or is not a
            file. Raised before the output file is touched.
        ImportError: If PyAV (``av``, the ``vision`` extra) is not
            installed.
        ValueError: If ``max_frames`` is not positive, if the file
            cannot be opened/decoded, has no video stream, yields no
            frames, or yields a frame with a missing/non-finite
            timestamp or an invalid RGB array. If decoding fails
            part-way through, rows already written remain in the output
            file and the exception propagates.
        OSError: If the output file cannot be created/written.
    """
    video_path = Path(video_path)
    output_path = Path(output_path)
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive or None, got {max_frames}")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Raises FileNotFoundError immediately for a missing file (checked
    # again by the decoder) and ImportError if PyAV is unavailable.
    raw_frames = iter_video_frames(video_path)
    frames: Iterator[VideoFrame] = (
        itertools.islice(raw_frames, max_frames) if max_frames is not None else raw_frames
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    try:
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file, lineterminator="\n")
            writer.writerow(CSV_COLUMNS)
            for timestamp_s, r_mean, g_mean, b_mean in iter_rgb_samples(frames):
                writer.writerow(
                    (
                        f"{timestamp_s:.6f}",
                        f"{r_mean:.6f}",
                        f"{g_mean:.6f}",
                        f"{b_mean:.6f}",
                    )
                )
                count += 1
    finally:
        # Release decoder resources even when max_frames stopped early
        # or decoding failed part-way through. Close the underlying
        # frame iterator directly (islice itself has no close()).
        close = getattr(raw_frames, "close", None)
        if callable(close):
            close()

    if count == 0:
        raise ValueError(f"No frames could be decoded from video: {video_path}")
    return count


def _main(argv: list[str] | None = None) -> int:
    """Command-line interface for :func:`extract_rgb_means`.

    Usage:
        python -m pulseguard.video_processing.rgb_extract VIDEO
            [-o OUTPUT] [--max-frames N]

    Returns:
        Exit code ``0`` on success, ``1`` on a handled error (missing or
        invalid video, missing PyAV, unwritable output).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Extract timestamped whole-frame RGB channel means from a video "
            "into a CSV file (timestamp, r_mean, g_mean, b_mean)."
        )
    )
    parser.add_argument("video", type=Path, help="Path to the input video file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Process at most N frames instead of the whole video",
    )
    args = parser.parse_args(argv)

    try:
        count = extract_rgb_means(
            args.video, args.output, max_frames=args.max_frames
        )
    except (FileNotFoundError, ImportError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Processed {count} frames. Output written to {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m pulseguard.video_processing.rgb_extract``.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Exit code from :func:`_main`.
    """
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
