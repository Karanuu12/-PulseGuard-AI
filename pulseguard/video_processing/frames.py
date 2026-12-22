"""Public frame-extraction generator for sequential video decoding.

This is the entry point required by PG-W01-M2-01. It deliberately
contains no decoding logic of its own: all FFmpeg/PyAV work (including
presentation-timestamp extraction and resource management) lives in
:mod:`pulseguard.video_processing.decoder`, and this module simply
re-exports that behaviour under a descriptive name for downstream
consumers such as RGB extraction.

Usage::

    from pulseguard.video_processing.frames import iter_video_frames

    for frame in iter_video_frames(path):
        ...  # frame.frame_index, frame.timestamp_s, frame.rgb

Frames are produced lazily, one at a time, so an entire video is never
loaded into memory.
"""

from collections.abc import Iterator
from pathlib import Path

from pulseguard.contracts import VideoFrame
from pulseguard.video_processing.decoder import decode_frames

__all__ = ["iter_video_frames"]


def iter_video_frames(path: Path) -> Iterator[VideoFrame]:
    """Yield video frames sequentially with their actual timestamps.

    Args:
        path: Path to the video file.

    Returns:
        An iterator of :class:`~pulseguard.contracts.VideoFrame` objects
        in presentation order. Each frame preserves its original
        ``frame_index`` (0-based) and ``timestamp_s`` (actual
        presentation timestamp in seconds, as decoded by
        :func:`~pulseguard.video_processing.decoder.decode_frames`),
        and carries its image as an ``HxWx3`` ``uint8`` array in RGB
        channel order.

        The iterator is lazy and streaming: frames are decoded one at a
        time as they are requested. Closing the returned iterator (or
        exhausting it) releases the underlying decoder resources.

    Raises:
        FileNotFoundError: If ``path`` does not exist or is not a file.
            Raised immediately, before any iteration.
        ImportError: If PyAV (``av``) is not installed.
        ValueError: If the file cannot be opened, contains no video
            stream, fails to decode, or yields a frame whose timestamp
            is missing, non-finite, or not strictly increasing. Raised
            during iteration, with the path and reason in the message.
    """
    return decode_frames(Path(path))


def _main(argv: list[str] | None = None) -> int:
    """Small executable demonstration: stream and describe the first frames.

    Usage:
        python -m pulseguard.video_processing.frames VIDEO [--max-frames N]
    """
    import argparse
    import itertools
    import sys

    parser = argparse.ArgumentParser(
        description="Stream the first frames of a video (index, timestamp, RGB shape)."
    )
    parser.add_argument("path", type=Path, help="Path to the video file")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=5,
        help="How many frames to show (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    try:
        frames = iter_video_frames(args.path)
        for frame in itertools.islice(frames, args.max_frames):
            mean_rgb = frame.rgb.mean(axis=(0, 1))
            print(
                f"frame {frame.frame_index}: "
                f"timestamp_s={frame.timestamp_s:.6f}, "
                f"rgb shape={frame.rgb.shape}, dtype={frame.rgb.dtype}, "
                f"mean RGB=({mean_rgb[0]:.1f}, {mean_rgb[1]:.1f}, {mean_rgb[2]:.1f})"
            )
        frames.close()
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
