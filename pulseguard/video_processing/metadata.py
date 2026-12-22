"""Video metadata inspection (PG-W01-M2-03).

:func:`inspect_video` reports structured metadata for one video file
using PyAV (FFmpeg), reusing the error handling conventions of
:mod:`pulseguard.video_processing.decoder`:

* missing / non-file paths raise :class:`FileNotFoundError`;
* files that cannot be opened, contain no video stream, or cannot be
  decoded raise :class:`ValueError` (a missing PyAV install raises
  :class:`ImportError`).

Metadata that a container simply does not carry is reported as ``None``
(distinct from a genuine zero), and nothing is invented: timestamps are
never derived from the frame index or a nominal frame rate, and the
duration is never assumed to be ``frame_count / fps`` -- it is read from
the container/stream when present and left as ``None`` otherwise.

Two groups of values are deliberately kept apart:

* *Container-declared* values: duration, nominal FPS
  (``average_rate``), header frame count, codec, dimensions.
* *Observed* values: a streaming pass over the decoded frames collects
  only their presentation-timestamp scalars (no pixel arrays are
  materialised, and the video is never held in memory). From those
  actual timestamps come the average FPS over the observed PTS span and
  the constant/variable frame-timing classification.

Usage as a library::

    from pathlib import Path
    from pulseguard.video_processing.metadata import inspect_video

    info = inspect_video(Path("Sample_Video/Original_Video/Video2.mp4"))
    print(info["duration_s"], info["nominal_fps"], info["frame_timing"])

Usage from the command line::

    python -m pulseguard.video_processing.metadata VIDEO
    python -m pulseguard.video_processing.metadata VIDEO --json
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from pulseguard.video_processing.decoder import _import_av

__all__ = ["inspect_video", "main"]

# Frame intervals whose spread is within this relative tolerance of the
# mean interval are treated as constant timing. Container timestamps are
# stored as integer counts of a time-base unit, so genuinely constant
# frame rates reproduce the interval to float-rounding precision; the
# 0.1% tolerance only absorbs that representation noise.
_CONSTANT_TIMING_REL_TOLERANCE = 1e-3


def inspect_video(path: Path) -> dict[str, Any]:
    """Inspect one video file and return structured metadata.

    Args:
        path: Path to the video file.

    Returns:
        A dictionary with the following keys (``None`` means "not
        available in this file", never an invented zero):

        ``filename`` (str)
            Base name of the file.
        ``status`` (str)
            ``"ok"`` when inspection succeeded.
        ``duration_s`` (float | None)
            Duration in seconds from the stream/container headers.
        ``width`` / ``height`` (int | None)
            Coded picture dimensions in pixels.
        ``resolution`` (str | None)
            ``"<width>x<height>"``, e.g. ``"3840x2160"``.
        ``nominal_fps`` (float | None)
            Container-declared average frame rate. This is *not* the
            observed frame timing (see ``average_fps``).
        ``average_fps`` (float | None)
            Average frame rate over the observed presentation-timestamp
            span, ``(frames_with_pts - 1) / (last_pts - first_pts)``.
            Only reported when every decoded frame carried a finite,
            strictly increasing PTS; otherwise ``None``.
        ``frame_count`` (int | None)
            Total frames: the container header value when present,
            otherwise the number of frames decoded during the PTS scan.
        ``frame_count_source`` (str | None)
            ``"container_header"`` or ``"decoded_stream"``.
        ``decoded_frame_count`` (int)
            Frames actually decoded during the PTS scan.
        ``codec`` (str | None)
            Video codec name, e.g. ``"h264"``.
        ``format`` (str | None)
            Container format name, e.g. ``"mov,mp4,m4a,3gp,3g2,mj2"``.
        ``frame_timing`` (str)
            ``"constant"``, ``"variable"``, or ``"unknown"`` when the
            timestamps do not allow a reliable classification.
        ``timing_classification`` (str)
            Alias of ``frame_timing``.
        ``is_constant_frame_rate`` / ``is_variable_frame_rate`` (bool | None)
            ``True``/``False`` when timing is classified, else ``None``.
        ``time_base`` (float | None)
            Stream PTS time base in seconds (top-level convenience form;
            the nested ``presentation_timestamps.time_base`` keeps the
            exact rational string form).
        ``presentation_timestamps`` (dict)
            Observed PTS information: ``available`` (bool), ``time_base``
            (str | None, e.g. ``"1/25"``), ``first_pts_s`` /
            ``last_pts_s`` (float | None, actual presentation timestamps
            in seconds -- not rebased), ``frames_with_pts`` (int),
            ``min_frame_interval_s`` / ``max_frame_interval_s`` /
            ``mean_frame_interval_s`` (float | None).

    Raises:
        FileNotFoundError: If ``path`` does not exist or is not a file.
        ImportError: If PyAV (``av``, the ``vision`` extra) is not
            installed.
        ValueError: If the file cannot be opened or contains no video
            stream. A stream whose headers carry no optional fields (or that
            yields no decodable frames) still returns its header fields,
            with the unavailable fields reported as ``None``/``"unknown"``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    # Honour a module-level ``av`` if one was injected (tests patch it);
    # otherwise import PyAV lazily via the decoder's checked helper.
    av_module = globals().get("av") or _import_av()

    try:
        container = av_module.open(str(path))
    except OSError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not open video file {path}: {exc}") from exc

    try:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {path}")
        stream = container.streams.video[0]
        codec_context = stream.codec_context

        # --- Container-declared header metadata (no decoding yet). ---
        width = _positive_int(getattr(codec_context, "width", None))
        height = _positive_int(getattr(codec_context, "height", None))
        codec = getattr(codec_context, "name", None) or None
        duration_s = _container_duration_s(stream, container)
        nominal_fps = _positive_rate(getattr(stream, "average_rate", None))
        header_frame_count = _positive_int(getattr(stream, "frames", None))

        # --- Observed PTS scan: stream frames, keep only scalars. ---
        scan = _scan_presentation_timestamps(container, stream, path)
        if width is None:
            width = scan["first_frame_width"]
        if height is None:
            height = scan["first_frame_height"]

        if header_frame_count is not None:
            frame_count: int | None = header_frame_count
            frame_count_source: str | None = "container_header"
        elif scan["decoded_frame_count"] > 0:
            frame_count = scan["decoded_frame_count"]
            frame_count_source = "decoded_stream"
        else:  # neither header nor decoded count: unavailable, not invented
            frame_count = None
            frame_count_source = None

        container_format = getattr(getattr(container, "format", None), "name", None)
        frame_timing = scan["frame_timing"]
        stream_time_base = getattr(stream, "time_base", None)
        try:
            time_base_s = float(stream_time_base) if stream_time_base else None
        except (TypeError, ValueError, ZeroDivisionError):
            time_base_s = None
        if time_base_s is not None and not (math.isfinite(time_base_s) and time_base_s > 0):
            time_base_s = None
        return {
            "filename": path.name,
            "status": "ok",
            "duration_s": duration_s,
            "width": width,
            "height": height,
            "resolution": f"{width}x{height}" if width and height else None,
            "nominal_fps": nominal_fps,
            "average_fps": scan["average_fps"],
            "frame_count": frame_count,
            "frame_count_source": frame_count_source,
            "decoded_frame_count": scan["decoded_frame_count"],
            "codec": codec,
            "format": container_format or None,
            "frame_timing": frame_timing,
            "timing_classification": frame_timing,
            "is_constant_frame_rate": (
                True if frame_timing == "constant"
                else False if frame_timing == "variable" else None
            ),
            "is_variable_frame_rate": (
                True if frame_timing == "variable"
                else False if frame_timing == "constant" else None
            ),
            "time_base": time_base_s,
            "presentation_timestamps": scan["presentation_timestamps"],
        }
    finally:
        container.close()


def _scan_presentation_timestamps(container, stream, path: Path) -> dict[str, Any]:
    """Decode ``stream`` once, collecting presentation-timestamp scalars.

    Frame images are never converted to arrays; each decoded frame
    object is discarded after its ``pts``/``time_base`` are read, so
    memory use does not grow with the video length.

    Returns:
        Internal scan summary with the keys consumed by
        :func:`inspect_video` (including first-frame dimensions used as
        a fallback when the codec context does not report them).
    """
    decoded_count = 0
    frames_with_pts = 0
    first_pts_s: float | None = None
    last_pts_s: float | None = None
    previous_pts_s: float | None = None
    min_interval_s: float | None = None
    max_interval_s: float | None = None
    strictly_increasing = True
    stream_time_base = getattr(stream, "time_base", None)
    first_frame_width: int | None = None
    first_frame_height: int | None = None

    try:
        decoded_frames = container.decode(stream)
        for frame in decoded_frames:
            if decoded_count == 0:
                first_frame_width = _positive_int(getattr(frame, "width", None))
                first_frame_height = _positive_int(getattr(frame, "height", None))
            decoded_count += 1

            pts = getattr(frame, "pts", None)
            time_base = getattr(frame, "time_base", None)
            if pts is None or time_base is None:
                continue
            timestamp_s = float(pts * time_base)
            if not math.isfinite(timestamp_s):
                continue
            frames_with_pts += 1
            if first_pts_s is None:
                first_pts_s = timestamp_s
            if previous_pts_s is not None:
                interval_s = timestamp_s - previous_pts_s
                if interval_s <= 0:
                    strictly_increasing = False
                else:
                    min_interval_s = (
                        interval_s
                        if min_interval_s is None
                        else min(min_interval_s, interval_s)
                    )
                    max_interval_s = (
                        interval_s
                        if max_interval_s is None
                        else max(max_interval_s, interval_s)
                    )
            previous_pts_s = timestamp_s
            last_pts_s = timestamp_s
    except Exception as exc:
        raise ValueError(f"Failed to decode video stream in {path}: {exc}") from exc

    complete_pts = (
        decoded_count > 0
        and frames_with_pts == decoded_count
        and strictly_increasing
    )
    mean_interval_s: float | None = None
    average_fps: float | None = None
    if (
        complete_pts
        and frames_with_pts >= 2
        and first_pts_s is not None
        and last_pts_s is not None
        and last_pts_s > first_pts_s
    ):
        mean_interval_s = (last_pts_s - first_pts_s) / (frames_with_pts - 1)
        average_fps = 1.0 / mean_interval_s

    frame_timing = _classify_frame_timing(
        complete_pts=complete_pts,
        frames_with_pts=frames_with_pts,
        min_interval_s=min_interval_s,
        max_interval_s=max_interval_s,
        mean_interval_s=mean_interval_s,
    )

    return {
        "decoded_frame_count": decoded_count,
        "first_frame_width": first_frame_width,
        "first_frame_height": first_frame_height,
        "average_fps": average_fps,
        "frame_timing": frame_timing,
        "presentation_timestamps": {
            "available": frames_with_pts > 0,
            "time_base": str(stream_time_base) if stream_time_base else None,
            "first_pts_s": first_pts_s,
            "last_pts_s": last_pts_s,
            "frames_with_pts": frames_with_pts,
            "min_frame_interval_s": min_interval_s,
            "max_frame_interval_s": max_interval_s,
            "mean_frame_interval_s": mean_interval_s,
        },
    }


def _classify_frame_timing(
    *,
    complete_pts: bool,
    frames_with_pts: int,
    min_interval_s: float | None,
    max_interval_s: float | None,
    mean_interval_s: float | None,
) -> str:
    """Classify frame timing as ``"constant"``, ``"variable"`` or ``"unknown"``.

    Classification needs a complete, strictly increasing PTS sequence
    with at least two intervals (three frames); anything less is
    honestly reported as ``"unknown"`` rather than guessed.
    """
    if (
        not complete_pts
        or frames_with_pts < 3
        or min_interval_s is None
        or max_interval_s is None
        or mean_interval_s is None
    ):
        return "unknown"
    spread_s = max_interval_s - min_interval_s
    tolerance_s = max(1e-6, _CONSTANT_TIMING_REL_TOLERANCE * mean_interval_s)
    return "constant" if spread_s <= tolerance_s else "variable"


def _container_duration_s(stream, container) -> float | None:
    """Return the container-declared stream duration in seconds, or ``None``.

    Prefers ``stream.duration * stream.time_base``; falls back to the
    container duration (microseconds, per FFmpeg's AV_TIME_BASE). The
    duration is never derived from frame count and FPS.
    """
    stream_duration = getattr(stream, "duration", None)
    stream_time_base = getattr(stream, "time_base", None)
    if stream_duration is not None and stream_time_base is not None:
        duration_s = float(stream_duration * stream_time_base)
        if math.isfinite(duration_s) and duration_s >= 0:
            return duration_s

    container_duration = getattr(container, "duration", None)
    if container_duration is not None:
        duration_s = float(container_duration) / 1_000_000
        if math.isfinite(duration_s) and duration_s >= 0:
            return duration_s
    return None


def _positive_rate(rate: object) -> float | None:
    """Convert a PyAV rational rate to a positive float FPS, or ``None``."""
    if rate is None:
        return None
    try:
        value = float(rate)  # Fraction / AVRational -> float
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _positive_int(value: object) -> int | None:
    """Return ``value`` as a positive ``int``, or ``None`` if unavailable."""
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _print_info(info: dict[str, Any]) -> None:
    """Print metadata as ``key: value`` lines, flattening nested dicts."""
    for key, value in info.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                print(f"{key}.{sub_key}: {sub_value}")
        else:
            print(f"{key}: {value}")


def _main(argv: list[str] | None = None) -> int:
    """Command-line interface for :func:`inspect_video`.

    Usage:
        python -m pulseguard.video_processing.metadata VIDEO [--json]

    Returns:
        Exit code ``0`` on success, ``1`` on a handled error (missing
        or corrupt video, missing PyAV).
    """
    parser = argparse.ArgumentParser(
        description="Print structured metadata for a video file."
    )
    parser.add_argument("path", type=Path, help="Path to the video file")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the metadata as JSON instead of key: value lines",
    )
    args = parser.parse_args(argv)

    try:
        info = inspect_video(args.path)
    except (FileNotFoundError, ImportError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(info, indent=2))
    else:
        _print_info(info)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m pulseguard.video_processing.metadata``.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Exit code from :func:`_main`.
    """
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
