"""Timestamp-aware sequential video decoding.

Decoding uses PyAV (FFmpeg bindings, the ``av`` package in the ``vision``
extra in ``pyproject.toml``). Frames are decoded one at a time and yielded
as :class:`~pulseguard.contracts.VideoFrame` objects; the whole video is
never loaded into memory.

Timestamp policy
----------------
Each frame's timestamp is its actual presentation timestamp: the frame's
``pts`` scaled by its ``time_base``, converted to seconds. Timestamps are
preserved as stored in the container (they are *not* rebased to start at
zero).

If a frame has no ``pts`` or no ``time_base``, decoding raises
``ValueError`` rather than inventing a timestamp from the frame index or
the container's nominal frame rate. The same applies to timestamps that
are not finite or not strictly increasing: they would violate the
``RGBTimeSeries`` contract downstream, so they are reported here instead
of being silently repaired, dropped, or fabricated.

PyAV is a hard dependency of this module. If it is not installed, calling
:meth:`decode_frames` raises ``ImportError`` with installation
instructions. There is deliberately no OpenCV fallback: OpenCV does not
expose the original presentation timestamps, so it could not honour the
policy above.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from pulseguard.contracts import VideoFrame

__all__ = ["decode_frames"]


def _import_av() -> object:
    """Import PyAV, raising a clear ``ImportError`` if it is unavailable."""
    try:
        import av
    except ImportError as exc:
        raise ImportError(
            "PyAV is required to decode video with presentation timestamps, "
            "but it is not installed. Install it with `pip install av` "
            "(or `pip install -e .[vision]` from the project root). "
            "No OpenCV fallback is provided because OpenCV cannot return "
            "the original presentation timestamps."
        ) from exc
    return av


def decode_frames(path: Path) -> Iterator[VideoFrame]:
    """Decode a video sequentially, yielding RGB frames with PTS timestamps.

    Args:
        path: Path to the video file.

    Yields:
        :class:`~pulseguard.contracts.VideoFrame` objects in presentation
        order. ``frame_index`` is the 0-based decode/presentation order
        position, ``timestamp_s`` is the frame's actual presentation
        timestamp in seconds (``pts * time_base``, not rebased to zero),
        and ``rgb`` is an ``HxWx3`` ``uint8`` array in RGB channel order.

    Raises:
        FileNotFoundError: If ``path`` does not exist or is not a file.
        ImportError: If PyAV (``av``) is not installed.
        ValueError: If the file cannot be opened, contains no video
            stream, fails to decode, or yields a frame whose timestamp is
            missing, non-finite, or not strictly increasing.

    Note:
        The file is checked eagerly, but opening and decoding happen
        lazily as the returned iterator is consumed. The underlying
        decoder resources are released when the iterator is exhausted,
        closed, or garbage-collected.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    _import_av()  # Fail fast with a clear error; re-imported in the generator.

    return _decode_frames(path)


def _decode_frames(path: Path) -> Iterator[VideoFrame]:
    """Generator backing :func:`decode_frames`; owns the PyAV container."""
    import av  # Verified importable by decode_frames().

    try:
        container = av.open(str(path))
    except OSError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not open video file {path}: {exc}") from exc

    try:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {path}")
        stream = container.streams.video[0]

        previous_timestamp_s: float | None = None
        for frame_index, frame in enumerate(container.decode(stream)):
            timestamp_s = _presentation_timestamp_s(
                frame=frame, frame_index=frame_index, path=path
            )
            if previous_timestamp_s is not None and timestamp_s <= previous_timestamp_s:
                raise ValueError(
                    f"Non-increasing presentation timestamp at frame "
                    f"{frame_index} in {path}: {timestamp_s} "
                    f"<= {previous_timestamp_s}"
                )
            previous_timestamp_s = timestamp_s

            try:
                rgb = frame.to_ndarray(format="rgb24")
            except Exception as exc:
                raise ValueError(
                    f"Failed to convert frame {frame_index} of {path} "
                    f"to an RGB array: {exc}"
                ) from exc
            if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
                raise ValueError(
                    f"Unexpected RGB array for frame {frame_index} of {path}: "
                    f"shape={rgb.shape}, dtype={rgb.dtype} "
                    f"(expected HxWx3 uint8)"
                )

            yield VideoFrame(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                rgb=rgb,
            )
    except (ValueError, FileNotFoundError, ImportError):
        raise
    except Exception as exc:
        raise ValueError(f"Failed to decode video {path}: {exc}") from exc
    finally:
        container.close()


def _presentation_timestamp_s(frame: object, frame_index: int, path: Path) -> float:
    """Return a decoded frame's presentation timestamp in seconds.

    Computes ``frame.pts * frame.time_base``. Raises ``ValueError`` if
    either component is missing or the result is not finite; timestamps
    are never fabricated from the frame index or nominal frame rate.
    """
    pts = frame.pts  # type: ignore[attr-defined]
    time_base = frame.time_base  # type: ignore[attr-defined]
    if pts is None or time_base is None:
        raise ValueError(
            f"Frame {frame_index} of {path} has no presentation timestamp "
            f"(pts={pts}, time_base={time_base}); refusing to fabricate one"
        )
    # pts is an int and time_base is a Fraction, so this stays exact
    # until the final conversion to float seconds.
    timestamp_s = float(pts * time_base)
    if not np.isfinite(timestamp_s):
        raise ValueError(
            f"Frame {frame_index} of {path} has a non-finite "
            f"presentation timestamp: {timestamp_s}"
        )
    return timestamp_s
