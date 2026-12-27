"""Landmark coordinate conversion and drawing (Member 3).

This module deliberately does not import MediaPipe: it works with plain
``(N, 2)`` NumPy arrays, so it can be tested without a model or webcam.
OpenCV is imported lazily, only when drawing.
"""

import numpy as np


def normalized_to_pixels(
    points: np.ndarray | list[tuple[float, float]] | None,
    width: int,
    height: int,
) -> np.ndarray:
    """Convert normalized ``(x, y)`` points to integer pixel coordinates.

    ``x`` is scaled by ``width`` and ``y`` by ``height``. Results are
    clipped to valid pixel indices ``[0, width - 1]`` / ``[0, height - 1]``
    so partially out-of-frame faces are safe to draw. Empty input returns
    an empty ``(0, 2)`` array.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    if points is None:
        return np.empty((0, 2), dtype=int)
    values = np.asarray(points, dtype=float)
    if values.size == 0:
        return np.empty((0, 2), dtype=int)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")
    if not np.all(np.isfinite(values)):
        raise ValueError("points must contain only finite values")

    pixels = np.rint(values * np.array([width, height], dtype=float)).astype(int)
    return np.clip(pixels, [0, 0], [width - 1, height - 1])


def draw_landmarks(
    frame: np.ndarray,
    pixels: np.ndarray | list[tuple[int, int]] | None,
    *,
    color: tuple[int, int, int] = (0, 255, 0),
    radius: int = 2,
) -> np.ndarray:
    """Return a copy of ``frame`` with a dot at each pixel point.

    The original frame is never modified. ``pixels`` may be ``None`` or
    empty (no face), in which case an unchanged copy is returned. The
    ``color`` is interpreted in the frame's own channel order; green
    ``(0, 255, 0)`` reads the same in RGB and BGR.
    """
    if not isinstance(frame, np.ndarray) or frame.ndim != 3:
        raise ValueError("frame must be an HxWx3 NumPy array")

    annotated = frame.copy()
    if pixels is None:
        return annotated
    points = np.asarray(pixels)
    if points.size == 0:
        return annotated
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("pixels must have shape (N, 2)")

    import cv2

    for x, y in points:
        cv2.circle(annotated, (int(x), int(y)), int(radius), color, -1)
    return annotated
