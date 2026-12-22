"""Stable facial ROIs, pixel masks, and regional RGB extraction.

The three ROIs are polygons built from well-spaced MediaPipe Face Mesh landmark
indices. Each polygon is shrunk slightly toward its center so the mask stays on
skin and away from hair, eyebrows, eyes, nose, and lips.

"left_cheek" is the left side of the image (the subject's right cheek) and
"right_cheek" is the right side of the image (the subject's left cheek).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from pulseguard.contracts import RGBTimeSeries, ROI_NAMES, VideoFrame

if TYPE_CHECKING:
    from .landmarks import FaceLandmarks
    from .tracker import FaceTracker

# Canonical 478-point MediaPipe Face Mesh indices, ordered around each region.
ROI_LANDMARK_INDICES: dict[str, tuple[int, ...]] = {
    # hairline (67, 109, 10, 338, 297) down to the eyebrows (336, 107, 66, 105)
    "forehead": (67, 109, 10, 338, 297, 336, 107, 66, 105),
    # under-eye (33, 145), nose wing (98), mouth corner (61), outer cheek (162, 234, 93)
    "left_cheek": (162, 234, 93, 61, 98, 145, 33),
    # mirror of the left cheek: under-eye (263, 374), nose wing (327), mouth corner (291)
    "right_cheek": (389, 454, 323, 291, 327, 374, 263),
}
DEFAULT_SHRINK = 0.15  # move polygon vertices 15% toward the polygon center


@dataclass(frozen=True)
class ROIRegion:
    """One anatomical ROI: its pixel polygon and boolean pixel mask."""

    name: str
    polygon: np.ndarray  # (K, 2) int32 pixel coordinates
    mask: np.ndarray  # (height, width) bool

    def mean_rgb(self, rgb: np.ndarray) -> np.ndarray | None:
        """Mean RGB of the masked pixels, or ``None`` when the mask is empty."""
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[:2] != self.mask.shape:
            raise ValueError("rgb must have shape (height, width, 3) matching the ROI mask")
        if not np.any(self.mask):
            return None
        return np.clip(arr[self.mask].astype(np.float64).mean(axis=0), 0.0, 255.0)


def create_roi_mask(polygon: np.ndarray, height: int, width: int) -> np.ndarray:
    """Rasterize a polygon of ``(x, y)`` points into a boolean ``(height, width)`` mask."""
    if height <= 0 or width <= 0:
        raise ValueError("Image height and width must be positive")
    pts = np.asarray(polygon)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError("polygon must be an array of at least three (x, y) points")
    pixels = np.ascontiguousarray(np.rint(pts).astype(np.int32))
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [pixels], 1)
    return mask.astype(bool)


def build_rois(
    landmarks: FaceLandmarks,
    width: int,
    height: int,
    *,
    shrink: float = DEFAULT_SHRINK,
    roi_indices: Mapping[str, tuple[int, ...]] = ROI_LANDMARK_INDICES,
) -> dict[str, ROIRegion]:
    """Build a shrunken polygon and boolean mask for each ROI from landmarks."""
    if not 0.0 <= shrink < 1.0:
        raise ValueError("shrink must be in [0, 1)")
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive")

    xy = landmarks.pixel_points(width, height)
    rois: dict[str, ROIRegion] = {}
    for name, indices in roi_indices.items():
        if not indices or max(indices) >= len(xy) or min(indices) < 0:
            raise ValueError(f"ROI {name!r} references unavailable landmark indices")
        points = xy[list(indices)].astype(np.float64)
        center = points.mean(axis=0)
        shrunken = center + (1.0 - shrink) * (points - center)
        polygon = np.rint(shrunken).astype(np.int32)
        rois[name] = ROIRegion(name=name, polygon=polygon, mask=create_roi_mask(polygon, height, width))
    return rois


def extract_rgb(
    frames: Iterable[VideoFrame],
    *,
    model_path: Path | str | None = None,
    num_faces: int = 1,
    shrink: float = DEFAULT_SHRINK,
    tracker: FaceTracker | None = None,
    **detector_kwargs: Any,
) -> RGBTimeSeries:
    """Extract mean RGB per ROI from a stream of frames.

    The result follows the shared ``RGBTimeSeries`` contract. When no face is
    detected (or an ROI mask is empty), that sample is marked invalid in
    ``valid_mask``; its RGB row is zero only as placeholder and must be ignored.
    """
    from .tracker import FaceTracker as _FaceTracker

    timestamps: list[float] = []
    values: list[np.ndarray] = []
    validity: list[np.ndarray] = []
    owns_tracker = tracker is None
    active_tracker = tracker if tracker is not None else _FaceTracker(
        model_path, num_faces=num_faces, **detector_kwargs
    )

    context = active_tracker if owns_tracker else nullcontext(active_tracker)
    with context:
        for frame in frames:
            height, width = frame.rgb.shape[:2]
            face = active_tracker.track(frame)
            rois = build_rois(face, width, height, shrink=shrink) if face is not None else {}

            row = np.zeros((len(ROI_NAMES), 3), dtype=np.float64)
            valid = np.zeros(len(ROI_NAMES), dtype=bool)
            for i, name in enumerate(ROI_NAMES):
                region = rois.get(name)
                mean = region.mean_rgb(frame.rgb) if region is not None else None
                if mean is not None:
                    row[i] = mean
                    valid[i] = True

            timestamps.append(float(frame.timestamp_s))
            values.append(row)
            validity.append(valid)

    if not timestamps:
        raise ValueError("frames must not be empty")
    return RGBTimeSeries(
        timestamps_s=np.asarray(timestamps, dtype=np.float64),
        rgb=np.asarray(values, dtype=np.float64),
        valid_mask=np.asarray(validity, dtype=bool),
    )
