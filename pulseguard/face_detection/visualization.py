"""Draw facial landmarks and ROI overlays on RGB images.

All public functions take and return RGB NumPy arrays (height, width, 3).
Internally we convert to BGR when calling MediaPipe Tasks ``drawing_utils``,
which expects BGR images, and convert back before returning.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from mediapipe.tasks.python.components.containers import landmark as landmark_module
from mediapipe.tasks.python.vision import FaceLandmarksConnections, drawing_utils

from pulseguard.contracts import VideoFrame
from .landmarks import DEFAULT_MODEL_PATH, FaceLandmarkDetector, FaceLandmarks
from .roi import DEFAULT_SHRINK, ROIRegion, build_rois

ROI_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "forehead": (80, 220, 120),
    "left_cheek": (90, 160, 255),
    "right_cheek": (255, 120, 110),
}


def _to_normalized_landmarks(landmarks: FaceLandmarks | np.ndarray) -> list[landmark_module.NormalizedLandmark]:
    arr = landmarks.normalized if isinstance(landmarks, FaceLandmarks) else np.asarray(landmarks)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("landmarks must have shape (N, 3) or be a FaceLandmarks instance")
    z_values = arr[:, 2] if arr.shape[1] >= 3 else np.zeros(len(arr))
    return [
        landmark_module.NormalizedLandmark(x=float(x), y=float(y), z=float(z))
        for (x, y), z in zip(arr[:, :2], z_values)
    ]


def draw_landmarks(
    rgb: np.ndarray,
    landmarks: FaceLandmarks | np.ndarray,
    *,
    connections: bool = True,
    circle_radius: int = 2,
    connection_thickness: int = 1,
) -> np.ndarray:
    """Return a copy of ``rgb`` with landmark dots and optional mesh lines drawn."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("rgb must have shape (height, width, 3)")
    bgr = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR)
    norm_landmarks = _to_normalized_landmarks(landmarks)

    drawing_utils.draw_landmarks(
        bgr,
        norm_landmarks,
        connections=FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION if connections else None,
        landmark_drawing_spec=drawing_utils.DrawingSpec(color=(255, 0, 0), thickness=1, circle_radius=circle_radius),
        connection_drawing_spec=(
            drawing_utils.DrawingSpec(color=(200, 200, 200), thickness=connection_thickness)
            if connections
            else None
        ),
    )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def draw_rois(
    rgb: np.ndarray,
    rois: Mapping[str, ROIRegion],
    *,
    alpha: float = 0.25,
    thickness: int = 2,
    labels: bool = True,
) -> np.ndarray:
    """Return a copy of ``rgb`` with translucent, outlined and labeled ROI masks."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("rgb must have shape (height, width, 3)")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")

    overlay = arr.copy()
    for name, region in rois.items():
        color = ROI_COLORS_RGB.get(name, (255, 255, 0))
        cv2.fillPoly(overlay, [np.ascontiguousarray(region.polygon)], color)

    out = cv2.addWeighted(overlay, alpha, arr, 1.0 - alpha, 0)
    for name, region in rois.items():
        color = ROI_COLORS_RGB.get(name, (255, 255, 0))
        cv2.polylines(out, [np.ascontiguousarray(region.polygon)], True, color, thickness)
        if labels:
            x, y = region.polygon[:, 0].min(), region.polygon[:, 1].min()
            cv2.putText(out, name, (int(x), max(12, int(y) - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, name, (int(x), max(12, int(y) - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, color, 1, cv2.LINE_AA)
    return out


def draw_preview(
    rgb: np.ndarray,
    landmarks: FaceLandmarks,
    *,
    shrink: float = DEFAULT_SHRINK,
    connections: bool = True,
    alpha: float = 0.25,
) -> np.ndarray:
    """Combine landmarks and ROI overlays into one annotated preview image."""
    height, width = np.asarray(rgb).shape[:2]
    rois = build_rois(landmarks, width, height, shrink=shrink)
    annotated = draw_landmarks(rgb, landmarks, connections=connections)
    return draw_rois(annotated, rois, alpha=alpha)


def annotate_image(
    image_path: Path | str,
    output_path: Path | str,
    model_path: Path | str | None = None,
) -> Path:
    """Detect the face in ``image_path`` and save an annotated preview to ``output_path``."""
    source = Path(image_path)
    bgr = cv2.imread(str(source))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {source}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    frame = VideoFrame(frame_index=0, timestamp_s=0.0, rgb=rgb)
    with FaceLandmarkDetector(model_path or DEFAULT_MODEL_PATH, num_faces=1) as detector:
        faces = detector.detect(frame)
    if not faces:
        raise ValueError(f"No face detected in {source}")

    preview = draw_preview(rgb, faces[0])
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write annotated image: {destination}")
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw face landmarks and ROIs on an image.")
    parser.add_argument("--image", required=True, type=Path, help="Input image path")
    parser.add_argument("--output", required=True, type=Path, help="Annotated output image path")
    parser.add_argument("--model", type=Path, default=None, help="Path to face_landmarker.task")
    args: Any = parser.parse_args(argv)
    saved = annotate_image(args.image, args.output, args.model)
    print(f"Saved annotated preview to {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
