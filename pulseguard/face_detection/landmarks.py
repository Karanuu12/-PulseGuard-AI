"""Face detection and landmark extraction with the MediaPipe Tasks API.

This is the lowest vision layer: it takes one ``VideoFrame`` and returns the
478 3D face-mesh landmarks for every detected face as a NumPy array. Choosing
one face to follow lives in ``tracker.py``; turning landmarks into ROI masks
lives in ``roi.py``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from pulseguard.contracts import VideoFrame

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"
MIN_LANDMARKS = 468  # 468 canonical mesh points plus optional iris points (478 total)


@dataclass(frozen=True)
class FaceLandmarks:
    """Landmarks of one detected face.

    ``normalized`` has shape ``(N, 3)`` with columns ``x, y, z``. ``x`` and
    ``y`` are fractions of the image width and height in ``[0, 1]``; ``z`` is
    relative depth from MediaPipe (smaller is closer to the camera).
    """

    frame_index: int
    timestamp_s: float
    normalized: np.ndarray

    def pixel_points(self, width: int, height: int) -> np.ndarray:
        """Convert x/y into integer pixel coordinates of shape ``(N, 2)``."""
        if width <= 0 or height <= 0:
            raise ValueError("Image width and height must be positive")
        scale = np.array([width - 1, height - 1], dtype=np.float64)
        xy = self.normalized[:, :2] * scale
        return np.clip(np.rint(xy), 0, scale).astype(np.int32)


def landmarks_to_array(landmark_list: Any) -> np.ndarray:
    """Convert MediaPipe ``NormalizedLandmark`` objects to a ``(N, 3)`` float32 array."""
    return np.asarray([[p.x, p.y, p.z] for p in landmark_list], dtype=np.float32)


def _as_srgb_uint8(rgb: np.ndarray) -> np.ndarray:
    """Return a contiguous uint8 RGB array suitable for ``mp.Image(SRGB)``."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Frame rgb must have shape (height, width, 3)")
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


class FaceLandmarkDetector:
    """Detect faces and extract landmarks using ``vision.FaceLandmarker``.

    ``RunningMode.VIDEO`` is used with ``detect_for_video`` so MediaPipe can
    use timing information for steadier results. Frames must therefore arrive
    in strictly increasing presentation-time order.
    """

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        num_faces: int = 1,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        if num_faces < 1:
            raise ValueError("num_faces must be at least 1")
        path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        if not path.is_file():
            raise FileNotFoundError(f"FaceLandmarker model not found: {path}")

        options = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=num_faces,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1
        self._num_faces = num_faces

    @property
    def num_faces(self) -> int:
        return self._num_faces

    def detect(self, frame: VideoFrame) -> list[FaceLandmarks]:
        """Return one ``FaceLandmarks`` per detected face, or ``[]`` if none."""
        timestamp_ms = int(round(frame.timestamp_s * 1000))
        if timestamp_ms <= self._last_timestamp_ms:
            raise ValueError(
                "VIDEO mode requires strictly increasing frame timestamps "
                f"({timestamp_ms} ms after {self._last_timestamp_ms} ms)"
            )
        self._last_timestamp_ms = timestamp_ms

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=_as_srgb_uint8(frame.rgb))
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        return [
            FaceLandmarks(
                frame_index=frame.frame_index,
                timestamp_s=frame.timestamp_s,
                normalized=landmarks_to_array(face),
            )
            for face in (result.face_landmarks or [])
            if len(face) >= MIN_LANDMARKS
        ]

    def close(self) -> None:
        """Release native MediaPipe resources."""
        self._landmarker.close()

    def __enter__(self) -> FaceLandmarkDetector:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
