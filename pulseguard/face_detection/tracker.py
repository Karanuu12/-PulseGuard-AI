"""Single-face landmark tracking with MediaPipe FaceLandmarker (Member 3).

The model file is not downloaded automatically. Place the official
``face_landmarker.task`` model at the configured path (by default
``models/face_landmarker.task``, which is gitignored).
"""

import math
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)

from pulseguard.contracts import VideoFrame

DEFAULT_MODEL_PATH = Path("models/face_landmarker.task")


class LandmarkTracker:
    """Track one face and return its normalized landmark coordinates.

    ``num_faces=1`` plus VIDEO mode keeps the tracker on a single face
    between frames instead of switching identities.
    """

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model file not found: {model_path}. Download the official "
                "MediaPipe face_landmarker.task model and save it at that "
                "path (it is not downloaded automatically)."
            )
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._closed = False
        self._last_timestamp_ms = -1

    def process(self, frame: VideoFrame) -> np.ndarray | None:
        """Return ``(N, 2)`` normalized ``(x, y)`` landmarks, or ``None``.

        Returns ``None`` safely when no face is detected. Raises
        ``ValueError`` for a malformed RGB frame and ``RuntimeError``
        if the tracker has been closed.
        """
        if self._closed or self._landmarker is None:
            raise RuntimeError("LandmarkTracker is closed")

        rgb = frame.rgb
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or rgb.shape[0] == 0
            or rgb.shape[1] == 0
        ):
            raise ValueError("VideoFrame.rgb must be a non-empty HxWx3 RGB array")
        if rgb.dtype != np.uint8:
            raise ValueError("VideoFrame.rgb must use uint8 values in [0, 255]")

        # MediaPipe expects an sRGB image; VideoFrame.rgb is already RGB.
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )

        # VIDEO mode needs strictly increasing millisecond timestamps.
        timestamp_ms = int(round(frame.timestamp_s * 1000))
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if result is None or not result.face_landmarks:
            return None

        # num_faces=1, so faces[0] is the only tracked face.
        points: list[tuple[float, float]] = []
        for landmark in result.face_landmarks[0]:
            if landmark.x is None or landmark.y is None:
                continue
            x, y = float(landmark.x), float(landmark.y)
            if math.isfinite(x) and math.isfinite(y):
                points.append((x, y))
        if not points:
            return None
        return np.asarray(points, dtype=np.float64)

    def close(self) -> None:
        """Release the detector. Safe to call more than once."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        self._closed = True

    def __enter__(self) -> "LandmarkTracker":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
