"""Follow one face across frames without switching identities.

rPPG measures a pulse from one person over time. If a second person walks into
view, this tracker keeps the originally followed face rather than jumping to a
new, larger or closer face.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pulseguard.contracts import VideoFrame
from .landmarks import FaceLandmarkDetector, FaceLandmarks

MAX_IDENTITY_JUMP = 0.25  # max normalized face-center movement between frames


def landmark_center(face: FaceLandmarks) -> np.ndarray:
    """Mean x/y position of a face in normalized image coordinates."""
    return face.normalized[:, :2].mean(axis=0)


def landmark_size(face: FaceLandmarks) -> float:
    """Diagonal of the landmark bounding box in normalized coordinates."""
    xy = face.normalized[:, :2]
    return float(np.linalg.norm(xy.max(axis=0) - xy.min(axis=0)))


class FaceTracker:
    """Select and maintain a single face across consecutive frames."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        num_faces: int = 1,
        max_identity_jump: float = MAX_IDENTITY_JUMP,
        **detector_kwargs: Any,
    ) -> None:
        self._detector = FaceLandmarkDetector(model_path, num_faces=num_faces, **detector_kwargs)
        self._max_identity_jump = max_identity_jump
        self._previous_center: np.ndarray | None = None

    @property
    def num_faces(self) -> int:
        return self._detector.num_faces

    def track(self, frame: VideoFrame) -> FaceLandmarks | None:
        """Return the tracked face for this frame, or ``None`` if no face is found."""
        faces = self._detector.detect(frame)
        if not faces:
            self._previous_center = None
            return None

        chosen = self._select_face(faces)
        self._previous_center = landmark_center(chosen)
        return chosen

    def _select_face(self, faces: list[FaceLandmarks]) -> FaceLandmarks:
        if self._previous_center is None or len(faces) == 1:
            return max(faces, key=landmark_size)

        distances = [
            float(np.linalg.norm(landmark_center(face) - self._previous_center))
            for face in faces
        ]
        nearest = int(np.argmin(distances))
        if distances[nearest] <= self._max_identity_jump:
            return faces[nearest]
        # The tracked face left the frame; start following the most prominent new face.
        return max(faces, key=landmark_size)

    def close(self) -> None:
        """Release the underlying MediaPipe detector."""
        self._detector.close()

    def __enter__(self) -> FaceTracker:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
