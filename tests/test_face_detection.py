"""Member 3 tests: coordinate conversion and drawing.

These need only NumPy (and OpenCV for the drawing tests). No webcam and
no downloaded MediaPipe model are required.
"""

import numpy as np
import pytest

from pulseguard.face_detection.visualization import draw_landmarks, normalized_to_pixels


def test_normalized_to_pixels_scales_x_and_y_separately():
    points = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
    pixels = normalized_to_pixels(points, width=100, height=200)
    # x uses width (100), y uses height (200); 1.0 clips to the last pixel.
    assert pixels.tolist() == [[0, 0], [50, 100], [99, 199]]


def test_normalized_to_pixels_clips_out_of_range_points():
    pixels = normalized_to_pixels(np.array([[-0.25, 1.25], [2.0, -1.0]]), 100, 200)
    assert pixels.tolist() == [[0, 199], [99, 0]]


def test_normalized_to_pixels_empty_input():
    assert normalized_to_pixels([], 100, 200).shape == (0, 2)
    assert normalized_to_pixels(np.empty((0, 2)), 100, 200).shape == (0, 2)
    assert normalized_to_pixels(None, 100, 200).shape == (0, 2)


def test_normalized_to_pixels_rejects_bad_shape_and_size():
    with pytest.raises(ValueError):
        normalized_to_pixels(np.array([0.5, 0.5]), 100, 200)
    with pytest.raises(ValueError):
        normalized_to_pixels(np.array([[0.5, 0.5]]), 0, 200)


def test_draw_landmarks_does_not_modify_original():
    pytest.importorskip("cv2")
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    annotated = draw_landmarks(frame, np.array([[15, 10]]))

    assert np.all(frame == 0)  # original untouched
    assert annotated is not frame
    assert annotated[10, 15].tolist() == [0, 255, 0]  # green dot at (x=15, y=10)


def test_draw_landmarks_with_no_landmarks_returns_equal_copy():
    pytest.importorskip("cv2")
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    for pixels in (None, np.empty((0, 2))):
        annotated = draw_landmarks(frame, pixels)
        assert annotated is not frame
        assert np.array_equal(annotated, frame)


def test_tracker_reports_missing_model_clearly(tmp_path):
    pytest.importorskip("mediapipe")
    from pulseguard.face_detection.tracker import LandmarkTracker

    with pytest.raises(FileNotFoundError, match="Model file not found"):
        LandmarkTracker(tmp_path / "face_landmarker.task")
