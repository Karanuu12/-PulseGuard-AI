"""Tests for Member 3's computer-vision pipeline.

A deterministic, drawn "cartoon face" is used instead of a real person's photo:
no private faces or image assets are stored in the repository.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from pulseguard.contracts import RGBTimeSeries, ROI_NAMES, VideoFrame
from pulseguard.face_detection.landmarks import DEFAULT_MODEL_PATH, FaceLandmarkDetector, FaceLandmarks
from pulseguard.face_detection.roi import (
    ROI_LANDMARK_INDICES,
    build_rois,
    create_roi_mask,
    extract_rgb,
)
from pulseguard.face_detection.tracker import FaceTracker
from pulseguard.face_detection.visualization import annotate_image, draw_landmarks, draw_preview, draw_rois

requires_model = pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.is_file(),
    reason=f"MediaPipe model not downloaded at {DEFAULT_MODEL_PATH}",
)


def synthetic_face_image() -> np.ndarray:
    """Return a 512x512 RGB image of a simple drawn frontal face."""
    rgb = np.full((512, 512, 3), 210, dtype=np.uint8)
    cv2.ellipse(rgb, (256, 256), (130, 175), 0, 0, 360, (180, 150, 120), -1)
    cv2.ellipse(rgb, (256, 55), (110, 45), 0, 0, 360, (40, 30, 25), -1)
    for cx in (205, 307):
        cv2.ellipse(rgb, (cx, 215), (24, 12), 0, 0, 360, (245, 245, 245), -1)
        cv2.circle(rgb, (cx, 215), 8, (30, 30, 30), -1)
        cv2.ellipse(rgb, (cx, 180), (32, 8), 0, 0, 360, (40, 30, 25), -1)
    cv2.ellipse(rgb, (256, 285), (22, 14), 0, 0, 360, (150, 115, 90), -1)
    cv2.ellipse(rgb, (256, 340), (45, 14), 0, 0, 360, (120, 60, 60), -1)
    return rgb


def blank_image() -> np.ndarray:
    return np.full((512, 512, 3), 210, dtype=np.uint8)


def fake_landmarks(frame_index: int, center_x: float, center_y: float, size: float = 0.2) -> FaceLandmarks:
    """Create a square of 478 landmarks around a chosen center."""
    half = size / 2
    corners = np.array([[center_x - half, center_y - half], [center_x + half, center_y + half]])
    points = np.tile(np.linspace(corners[0], corners[1], 478), (1, 1))
    normalized = np.column_stack([points, np.zeros(478)])
    return FaceLandmarks(frame_index=frame_index, timestamp_s=frame_index * 0.1, normalized=normalized)


@requires_model
def test_detect_extracts_478_normalized_landmarks():
    frame = VideoFrame(frame_index=7, timestamp_s=0.7, rgb=synthetic_face_image())
    with FaceLandmarkDetector() as detector:
        faces = detector.detect(frame)

    assert len(faces) == 1
    face = faces[0]
    assert face.frame_index == 7
    assert face.timestamp_s == 0.7
    assert face.normalized.shape == (478, 3)
    assert np.all(np.isfinite(face.normalized))
    assert np.all((face.normalized[:, :2] >= 0) & (face.normalized[:, :2] <= 1))


@requires_model
def test_detect_returns_empty_list_when_no_face():
    frame = VideoFrame(0, 0.0, blank_image())
    with FaceLandmarkDetector() as detector:
        assert detector.detect(frame) == []


@requires_model
def test_video_mode_requires_increasing_timestamps():
    image = synthetic_face_image()
    with FaceLandmarkDetector() as detector:
        detector.detect(VideoFrame(0, 0.1, image))
        with pytest.raises(ValueError, match="strictly increasing"):
            detector.detect(VideoFrame(1, 0.1, image))


def test_pixel_points_scale_and_clip():
    normalized = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [1.5, -0.2, 0.0]])
    face = FaceLandmarks(0, 0.0, normalized)
    assert face.pixel_points(101, 51).tolist() == [[0, 0], [50, 25], [100, 0]]


def test_roi_definitions_cover_shared_contract_names():
    assert set(ROI_LANDMARK_INDICES) == set(ROI_NAMES)
    assert max(max(indices) for indices in ROI_LANDMARK_INDICES.values()) < 478


def test_create_roi_mask():
    mask = create_roi_mask(np.array([[10, 10], [50, 10], [30, 50]]), 64, 64)
    assert mask.shape == (64, 64)
    assert mask.dtype == np.bool_
    assert 0 < int(mask.sum()) < 64 * 64
    assert not mask[0, 0] and mask[30, 30]


@requires_model
def test_build_rois_produces_nonoverlapping_skin_masks():
    image = synthetic_face_image()
    with FaceLandmarkDetector() as detector:
        face = detector.detect(VideoFrame(0, 0.0, image))[0]
    rois = build_rois(face, 512, 512)

    assert tuple(rois) == ROI_NAMES
    for region in rois.values():
        assert region.mask.dtype == np.bool_
        assert region.mask.shape == image.shape[:2]
        assert int(region.mask.sum()) > 500
        assert np.all(region.polygon >= 0)
        assert np.all(region.polygon < [512, 512])
        mean = region.mean_rgb(image)
        assert mean is not None and np.all((mean >= 0) & (mean <= 255))

    names = list(rois)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            assert not np.any(rois[first].mask & rois[second].mask)


@requires_model
def test_forehead_mask_excludes_hair_and_eyebrows():
    image = synthetic_face_image()
    with FaceLandmarkDetector() as detector:
        face = detector.detect(VideoFrame(0, 0.0, image))[0]
    rois = build_rois(face, 512, 512)

    # Forbidden forehead areas in the synthetic face: hair ellipse and eyebrow ellipses.
    forbidden = np.zeros((512, 512), dtype=np.uint8)
    cv2.ellipse(forbidden, (256, 55), (110, 45), 0, 0, 360, 255, -1)  # hair
    for cx in (205, 307):
        cv2.ellipse(forbidden, (cx, 180), (32, 8), 0, 0, 360, 255, -1)  # eyebrows
    forbidden = forbidden > 0

    forehead = rois["forehead"].mask
    assert int(forehead.sum()) > 500
    assert not np.any(forehead & forbidden)
    # Forehead skin should sit above the eye line (eyes are drawn around y=215).
    ys, _ = np.where(forehead)
    assert float(ys.mean()) < 180


@requires_model
def test_cheek_masks_exclude_eyes_lips_and_background():
    image = synthetic_face_image()
    with FaceLandmarkDetector() as detector:
        face = detector.detect(VideoFrame(0, 0.0, image))[0]
    rois = build_rois(face, 512, 512)

    # Forbidden cheek areas in the synthetic face: eyes and lips.
    eyes_lips = np.zeros((512, 512), dtype=np.uint8)
    for cx in (205, 307):
        cv2.ellipse(eyes_lips, (cx, 215), (24, 12), 0, 0, 360, 255, -1)  # eye whites
        cv2.circle(eyes_lips, (cx, 215), 8, 255, -1)  # pupils
    cv2.ellipse(eyes_lips, (256, 340), (45, 14), 0, 0, 360, 255, -1)  # lips
    eyes_lips = eyes_lips > 0
    background = np.all(image == np.array([210, 210, 210]), axis=2)

    for name in ("left_cheek", "right_cheek"):
        mask = rois[name].mask
        assert int(mask.sum()) > 500
        assert not np.any(mask & eyes_lips)
        assert not np.any(mask & background)
        # Cheek skin should be below the eyes.
        ys, xs = np.where(mask)
        assert float(ys.mean()) > 215
        # Left/right cheek ROIs should stay on their image side.
        if name == "left_cheek":
            assert float(xs.mean()) < 256
        else:
            assert float(xs.mean()) > 256


@requires_model
def test_roi_masks_contain_only_skin_pixels():
    image = synthetic_face_image()
    with FaceLandmarkDetector() as detector:
        face = detector.detect(VideoFrame(0, 0.0, image))[0]
    rois = build_rois(face, 512, 512)

    skin = np.array([180, 150, 120], dtype=np.uint8)  # face fill color in synthetic_face_image()
    for name, region in rois.items():
        pixels = image[region.mask]
        assert len(pixels) > 500
        # Every selected pixel must be face skin, not hair/eyebrows/eyes/lips/background.
        assert np.all(pixels == skin), f"{name} contains non-skin pixels"


@requires_model
def test_shrink_reduces_roi_area():
    with FaceLandmarkDetector() as detector:
        face = detector.detect(VideoFrame(0, 0.0, synthetic_face_image()))[0]
    full = build_rois(face, 512, 512, shrink=0.0)
    shrunk = build_rois(face, 512, 512, shrink=0.3)
    for name in ROI_NAMES:
        assert 0 < int(shrunk[name].mask.sum()) < int(full[name].mask.sum())


@requires_model
def test_extract_rgb_returns_valid_contract_series():
    image = synthetic_face_image()
    frames = [VideoFrame(i, i * 0.1, image) for i in range(3)]
    series = extract_rgb(frames)

    assert isinstance(series, RGBTimeSeries)
    assert series.rgb.shape == (3, 3, 3)
    assert series.valid_mask.shape == (3, 3)
    assert np.all(series.valid_mask)
    assert np.allclose(series.timestamps_s, [0.0, 0.1, 0.2])
    assert np.all((series.rgb >= 0) & (series.rgb <= 255))
    # The drawn face is uniform skin inside the ROIs.
    assert np.allclose(series.rgb[1], [180, 150, 120], atol=6)


@requires_model
def test_extract_rgb_marks_missing_face_as_invalid():
    frames = [
        VideoFrame(0, 0.0, synthetic_face_image()),
        VideoFrame(1, 0.1, blank_image()),
        VideoFrame(2, 0.2, synthetic_face_image()),
    ]
    series = extract_rgb(frames)
    assert np.all(series.valid_mask[0])
    assert not np.any(series.valid_mask[1])
    assert np.all(series.valid_mask[2])


@requires_model
def test_extract_rgb_rejects_empty_input():
    with pytest.raises(ValueError, match="must not be empty"):
        extract_rgb([])


@requires_model
def test_draw_and_visualize_do_not_mutate_input():
    image = synthetic_face_image()
    original = image.copy()
    with FaceLandmarkDetector() as detector:
        face = detector.detect(VideoFrame(0, 0.0, image))[0]
    rois = build_rois(face, 512, 512)

    dots_only = draw_landmarks(image, face, connections=False)
    with_mesh = draw_landmarks(image, face, connections=True)
    with_rois = draw_rois(image, rois)
    preview = draw_preview(image, face)

    assert np.array_equal(image, original)
    for output in (dots_only, with_mesh, with_rois, preview):
        assert output.shape == image.shape
        assert output.dtype == np.uint8
        assert not np.array_equal(output, image)


@requires_model
def test_annotate_image_writes_preview(tmp_path: Path):
    source = tmp_path / "synthetic_face.png"
    output = tmp_path / "preview.png"
    cv2.imwrite(str(source), cv2.cvtColor(synthetic_face_image(), cv2.COLOR_RGB2BGR))
    saved = annotate_image(source, output)
    assert saved == output and output.is_file()
    assert cv2.imread(str(output)) is not None


def test_tracker_preserves_identity_with_multiple_faces():
    tracker = object.__new__(FaceTracker)
    tracker._max_identity_jump = 0.25
    tracker._previous_center = np.array([0.4, 0.5])
    followed = fake_landmarks(1, 0.42, 0.51, size=0.15)
    newcomer = fake_landmarks(1, 0.72, 0.50, size=0.30)  # larger, but a different person
    assert tracker._select_face([newcomer, followed]) is followed
