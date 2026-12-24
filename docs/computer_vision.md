# Computer vision (Member 3)

This module finds a face, extracts its landmarks, and prepares three skin
regions for rPPG measurement. It uses the **MediaPipe Tasks API**
(`mediapipe.tasks.python.vision.FaceLandmarker`), not the deprecated Solutions
API.

## Big picture, step by step

1. **Face detection** — `FaceLandmarkDetector` loads
   `models/face_landmarker.task` and runs `FaceLandmarker` in
   `RunningMode.VIDEO` via `detect_for_video()`. We use VIDEO mode because it
   uses timing information to keep landmarks steadier from frame to frame.
   Frames must arrive in strictly increasing presentation-time order.
2. **Landmark coordinates** — `FaceLandmarks.normalized` is a NumPy array of
   shape `(478, 3)` with `x, y, z` columns. `x` and `y` are fractions of the
   image width and height (`0.0` to `1.0`), and `z` is relative depth.
   `pixel_points(width, height)` converts `x, y` to integer pixel coordinates.
3. **Tracking one person** — `FaceTracker` wraps the detector and keeps one
   identity across frames. If several faces are visible, it prefers the face
   closest to the previous frame's center rather than jumping to a new person.
4. **Visualization** — `visualization.py` draws the face mesh (via MediaPipe
   Tasks `drawing_utils`) and translucent, labeled ROI outlines on an RGB
   image. Functions take and return RGB arrays; the module converts to BGR
   only where OpenCV/MediaPipe drawing requires it.
5. **Stable ROIs** — `roi.py` defines three polygons from canonical Face Mesh
   landmark indices and shrinks each vertex 15% toward the polygon center
   (`DEFAULT_SHRINK = 0.15`). Shrinking keeps the mask on skin and away from
   hair, eyebrows, eyes, nose, and lips.
6. **Masks and RGB extraction** — `build_rois()` returns `ROIRegion` objects
   containing a pixel polygon and a boolean `(height, width)` mask.
   `extract_rgb()` averages the RGB pixels inside each mask for every frame
   and returns the shared `RGBTimeSeries` contract. When no face is detected,
   that sample is marked `False` in `valid_mask`; placeholder zeros must be
   ignored, never treated as real measurements.

## ROI landmark indices

| ROI | Face Mesh indices (in order) | Anatomical boundaries |
|---|---|---|
| `forehead` | `67, 109, 10, 338, 297, 336, 107, 66, 105` | hairline above, eyebrows below |
| `left_cheek` | `162, 234, 93, 61, 98, 145, 33` | outer cheek, mouth corner, nose wing, under-eye |
| `right_cheek` | `389, 454, 323, 291, 327, 374, 263` | mirror of the left cheek |

`left_cheek` and `right_cheek` refer to the **left and right sides of the
image** (the subject's right and left cheeks respectively). These polygons
were checked against landmark coordinates from the local model; they can be
tuned later using annotated physiology recordings.

## Usage

Install the vision extra first: `python -m pip install -e ".[dev,vision]"`.
Download `face_landmarker.task` into `models/` (model binaries are never
committed).

Annotate a single image and save a preview:

```powershell
python -m pulseguard.face_detection.visualization --image input.png --output preview.png
```

### Reproducible demo (no personal photo)

This creates a local deterministic drawn face (the same synthetic face used by
tests), then writes an annotated ROI preview. The `runs/` folder is gitignored.

```powershell
python -c "from tests.test_computer_vision import synthetic_face_image; import cv2, pathlib; pathlib.Path('runs').mkdir(exist_ok=True); img=synthetic_face_image(); cv2.imwrite('runs/roi_input.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))"
python -m pulseguard.face_detection.visualization --image runs/roi_input.png --output runs/roi_demo.png
```

The output image shows all three anatomical ROIs with distinct colors and labels:
green = forehead, blue = left cheek (image-left / subject-right), red = right
cheek (image-right / subject-left).

Use the modules directly in Python:

```python
from pulseguard.contracts import VideoFrame
from pulseguard.face_detection.landmarks import FaceLandmarkDetector
from pulseguard.face_detection.roi import build_rois, extract_rgb
from pulseguard.face_detection.visualization import draw_preview

frame = VideoFrame(frame_index=0, timestamp_s=0.0, rgb=rgb_image)  # RGB uint8
with FaceLandmarkDetector() as detector:
    faces = detector.detect(frame)
if faces:
    rois = build_rois(faces[0], rgb_image.shape[1], rgb_image.shape[0])
    annotated = draw_preview(rgb_image, faces[0])
    mean_rgb = {name: region.mean_rgb(rgb_image) for name, region in rois.items()}
```

For a stream of timestamped frames, `extract_rgb(frames)` handles detection,
tracking, masking, and `RGBTimeSeries` validation in one call.

## Tests and limitations

Run `python -m pytest`. Tests use a deterministic drawn face (no private or
bundled photos) together with the local model file; model-dependent tests skip
automatically if `models/face_landmarker.task` is missing.

Current limitations:
- Validated on a synthetic frontal face and a local sample, not yet on
  recorded physiological videos with ground-truth PPG reference.
- Assumes frontal, unoccluded faces; profile angles, sunglasses, masks,
  strong shadows, and fast motion will reduce ROI quality.
- ROI averages are inputs for future rPPG work; a periodic RGB signal alone is
  not proof of physiological origin or video authenticity.
