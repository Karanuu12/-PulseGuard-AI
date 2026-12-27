#!/usr/bin/env python3
"""Member 3 demo: live facial-landmark visualization with OpenCV + MediaPipe.

Reads frames from a webcam (default) or a video file, converts OpenCV's
BGR frames to RGB ``VideoFrame`` objects, draws the tracked face's
landmarks, and shows the result. Press ``q`` to quit.

The MediaPipe model is expected at ``models/face_landmarker.task`` and is
never downloaded automatically. Run with the project venv, e.g.::

    .\\.venv\\Scripts\\python.exe experiments\\face_landmark_demo.py
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

from pulseguard.contracts import VideoFrame
from pulseguard.face_detection.tracker import DEFAULT_MODEL_PATH, LandmarkTracker
from pulseguard.face_detection.visualization import draw_landmarks, normalized_to_pixels

WINDOW_NAME = "PulseGuard landmarks (q to quit)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source",
        default="0",
        help="webcam index (default: 0) or path to a video file",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help=f"FaceLandmarker model file (default: {DEFAULT_MODEL_PATH})",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        print(
            f"Error: model file not found: {model_path}\n"
            "Download the official MediaPipe face_landmarker.task model and "
            "save it there first (it is not downloaded automatically).",
            file=sys.stderr,
        )
        return 2

    try:
        tracker = LandmarkTracker(model_path)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    source: int | str = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        print(f"Error: could not open video source: {args.source}", file=sys.stderr)
        tracker.close()
        return 1

    frame_index = 0
    started_at = time.monotonic()
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:  # end of video file, or camera disconnected
                break

            # OpenCV delivers BGR; VideoFrame and MediaPipe expect RGB.
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            video_frame = VideoFrame(
                frame_index=frame_index,
                timestamp_s=time.monotonic() - started_at,
                rgb=rgb,
            )

            landmarks = tracker.process(video_frame)
            annotated_rgb = rgb.copy()
            if landmarks is None:
                status = "No face detected"
            else:
                height, width = rgb.shape[:2]
                pixels = normalized_to_pixels(landmarks, width, height)
                annotated_rgb = draw_landmarks(rgb, pixels)
                status = f"Face detected: {len(landmarks)} landmarks"
            cv2.putText(
                annotated_rgb,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            # OpenCV windows display BGR, so convert back for imshow only.
            cv2.imshow(WINDOW_NAME, cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_index += 1
    finally:
        capture.release()
        tracker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
