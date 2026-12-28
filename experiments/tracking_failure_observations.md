# PulseGuard AI – Facial Tracking Failure Investigation

**Responsible Role:** Member 3 – Computer Vision  
**Tools:** OpenCV, MediaPipe, NumPy

## 1. Objective

Investigate facial landmark tracking reliability under different environmental and facial conditions to identify when anatomical skin regions may become unsuitable for rPPG measurements.

## 2. Experimental Observations

| Condition | Observation | Result |
|---|---|---|
| Normal conditions | Landmarks remained visible and stable. | Successful |
| Head movement | Landmarks followed the face continuously, including during fast movements. | Successful |
| Moderate facial rotation | Landmarks remained visible. | Successful |
| Extreme facial rotation | Landmarks disappeared when the face turned completely sideways. | Failure |
| Partial occlusion | Landmarks disappeared when approximately half the face was covered. | Failure |
| Poor lighting | Landmarks remained stable in the tested dim lighting. | Successful |
| Partial face outside frame | Landmarks remained visible at approximately 70% face visibility but disappeared at approximately 50%. | Failure |

## 3. Identified Failure Conditions

### A. Partial Occlusion
Covering approximately half the face caused landmark detection to stop.

### B. Extreme Facial Rotation
Extreme sideways rotation caused the tracker to lose facial landmarks.

### C. Insufficient Face Visibility
When approximately half the face moved outside the camera frame, landmarks were no longer detected.

## 4. Proposed Invalid Observation Flags

| Condition | Proposed flag |
|---|---|
| Face not detected | `face_not_detected` |
| Skin region covered | `occluded_roi` |
| ROI too small or unavailable | `insufficient_roi` |
| Face partially outside frame | `insufficient_face_visibility` |
| Excessive landmark movement | `unstable_landmarks` |
| Unreliable lighting | `low_light` |

These are proposed flags. They require appropriate validation before implementation.

## 5. Invalid Observation Handling

The `RGBTimeSeries` contract already provides a `valid_mask` with shape `[samples, regions]`.
An unreliable facial region should be marked `False` in this mask. Invalid RGB measurements must not be treated as valid physiological signal data.

- Validity should be assessed separately for each anatomical ROI
  (forehead, left cheek and right cheek).
- A failed or unreliable ROI should be marked `False`; valid ROIs
  may still be retained.

## 6. Limitations

- Tests were performed using a single webcam and one subject.
- No numerical head-rotation or visibility thresholds were measured.
- Lighting conditions were assessed visually.
- Landmark visibility does not guarantee accurate skin-region tracking.
- ROI-level occlusion detection has not yet been implemented.
- rPPG signal quality was not evaluated in these experiments.
- The current tracker returns no landmarks when detection fails but does not identify the specific cause of failure.

## 7. Conclusion

The existing MediaPipe tracker handled ordinary head movement and the tested lighting conditions successfully. However, extreme facial rotation, partial occlusion and insufficient face visibility caused landmark detection failures.

Future improvements should include ROI-level validity checks and explicit invalid-sample handling to prevent unreliable facial measurements from entering the rPPG pipeline.