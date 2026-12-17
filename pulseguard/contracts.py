"""Shared data contracts. Timestamps are seconds, RGB values are in [0, 255]."""
from dataclasses import dataclass
import numpy as np

ROI_NAMES = ("forehead", "left_cheek", "right_cheek")

@dataclass(frozen=True)
class VideoFrame:
    frame_index: int
    timestamp_s: float
    rgb: np.ndarray

@dataclass(frozen=True)
class RGBTimeSeries:
    timestamps_s: np.ndarray
    rgb: np.ndarray  # [samples, regions, RGB channels]
    valid_mask: np.ndarray  # [samples, regions]
    roi_names: tuple[str, ...] = ROI_NAMES

    def __post_init__(self):
        t, values, valid = self.timestamps_s, self.rgb, self.valid_mask
        if t.ndim != 1 or len(t) == 0 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
            raise ValueError("Timestamps must be finite and strictly increasing")
        if len(set(self.roi_names)) != len(self.roi_names):
            raise ValueError("ROI names must be unique")
        shape = (len(t), len(self.roi_names))
        if values.shape != (*shape, 3) or valid.shape != shape or valid.dtype != np.bool_:
            raise ValueError("Invalid RGB or validity mask shape/dtype")
        good = values[valid]
        if not np.all(np.isfinite(good)) or np.any((good < 0) | (good > 255)):
            raise ValueError("Valid RGB samples must be finite and in [0, 255]")

@dataclass(frozen=True)
class PulseResult:
    timestamps_s: np.ndarray
    signals: np.ndarray  # [samples, regions]
    sampling_hz: float
    method: str
    roi_names: tuple[str, ...]
    estimated_bpm: dict[str, float | None]
    quality_metrics: dict[str, float]
    warnings: tuple[str, ...] = ()
