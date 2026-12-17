import numpy as np
import pytest
from pulseguard.contracts import RGBTimeSeries

def test_valid_series():
    series = RGBTimeSeries(np.array([0., 1.]), np.zeros((2, 3, 3)), np.ones((2, 3), dtype=bool))
    assert series.rgb.shape == (2, 3, 3)

def test_reject_nonmonotonic_timestamps():
    with pytest.raises(ValueError):
        RGBTimeSeries(np.array([1., 0.]), np.zeros((2, 3, 3)), np.ones((2, 3), dtype=bool))

def test_reject_invalid_rgb():
    with pytest.raises(ValueError):
        RGBTimeSeries(np.array([0.]), np.full((1, 3, 3), 999.), np.ones((1, 3), dtype=bool))
