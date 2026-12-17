from collections.abc import Iterable
from pulseguard.contracts import RGBTimeSeries, VideoFrame

def extract_rgb(frames: Iterable[VideoFrame]) -> RGBTimeSeries:
    """TODO: track one face; return regional RGB and mark invalid samples."""
    raise NotImplementedError("Member 3: implement tracked anatomical ROIs")
