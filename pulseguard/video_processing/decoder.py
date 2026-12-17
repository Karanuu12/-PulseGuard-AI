from collections.abc import Iterator
from pathlib import Path
from pulseguard.contracts import VideoFrame

def decode_frames(path: Path) -> Iterator[VideoFrame]:
    """TODO: decode sequentially with actual presentation timestamps and RGB order."""
    raise NotImplementedError("Member 2: implement timestamp-aware decoding")
