"""Integration interfaces. Analysis is intentionally unimplemented."""
from pathlib import Path
from .contracts import PulseResult

def analyze_video(path: Path) -> PulseResult:
    raise NotImplementedError("Integrate validated decoder, ROI extraction and rPPG modules first")
