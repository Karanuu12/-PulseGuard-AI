"""Tests for ``pulseguard.video_processing.metadata.inspect_video``.

All fixtures are small synthetic videos generated with PyAV in temporary
directories; no private/sample videos are required.

Expected ``inspect_video`` contract (a dict, per its stub annotation):
core fields ``width``/``height``; when available ``duration`` (seconds),
``frame_count``, ``codec`` and an FPS value (``fps``, ``nominal_fps`` or
``average_fps``); and some timing information (e.g. ``time_base`` or
per-frame timestamps). Unavailable values must be reported as ``None``
(or the key omitted) — never fabricated. Invalid input must raise an
explicit error (``FileNotFoundError`` for missing files, ``ValueError`` /
``OSError`` for unreadable ones).
"""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from pulseguard.video_processing.metadata import inspect_video

WIDTH = 64
HEIGHT = 48
FRAME_COUNT = 8
FPS = 10
VFR_PTS = [0, 1, 3, 4, 7, 8, 11, 12]  # at time_base 1/10 -> irregular intervals


def _write_video(path: Path, pts_list: list[int]) -> Path:
    av = pytest.importorskip("av", reason="PyAV is required to create test videos")
    container = av.open(str(path), "w")
    try:
        stream = container.add_stream("mpeg4", rate=FPS)
        stream.codec_context.width = WIDTH
        stream.codec_context.height = HEIGHT
        stream.codec_context.pix_fmt = "yuv420p"
        for index, pts in enumerate(pts_list):
            array = np.full((HEIGHT, WIDTH, 3), index * 25, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts = pts
            frame.time_base = Fraction(1, FPS)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return path


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Constant-frame-rate video: 8 frames at 10 fps, 64x48, mpeg4."""
    path = tmp_path_factory.mktemp("meta") / "synthetic.mp4"
    return _write_video(path, list(range(FRAME_COUNT)))


@pytest.fixture(scope="module")
def vfr_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Variable-frame-rate video: same frames, irregular PTS intervals."""
    path = tmp_path_factory.mktemp("meta_vfr") / "vfr.mp4"
    return _write_video(path, VFR_PTS)


@pytest.fixture(scope="module")
def audio_only_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    av = pytest.importorskip("av", reason="PyAV is required to create test files")
    path = tmp_path_factory.mktemp("meta_audio") / "audio_only.m4a"
    try:
        container = av.open(str(path), "w")
        stream = container.add_stream("aac")
        stream.codec_context.sample_rate = 44100
        stream.codec_context.layout = "mono"
        stream.codec_context.format = "fltp"
        for index in range(4):
            frame = av.AudioFrame(format="fltp", layout="mono", samples=1024)
            frame.pts = index * 1024
            frame.sample_rate = 44100
            frame.planes[0].update(bytes(1024 * 4))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
    except Exception as exc:  # encoder unavailable in this FFmpeg build
        pytest.skip(f"cannot create audio-only fixture: {exc}")
    return path


def _field(metadata: dict, *names: str):
    """Return the first present field, failing loudly if none exists."""
    for name in names:
        if name in metadata and metadata[name] is not None:
            return metadata[name]
    raise AssertionError(
        f"inspect_video() result has none of {names}; keys present: {sorted(metadata)}"
    )


# 1. Valid video metadata extraction
def test_valid_video_metadata_extraction(synthetic_video):
    metadata = inspect_video(synthetic_video)
    assert isinstance(metadata, dict)
    assert len(metadata) > 0
    # Core measurement fields must be present and usable.
    assert _field(metadata, "width") == WIDTH
    assert _field(metadata, "height") == HEIGHT


# 2. Missing video file
def test_missing_video_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        inspect_video(tmp_path / "does_not_exist.mp4")


def test_directory_path_raises(tmp_path):
    with pytest.raises((FileNotFoundError, IsADirectoryError, OSError)):
        inspect_video(tmp_path)


# 3. Corrupt video file
@pytest.mark.parametrize(
    "payload",
    [b"this is not a video", b"", b"\x00\x01\x02garbage"],
    ids=["garbage-text", "empty", "garbage-bytes"],
)
def test_corrupt_video_raises_explicit_error(tmp_path, payload):
    pytest.importorskip("av", reason="PyAV is required to attempt decoding")
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(payload)
    with pytest.raises((ValueError, OSError)):
        inspect_video(corrupt)


def test_truncated_video_raises_explicit_error(synthetic_video, tmp_path):
    truncated = tmp_path / "truncated.mp4"
    truncated.write_bytes(synthetic_video.read_bytes()[:100])
    with pytest.raises((ValueError, OSError)):
        inspect_video(truncated)


# 4. Unsupported or unreadable video
def test_audio_only_file_raises_explicit_error(audio_only_file):
    # A container with no video stream is unsupported for this tool.
    with pytest.raises((ValueError, OSError)):
        inspect_video(audio_only_file)


def test_text_file_raises_explicit_error(tmp_path):
    pytest.importorskip("av", reason="PyAV is required to attempt decoding")
    fake = tmp_path / "notes.mp4"
    fake.write_text("plain text, definitely not a video\n")
    with pytest.raises((ValueError, OSError)):
        inspect_video(fake)


# 5. Correct width and height
def test_width_and_height(synthetic_video):
    metadata = inspect_video(synthetic_video)
    assert int(_field(metadata, "width")) == WIDTH
    assert int(_field(metadata, "height")) == HEIGHT


# 6. FPS extraction
def test_fps_extraction(synthetic_video):
    metadata = inspect_video(synthetic_video)
    fps = float(_field(metadata, "fps", "nominal_fps", "average_fps", "avg_fps"))
    assert fps == pytest.approx(FPS, abs=0.01)


# 7. Duration when available
def test_duration_when_available(synthetic_video):
    metadata = inspect_video(synthetic_video)
    duration = _field(metadata, "duration_s", "duration", "duration_seconds")
    assert duration is not None
    assert float(duration) > 0
    # 8 frames at 10 fps -> 0.8 s (allow one frame of container slack).
    assert float(duration) == pytest.approx(FRAME_COUNT / FPS, abs=0.11)


# 8. Frame count when available
def test_frame_count_when_available(synthetic_video):
    metadata = inspect_video(synthetic_video)
    frame_count = _field(
        metadata, "frame_count", "frames", "n_frames", "num_frames"
    )
    assert frame_count is not None
    assert int(frame_count) == FRAME_COUNT


# 9. Codec information when available
def test_codec_information_when_available(synthetic_video):
    metadata = inspect_video(synthetic_video)
    codec = _field(metadata, "codec", "codec_name", "video_codec")
    assert codec is not None
    assert "mpeg4" in str(codec).lower()


# 10. Missing metadata handling (unavailable != fabricated)
def test_missing_optional_metadata_is_not_fabricated(monkeypatch):
    """Streams lacking duration/fps/frame-count must yield None, not guesses."""
    import pulseguard.video_processing.metadata as metadata_module

    class FakeCodecContext:
        name = "h264"
        width = 320
        height = 240

    class FakeStream:
        codec_context = FakeCodecContext()
        codec = FakeCodecContext()
        frames = 0
        duration = None
        time_base = Fraction(1, 25)
        average_rate = None
        base_rate = None
        guessed_rate = None
        bit_rate = None

    class FakeStreams:
        video = [FakeStream()]

    class FakeContainer:
        metadata = {}
        duration = None
        streams = FakeStreams()

        def decode(self, stream=None):
            return iter([])

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeAV:
        @staticmethod
        def open(path, *args, **kwargs):
            return FakeContainer()

    monkeypatch.setattr(metadata_module, "av", FakeAV, raising=False)

    metadata = inspect_video(Path(__file__))

    assert metadata["width"] == 320
    assert metadata["height"] == 240
    duration = _field_or_none(metadata, "duration_s", "duration", "duration_seconds")
    assert duration is None  # unavailable must not become a fabricated number
    fps = _field_or_none(metadata, "fps", "nominal_fps", "average_fps", "avg_fps")
    assert fps is None


def _field_or_none(metadata: dict, *names: str):
    for name in names:
        if name in metadata:
            return metadata[name]
    raise AssertionError(
        f"inspect_video() result has none of {names}; keys present: {sorted(metadata)}"
    )


# 11. Timestamp information handling
def test_timestamp_information(synthetic_video):
    metadata = inspect_video(synthetic_video)
    timestamps = None
    for name in ("timestamps_s", "frame_timestamps_s", "timestamps"):
        if metadata.get(name) is not None:
            timestamps = list(metadata[name])
            break

    if timestamps is not None:
        assert len(timestamps) == FRAME_COUNT
        assert timestamps[0] == pytest.approx(0.0, abs=0.01)
        diffs = np.diff(timestamps)
        assert np.all(diffs > 0)  # strictly increasing
        assert diffs == pytest.approx(1 / FPS, abs=0.01)
    else:
        # At minimum the PTS time scale must be exposed.
        time_base = _field(metadata, "time_base")
        assert float(time_base) > 0


# 12. Variable-frame-rate timing limitations
def test_variable_frame_rate_timing_limitation(vfr_video):
    av = pytest.importorskip("av", reason="PyAV is required to verify the fixture")
    # Fixture sanity check: decoded PTS intervals really are irregular.
    container = av.open(str(vfr_video))
    stream = container.streams.video[0]
    timestamps = [float(f.pts * f.time_base) for f in container.decode(stream)]
    container.close()
    assert len(set(np.round(np.diff(timestamps), 6))) > 1

    metadata = inspect_video(vfr_video)

    # The limitation must be surfaced, not hidden behind a single FPS claim:
    # either an explicit constant/variable classification, per-frame
    # intervals/timestamps showing the irregularity, or no FPS claim at all.
    if "is_constant_frame_rate" in metadata:
        assert metadata["is_constant_frame_rate"] is False
    elif "is_variable_frame_rate" in metadata:
        assert metadata["is_variable_frame_rate"] is True
    elif metadata.get("timing_classification") is not None:
        assert str(metadata["timing_classification"]).lower() in (
            "variable",
            "vfr",
            "irregular",
        )
    elif metadata.get("frame_intervals_s") is not None:
        intervals = list(metadata["frame_intervals_s"])
        assert len(set(np.round(intervals, 6))) > 1
    elif metadata.get("timestamps_s") is not None or metadata.get("frame_timestamps_s") is not None:
        ts = metadata.get("timestamps_s") or metadata.get("frame_timestamps_s")
        assert len(set(np.round(np.diff(list(ts)), 6))) > 1
    else:
        pytest.fail(
            "inspect_video() exposes no constant/variable timing "
            "classification, intervals, or timestamps for a VFR file: the "
            "VFR limitation is not surfaced (keys present: "
            f"{sorted(metadata)})"
        )
