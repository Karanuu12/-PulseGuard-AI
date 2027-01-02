"""Tests for sequential frame extraction (decoder.py and frames.py).

All video fixtures are small synthetic videos generated on the fly with
PyAV in a temporary directory; no private/sample videos are used.
"""

from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import pulseguard.video_processing.frames as frames_module
from pulseguard.contracts import VideoFrame
from pulseguard.video_processing.decoder import decode_frames
from pulseguard.video_processing.frames import iter_video_frames

WIDTH = 64
HEIGHT = 48
FRAME_COUNT = 8
FPS = 10
TIME_BASE = Fraction(1, FPS)

DECODERS = [iter_video_frames, decode_frames]
DECODER_IDS = ["iter_video_frames", "decode_frames"]


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a tiny deterministic video: FRAME_COUNT grey frames at FPS."""
    av = pytest.importorskip("av", reason="PyAV is required to create test videos")

    path = tmp_path_factory.mktemp("video") / "synthetic.mp4"
    container = av.open(str(path), "w")
    try:
        stream = container.add_stream("mpeg4", rate=FPS)
        stream.codec_context.width = WIDTH
        stream.codec_context.height = HEIGHT
        stream.codec_context.pix_fmt = "yuv420p"
        for index in range(FRAME_COUNT):
            # Distinct, increasing grey level per frame to prove ordering.
            array = np.full((HEIGHT, WIDTH, 3), index * 25, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts = index
            frame.time_base = TIME_BASE
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return path


def _collect(path: Path, decoder) -> list[VideoFrame]:
    return list(decoder(path))


@pytest.mark.parametrize("decoder", DECODERS, ids=DECODER_IDS)
def test_successful_sequential_extraction(synthetic_video, decoder):
    frames = _collect(synthetic_video, decoder)
    assert len(frames) == FRAME_COUNT
    assert all(isinstance(frame, VideoFrame) for frame in frames)


@pytest.mark.parametrize("decoder", DECODERS, ids=DECODER_IDS)
def test_consecutive_frame_indices(synthetic_video, decoder):
    frames = _collect(synthetic_video, decoder)
    assert [frame.frame_index for frame in frames] == list(range(FRAME_COUNT))


@pytest.mark.parametrize("decoder", DECODERS, ids=DECODER_IDS)
def test_timestamps_strictly_increasing(synthetic_video, decoder):
    timestamps = np.array(
        [frame.timestamp_s for frame in _collect(synthetic_video, decoder)]
    )
    assert np.all(np.isfinite(timestamps))
    assert np.all(np.diff(timestamps) > 0)
    # Synthetic PTS are index/FPS seconds; decoding must preserve them.
    assert timestamps == pytest.approx(np.arange(FRAME_COUNT) / FPS)


@pytest.mark.parametrize("decoder", DECODERS, ids=DECODER_IDS)
def test_rgb_shape_and_frame_dimensions(synthetic_video, decoder):
    frames = _collect(synthetic_video, decoder)
    for frame in frames:
        assert frame.rgb.shape == (HEIGHT, WIDTH, 3)
    # Dimensions are constant across the whole sequence.
    assert {frame.rgb.shape for frame in frames} == {(HEIGHT, WIDTH, 3)}


@pytest.mark.parametrize("decoder", DECODERS, ids=DECODER_IDS)
def test_rgb_dtype_and_valid_colour_range(synthetic_video, decoder):
    for frame in _collect(synthetic_video, decoder):
        assert frame.rgb.dtype == np.uint8
        assert frame.rgb.ndim == 3 and frame.rgb.shape[-1] == 3
        assert int(frame.rgb.min()) >= 0
        assert int(frame.rgb.max()) <= 255


def test_frames_content_changes_in_order(synthetic_video):
    """Grey levels increase per frame, so mean brightness must increase."""
    means = [float(frame.rgb.mean()) for frame in iter_video_frames(synthetic_video)]
    assert means == pytest.approx(sorted(means), abs=2.0)
    assert means[-1] > means[0]


@pytest.mark.parametrize("decoder", DECODERS, ids=DECODER_IDS)
def test_missing_video_raises_immediately(tmp_path, decoder):
    missing = tmp_path / "does_not_exist.mp4"
    # Raised on call, before any iteration (not a lazy StopIteration).
    with pytest.raises(FileNotFoundError):
        decoder(missing)


@pytest.mark.parametrize("decoder", DECODERS, ids=DECODER_IDS)
def test_directory_path_raises_immediately(tmp_path, decoder):
    with pytest.raises(FileNotFoundError):
        decoder(tmp_path)


@pytest.mark.parametrize("payload", [b"this is not a video", b""], ids=["garbage", "empty"])
@pytest.mark.parametrize("decoder", DECODERS, ids=DECODER_IDS)
def test_corrupt_video_raises_value_error(tmp_path, payload, decoder):
    pytest.importorskip("av", reason="PyAV is required to attempt decoding")
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(payload)
    with pytest.raises(ValueError):
        list(decoder(corrupt))


def test_generator_iteration_protocol(synthetic_video):
    iterator = iter_video_frames(synthetic_video)
    assert iter(iterator) is iterator  # a proper iterator, not a list
    assert next(iterator).frame_index == 0
    assert next(iterator).frame_index == 1
    iterator.close()
    iterator.close()  # closing twice is harmless
    with pytest.raises(StopIteration):
        next(iterator)


def test_partial_consumption_then_close(synthetic_video):
    iterator = iter_video_frames(synthetic_video)
    first_two = [next(iterator).frame_index for _ in range(2)]
    assert first_two == [0, 1]
    iterator.close()  # must release resources without decoding the rest


def test_independent_iterators_interleave(synthetic_video):
    first = iter_video_frames(synthetic_video)
    second = iter_video_frames(synthetic_video)
    assert next(first).frame_index == 0
    assert next(second).frame_index == 0
    assert next(first).frame_index == 1
    assert next(second).frame_index == 1
    first.close()
    second.close()


def test_frames_are_not_accumulated_unnecessarily(monkeypatch):
    """iter_video_frames must stream lazily, one frame per next() call."""
    produced: list[int] = []

    def fake_decode(path: Path) -> Iterator[VideoFrame]:
        for index in range(5):
            produced.append(index)
            yield VideoFrame(
                frame_index=index,
                timestamp_s=index * 0.25,
                rgb=np.full((2, 2, 3), index, dtype=np.uint8),
            )

    monkeypatch.setattr(frames_module, "decode_frames", fake_decode)

    iterator = iter_video_frames(Path("ignored.mp4"))
    assert produced == []  # nothing decoded yet

    assert next(iterator).frame_index == 0
    assert produced == [0]  # exactly one frame produced per request

    assert next(iterator).frame_index == 1
    assert produced == [0, 1]

    iterator.close()
    assert produced == [0, 1]  # remaining frames are never decoded/held


def test_iter_video_frames_preserves_decoder_output(monkeypatch):
    """The frames.py wrapper must not alter indices, timestamps or RGB."""
    expected = [
        VideoFrame(
            frame_index=index,
            timestamp_s=0.1 + index * 0.5,
            rgb=np.full((4, 5, 3), 10 + index, dtype=np.uint8),
        )
        for index in range(3)
    ]
    monkeypatch.setattr(
        frames_module, "decode_frames", lambda path: iter(list(expected))
    )

    result = list(iter_video_frames(Path("ignored.mp4")))

    assert [f.frame_index for f in result] == [f.frame_index for f in expected]
    assert [f.timestamp_s for f in result] == [f.timestamp_s for f in expected]
    for actual, wanted in zip(result, expected):
        assert actual.rgb.shape == wanted.rgb.shape
        assert actual.rgb.dtype == wanted.rgb.dtype
        assert np.array_equal(actual.rgb, wanted.rgb)
