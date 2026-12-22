# Metadata Extraction Results — Sample Videos

Actual metadata extracted from the three sample videos in
`Sample_Video/Original_Video/`. No values were invented: every number
below was read from the files (container/stream headers plus a full
decode pass counting frames and presentation timestamps).

## Extraction method and an implementation caveat

The intended entry point is `inspect_video()` in
`pulseguard/video_processing/metadata.py`. **That function is currently an
unimplemented stub** — calling it raises:

```
NotImplementedError: Member 2: implement metadata inspection
```

Therefore `inspect_video()` itself could not be used to produce the
results below (recorded as the extraction status for each video). To
still report actual metadata without modifying `metadata.py`, the same
underlying library the project uses for decoding — **PyAV (FFmpeg),
version 19.1.0 on Python 3.12.10** (the `vision` extra pins `av>=12`) —
was used directly: header fields were read from the container/video
stream, and timing fields were verified by decoding every frame and
examining its `pts × time_base` timestamps. Implementing `inspect_video()`
to return these same fields is the obvious follow-up.

### Commands used

Attempted project entry point (fails, see above):

```powershell
python -c "from pathlib import Path; from pulseguard.video_processing.metadata import inspect_video; print(inspect_video(Path('Sample_Video/Original_Video/Video1.mp4')))"
```

Direct PyAV extraction actually used (repeated per file; frame/PTS loop
abbreviated to the essential operations):

```python
import av
from pathlib import Path

path = Path("Sample_Video/Original_Video/Video1.mp4")  # likewise Video2/Video3
container = av.open(str(path))
stream = container.streams.video[0]

container.duration / 1e6          # duration, seconds
stream.codec_context.name         # codec
stream.codec_context.width        # width
stream.codec_context.height       # height
stream.average_rate               # nominal/average FPS (fraction)
stream.base_rate                  # base FPS (fraction)
stream.frames                     # frame count from stream metadata
stream.time_base                  # PTS time scale

timestamps = [float(f.pts * f.time_base) for f in container.decode(stream)]
# decoded_frame_count = len(timestamps); intervals = successive differences
```

## Per-video results

### Video1.mp4

| Field | Value |
|---|---|
| Filename | Video1.mp4 |
| File size | 19,154,127 bytes |
| Duration (container) | 10.88 s |
| Resolution | 3840 × 2160 |
| Width | 3840 px |
| Height | 2160 px |
| Nominal FPS | 25 (`average_rate` = `base_rate` = `guessed_rate` = 25/1) |
| Average FPS | 25.0 (header; also (272−1)/(10.84−0.00) = 25.0 from timestamps) |
| Frame count | 272 (stream metadata `frames` = 272; independently decoded = 272) |
| Codec | h264 |
| Container metadata | `major_brand=mp42`, `minor_version=0`, `compatible_brands=mp42mp41isomavc1` |
| Timing information | `time_base` = 1/25; first PTS 0.00 s; last PTS 10.84 s; PTS span 10.84 s; 0 frames missing PTS |
| Frame intervals | mean 0.04 s, min/max 0.04 s, std ≈ 4.7×10⁻¹⁶ s (floating-point representation only); single unique interval: 0.04 s × 271 |
| Timing classification | **Constant** — every actual PTS interval is exactly 0.04 s |
| Extraction status | `inspect_video()`: FAILED (`NotImplementedError` stub). Direct PyAV: OK |

### Video2.mp4

| Field | Value |
|---|---|
| Filename | Video2.mp4 |
| File size | 2,973,343 bytes |
| Duration (container) | 8.96 s |
| Resolution | 1280 × 720 |
| Width | 1280 px |
| Height | 720 px |
| Nominal FPS | 25 (`average_rate` = `base_rate` = `guessed_rate` = 25/1) |
| Average FPS | 25.0 (header; also (224−1)/(8.92−0.00) = 25.0 from timestamps) |
| Frame count | 224 (stream metadata `frames` = 224; independently decoded = 224) |
| Codec | h264 |
| Container metadata | `major_brand=mp42`, `minor_version=0`, `compatible_brands=mp42mp41isomavc1` |
| Timing information | `time_base` = 1/25; first PTS 0.00 s; last PTS 8.92 s; PTS span 8.92 s; 0 frames missing PTS |
| Frame intervals | mean 0.04 s, min/max 0.04 s, std ≈ 3.1×10⁻¹⁶ s (floating-point representation only); single unique interval: 0.04 s × 223 |
| Timing classification | **Constant** — every actual PTS interval is exactly 0.04 s |
| Extraction status | `inspect_video()`: FAILED (`NotImplementedError` stub). Direct PyAV: OK |

### Video3.mp4

| Field | Value |
|---|---|
| Filename | Video3.mp4 |
| File size | 14,352,909 bytes |
| Duration (container) | 13.72 s |
| Resolution | 3840 × 2160 |
| Width | 3840 px |
| Height | 2160 px |
| Nominal FPS | 25 (`average_rate` = `base_rate` = `guessed_rate` = 25/1) |
| Average FPS | 25.0 (header; also (343−1)/(13.68−0.00) = 25.0 from timestamps) |
| Frame count | 343 (stream metadata `frames` = 343; independently decoded = 343) |
| Codec | h264 |
| Container metadata | `major_brand=mp42`, `minor_version=0`, `compatible_brands=mp42mp41isomavc1` |
| Timing information | `time_base` = 1/25; first PTS 0.00 s; last PTS 13.68 s; PTS span 13.68 s; 0 frames missing PTS |
| Frame intervals | mean 0.04 s, min/max 0.04 s, std ≈ 5.8×10⁻¹⁶ s (floating-point representation only); single unique interval: 0.04 s × 342 |
| Timing classification | **Constant** — every actual PTS interval is exactly 0.04 s |
| Extraction status | `inspect_video()`: FAILED (`NotImplementedError` stub). Direct PyAV: OK |

## Comparison table

| Field | Video1.mp4 | Video2.mp4 | Video3.mp4 |
|---|---|---|---|
| Duration | 10.88 s | 8.96 s | 13.72 s |
| Resolution | 3840 × 2160 | 1280 × 720 | 3840 × 2160 |
| Width × Height | 3840 × 2160 | 1280 × 720 | 3840 × 2160 |
| Nominal FPS | 25 | 25 | 25 |
| Average FPS | 25.0 | 25.0 | 25.0 |
| Frame count | 272 | 224 | 343 |
| Codec | h264 | h264 | h264 |
| `time_base` | 1/25 | 1/25 | 1/25 |
| First → last PTS | 0.00 → 10.84 s | 0.00 → 8.92 s | 0.00 → 13.68 s |
| PTS intervals | all 0.04 s | all 0.04 s | all 0.04 s |
| Timing classification | Constant | Constant | Constant |
| Extraction status | PyAV OK; `inspect_video()` stub error | PyAV OK; `inspect_video()` stub error | PyAV OK; `inspect_video()` stub error |

Notes on availability: none of the requested fields were unavailable via
direct PyAV extraction — frame count was present in stream metadata *and*
confirmed by decoding, and average FPS was available both as a header rate
and from the timestamps. (PyAV's container `metadata` dict does not expose
a `format_name` entry, so no container format name is claimed beyond the
`.mp4` filenames and the `mp42` major brand above.) Container duration
equals `frame_count / 25` in each case (e.g. 272/25 = 10.88 s), and the
last PTS is one interval (0.04 s) before the container duration, as
expected for frames starting at t = 0.

## Why actual timestamps can differ from nominal-FPS timing

Nominal FPS is a single label — an average or target rate stored in the
headers. Actual timing is the per-frame presentation timestamp,
`t = pts × time_base`. Assuming `tₙ = n / FPS_nominal` is only valid when
frames really are evenly spaced. Timestamps can differ from that assumption
because of:

- **Variable frame rate (VFR):** cameras and screen recorders may vary the
  interval (for example adapting to light or dropping frames under load),
  so intervals alternate instead of staying equal.
- **Dropped or duplicated frames:** a gap (or repeated timestamp step)
  shifts all later index-based times, while PTS keeps the true timeline.
- **Rate labelling vs. reality:** “30 fps” material is often really
  30000/1001 ≈ 29.97 fps; using 30 accumulates drift (after 300 frames the
  error is ≈ 0.3 s).
- **Time-base quantisation and start offsets:** PTS values are integers in
  units of `time_base` (here 1/25 s); container edit lists/start times can
  also offset the first frame so PTS does not begin at exactly 0.

The three sample videos happen to be perfectly regular (single 0.04 s
interval throughout), so for *these files* nominal and actual timing
coincide exactly. That is a property of these files, not a guarantee for
other videos — which is why PulseGuard's decoder uses `pts × time_base`
per frame and refuses to fabricate timestamps, instead of assuming
`index / FPS`.

## Relevance to PulseGuard AI

- **Sampling rate for rPPG:** at 25 fps the Nyquist limit is 12.5 Hz,
  comfortably above pulse fundamentals (heart rate 60–180 BPM ≈ 1–3 Hz;
  frequency Hz = BPM/60), so these videos' timing supports pulse-frequency
  analysis — *if* the true 25 fps (or the real timestamps) is used. Assuming
  a wrong FPS scales the estimated frequency and BPM by the same ratio.
- **Timestamp validity:** all frames have PTS and strictly increasing
  timestamps starting at 0.00 s, satisfying the `VideoFrame`/`RGBTimeSeries`
  contract requirements; no missing-timestamp handling is triggered by
  these files.
- **Spatial detail vs. cost:** Video1/Video3 are 4K (3840×2160) while Video2
  is 720p (1280×720). Higher resolution gives more pixels per facial region
  (stabler regional RGB means) but roughly 9× the pixels per frame to decode
  and process compared with 720p; resolution must therefore be part of any
  processing-time/memory estimate.
- **Predictable workloads:** duration × FPS predicts frame counts exactly
  here (272/224/343), which sequential, generator-based decoding handles
  without loading the (up to ≈ 19 MB compressed, gigabytes raw) videos
  into memory.
- **Codec:** all three are H.264, decodable by the project's PyAV/FFmpeg
  pipeline; metadata inspection should still validate codec/duration/
  dimensions and reject undecodable files before decoding begins.

## Errors encountered

1. `inspect_video()` (all three files):
   `NotImplementedError: Member 2: implement metadata inspection` —
   `metadata.py` is a stub; see “Extraction method” above. No metadata was
   obtained *through that function*.
2. No other extraction errors: all three files opened, all frames decoded,
   and no frame was missing a PTS. The only reported anomalies are the
   negligible interval standard deviations (≈10⁻¹⁶ s), which are binary
   floating-point representation noise around the exact 0.04 s interval,
   not timing jitter.
