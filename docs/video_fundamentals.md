# PG-W01-M2-01 — Digital Video Fundamentals

Technical notes supporting the video-processing stage of PulseGuard AI.
These notes explain the concepts needed to decode a video into a sequence
of timestamped RGB frames reliably, and why that sequence matters for
later remote photoplethysmography (rPPG) analysis.

**Relation to PulseGuard AI in one paragraph.** PulseGuard AI reads a face
video frame by frame, measures colour in facial regions over time, and
analyses the resulting time series. Everything in that chain depends on
the video fundamentals below: pixels and RGB channels define *what* is
measured, frame timestamps define *when* it was measured, and sequential,
memory-efficient decoding defines *how* large videos are processed without
loading them wholly into memory.

---

## 1. Digital video

**Definition.** A digital video is a time-ordered sequence of still images
(frames), encoded efficiently in a file and displayed or processed fast
enough that the visual system perceives continuous motion.

Two ingredients must not be confused:

| Term | Meaning | Example |
|---|---|---|
| **Container** | File format that wraps streams and metadata | MP4, WebM, MOV, MKV |
| **Codec** | Algorithm that compresses/decompresses a stream | H.264, H.265 (HEVC), VP9, AV1 |

An `.mp4` file is not itself a codec; it usually *contains* an H.264 video
stream plus possibly an audio stream. A decoder must therefore handle
“container → stream → codec → raw frames”, which is what libraries such as
PyAV (FFmpeg bindings) do.

**Numerical example.** A 60-second clip recorded at 30 frames per second
contains

```
60 s × 30 frames/s = 1,800 frames.
```

## 2. Video frames

**Definition.** A *frame* is one still image in the sequence. Frames that
expose the scene at slightly different instants are presented in order,
and motion is inferred from the changes between consecutive frames.

Each decoded frame ideally carries two pieces of information:

- its **image data** (pixels, §5), and
- its **presentation timestamp**: the instant in the video timeline at
  which it should be shown (§9).

In PulseGuard AI this pair is represented by the `VideoFrame` contract
(`pulseguard/contracts.py`): `frame_index`, `timestamp_s`, and `rgb`.

## 3. Frame rate (FPS)

**Definition.** *Frames per second* (FPS) is the rate at which frames are
presented:

```
FPS = number of frames / duration in seconds
frame interval Δt = 1 / FPS
```

**Numerical examples.**

| FPS | Interval between frames |
|---|---|
| 15 fps | 66.7 ms |
| 24 fps | 41.7 ms |
| 25 fps | 40.0 ms |
| 30 fps | 33.3 ms |
| 60 fps | 16.7 ms |

A 1,800-frame clip lasting 60 s has an *average* rate of 30 fps — but, as
§10 explains, that average does not guarantee that frames are evenly
spaced.

## 4. Resolution

**Definition.** *Resolution* is the number of pixels in a frame, written
as width × height (for example 1280 × 720).

```
pixel count = width × height
```

| Name | Width × height | Pixels |
|---|---|---|
| VGA | 640 × 480 | 307,200 |
| HD (720p) | 1280 × 720 | 921,600 |
| Full HD (1080p) | 1920 × 1080 | 2,073,600 |
| 4K UHD | 3840 × 2160 | 8,294,400 |

Resolution limits spatial detail: a face occupying a small part of a
low-resolution frame leaves fewer pixels per facial region, so regional
colour averages (§7) become noisier.

## 5. Pixels

**Definition.** A *pixel* (picture element) is the smallest addressable
sample in a frame, located by its column (`x`, across) and row (`y`,
down). Each pixel stores colour values — in this project, three 8-bit
numbers, one per RGB channel (§7).

An 8-bit channel takes integer values **0–255**, so 8 bits per channel ×
3 channels = 24 bits, i.e. about 16.7 million possible colours per pixel
(256³ = 16,777,216).

**Raw frame size.** For an uncompressed 8-bit RGB frame:

```
bytes per frame = width × height × channels × bytes per channel
```

Examples:

| Frame | Calculation | Size |
|---|---|---|
| 720p RGB | 1280 × 720 × 3 × 1 | 2,764,800 B ≈ 2.6 MiB |
| 1080p RGB | 1920 × 1080 × 3 × 1 | 6,220,800 B ≈ 5.9 MiB |

A single 1080p frame is only a few megabytes, but a minute of 1080p30
video is 6,220,800 × 1,800 ≈ **11.2 GB raw** — which is why videos are
compressed (§12) and decoded sequentially (§13–14) rather than loaded
into memory at once.

## 6. NumPy image arrays

**Definition.** When a frame is decoded in Python it is commonly held as a
NumPy array of shape `(height, width, channels)` with dtype `uint8`.
Indexing is `[row, column, channel]`, i.e. `[y, x, c]`:

```python
import numpy as np

frame = np.zeros((720, 1280, 3), dtype=np.uint8)  # H x W x C
frame[100, 200]        # pixel at row 100, column 200 -> array([0, 0, 0])
frame[100, 200, 0]     # its red channel value (0-255)
frame.mean(axis=(0, 1))  # mean R, G, B over the whole frame
```

Key properties for later processing:

- **Order matters.** `axis=(0, 1)` averages over rows and columns for each
  channel; confusing axes silently mixes spatial and channel dimensions.
- **Averages are fractional.** `mean()` returns floats (e.g. `147.7`)
  even though stored samples are integers.
- **Memory is proportional to shape**, so all frames of a long video held
  simultaneously would be prohibitively large (§14).

## 7. RGB colour channels

**Definition.** In the RGB colour model each pixel is a triple
`(R, G, B)` of intensities, conventionally scaled 0–255 in 8-bit images.
The triple that the eye/camera interprets as skin tone, background, etc.
is just three numbers per pixel.

For PulseGuard AI the important consequence is that a *region-average
colour* — the mean of `(R, G, B)` over many pixels of a facial region — is
a three-channel measurement per instant, giving a small multivariate time
series rather than a single brightness value.

```python
patch = frame[200:300, 300:400]      # a 100 x 100 pixel region
mean_rgb = patch.mean(axis=(0, 1))   # -> array([R, G, B]) for this frame
```

Averaging many pixels reduces random per-pixel noise (each region mean
over 10,000 pixels is far stabler than any single pixel), which is
essential because the colour fluctuations of interest in rPPG are very
small compared with ordinary lighting and motion changes (§16).

## 8. BGR versus RGB in OpenCV

**Definition.** OpenCV historically stores colour frames in **BGR** order
(blue, green, red), whereas most other tools — browsers, PyAV's `rgb24`
frames, and MediaPipe — use **RGB** order (red, green, blue).

| Channel index | 0 | 1 | 2 |
|---|---|---|---|
| RGB | Red | Green | Blue |
| BGR (OpenCV default) | Blue | Green | Red |

The green channel is index 1 in both conventions, but red and blue are
swapped. Code that assumes RGB while reading OpenCV BGR data will
silently swap the red and blue measurements.

```python
import cv2

img_bgr = cv2.imread("frame.png")              # OpenCV: B, G, R
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # explicitly convert
```

**PulseGuard AI convention.** PulseGuard decodes with PyAV to `rgb24`, so
frames are already in RGB order and no conversion is applied. The
important rule is consistency: every downstream stage (ROI extraction,
rPPG methods that weight channels differently, plotting) must agree on
which index is red.

## 9. Frame timestamps

**Definition.** A frame's *presentation timestamp* (PTS) is the instant,
in seconds on the video timeline, at which the frame should be presented.
In compressed files it is stored as an integer `pts` multiplied by a
rational `time_base`:

```
timestamp_s = pts × time_base
```

For example, with `time_base = 1/90000`, a frame with `pts = 3600` has
`timestamp_s = 3600 / 90000 = 0.04 s`.

**Worked example (PulseGuard sample video).** Decoding
`Sample_Video/Original_Video/Video2.mp4` gives timestamps
0.00 s, 0.04 s, 0.08 s, 0.12 s, 0.16 s, … — an even 25 fps spacing
(Δt = 0.04 s). Real files are not always this regular (§10).

Two rules follow from the PulseGuard contracts:

1. Timestamps must be **finite** and **strictly increasing** — equal or
   out-of-order timestamps would make a time series ill-defined
   (`RGBTimeSeries` enforces this).
2. Missing timestamps must **never be invented** from frame index or
   nominal FPS; the decoder raises an error instead (§15).

## 10. Constant versus variable frame rate

**Definitions.**

- **Constant frame rate (CFR):** frames are intended at a fixed interval
  (e.g. exactly every 1/30 s).
- **Variable frame rate (VFR):** intervals between frames vary, for
  example because a phone camera adapts to light, drops frames under load,
  or a screen recording is event-driven.

| Property | CFR | VFR |
|---|---|---|
| Frame intervals | (Nearly) equal | Unequal |
| `timestamp ≈ index / FPS` | Approximately true | Often false |
| Sample count in 60 s at “30 fps” | ≈ 1,800 | May be ≠ 1,800 |
| Safe analysis method | Index-based timing *may* work | Must use real timestamps |

**Numerical example.** Suppose a nominally 30 fps VFR clip has frames at
t = 0.000, 0.033, 0.071, 0.100, 0.167 s (note the gap before the last
frame). Assuming `t = index/30` would place the last frame at 0.133 s —
an error of 34 ms, about one whole frame interval. Timing-based analysis
must therefore read the stored timestamps, not assume them.

## 11. Video codecs

**Definition.** A *codec* (coder–decoder) compresses a raw video stream
for storage/transmission and decompresses it back to frames. Modern
codecs (H.264, H.265/HEVC, VP9, AV1) exploit:

- **Spatial redundancy** — neighbouring pixels inside one frame are
  similar (transform coding, e.g. DCT on blocks);
- **Temporal redundancy** — consecutive frames are similar (motion
  compensation: store movement vectors plus a small residual).

Decoding is the inverse operation and must be performed frame by frame;
the compressed file size is typically one to two orders of magnitude
smaller than the raw size computed in §5 (a 19 MB sample MP4 decodes to
gigabytes of raw frames).

## 12. Video compression

**Definition.** *Compression* is the reduction of data size achieved by
the codec. Most everyday codecs are **lossy**: they quantise values,
discard chroma detail (e.g. 4:2:0 chroma subsampling stores one colour
sample per 2×2 block of brightness samples), and reconstruct
*approximate* pixels.

Consequences relevant to measurement:

- Small colour fluctuations can be smoothed away or distorted by
  quantisation (§16).
- Frame types differ: **I-frames** are self-contained; **P/B-frames**
  predict from neighbours. B-frames also mean compressed order differs
  from presentation order, so a decoder must reorder frames into
  presentation (timestamp) order before yielding them.
- Compression artefacts (blocking, ringing) are largest around edges and
  fast motion — often exactly where a moving face is.

## 13. Sequential frame extraction

**Definition.** *Sequential decoding* reads frames in presentation order,
one after another, converting each compressed frame to pixels as it is
needed and discarding it (or keeping only derived measurements) before
moving on.

```
compressed stream ──▶ decode frame 0 ──▶ process ──▶ discard
                  └─▶ decode frame 1 ──▶ process ──▶ discard
                  └─▶ decode frame 2 ──▶ process ──▶ …
```

PulseGuard AI obtains this from PyAV via `iter_video_frames()`:

```python
from pulseguard.video_processing.frames import iter_video_frames

for frame in iter_video_frames(video_path):
    print(frame.frame_index, frame.timestamp_s, frame.rgb.shape)
```

Sequential access matches both the container format (frames are stored
to be decoded in order) and time-series analysis (samples must be
processed in time order).

## 14. Memory-efficient generators

**Definition.** A *generator* produces values one at a time, on demand,
instead of building a complete list first. Only one frame exists at a
time, so memory use is O(frame size), independent of video length.

**Numerical example.** Holding a 5-minute 1080p30 video entirely as raw
frames would need roughly

```
6,220,800 bytes/frame × 30 frames/s × 300 s ≈ 56 GB,
```

whereas streaming the same video needs only one frame at a time
(≈ 6 MB) plus per-frame derived measurements. Materialising everything
with `list(...)` defeats this; iterating (and using e.g. `itertools.islice`
for previews) preserves it:

```python
import itertools
from pulseguard.video_processing.frames import iter_video_frames

first_five = list(itertools.islice(iter_video_frames(path), 5))  # preview only
```

A second benefit is *early termination*: previews, validation passes, or
fatal decode errors can stop processing without decoding the remainder.
When iteration stops early, the generator must be closed so the decoder
releases file/codec resources.

## 15. Nominal FPS versus actual frame timestamps

**Nominal FPS** is a label: the rate the camera or container *claims*
(e.g. “30 fps”), often an average or a target. **Actual frame timestamps**
are the per-frame presentation times stored in the file (§9). They can
differ because of VFR recording (§10), dropped frames, encoder buffering,
or container start offsets.

| | Nominal FPS | Actual timestamps |
|---|---|---|
| Source | Metadata / camera mode | Per-frame PTS in the stream |
| Granularity | One average number | One value per frame |
| Assumes | Even spacing | Nothing — measured timing |
| Risk if misused | Wrong sampling-rate and frequency estimates | Correct timing, if present |

**Why it matters quantitatively.** Temperature-like reasoning does not
apply here, but timing errors map directly into frequency errors. If a
clip is *assumed* to be 30 fps but actually spans 2% fewer frames per
second, every frequency estimated from sample indices is off by 2%:
a heart-rate estimate near 72 BPM would be biased by roughly 1.4 BPM.
Variable spacing is worse than a constant bias — it is *jitter*, which
smears spectral peaks (§17).

PulseGuard's policy is therefore:

- compute `timestamp_s = pts × time_base` per frame;
- never fabricate a missing timestamp from the index or nominal FPS;
- reject non-finite or non-increasing timestamps rather than repairing
  them silently.

## 16. How motion, lighting and compression affect RGB measurements

Even a correctly decoded video can produce misleading RGB time series.

| Factor | Mechanism | Effect on regional RGB |
|---|---|---|
| **Motion** | Face moves relative to a fixed region; different skin/background pixels enter the average; motion blur mixes pixels | Slow drift and spikes, often far larger than physiological signals; region tracking (face landmarks) mitigates but does not eliminate |
| **Lighting** | Auto-exposure/auto-white-balance changes gain; shadows, flicker (e.g. mains-frequency light), specularity | Global brightness/colour shifts applied to all channels; can mimic or mask slow rhythms |
| **Compression** | Quantisation, chroma subsampling, block artefacts; bitrate adapting to motion | Smoothed or posterised colour steps; small fluctuations distorted or erased; artefacts concentrated at moving edges |

**Practical implication.** These effects can dominate the subtle colour
changes associated with blood-volume pulsation. A periodic component in
an RGB trace is therefore *not by itself* proof of a heartbeat, and rigid
head motion or periodic lighting flicker can create convincing but
spurious rhythms. Post-processing (region tracking, detrending, quality
metrics, cross-region coherence checks) exists precisely because raw RGB
variation is ambiguous.

## 17. Why accurate timestamps are necessary

rPPG analysis treats regional RGB as a sampled time series `x(t)` and
looks for a periodic component at the pulse frequency. That requires
knowing *when* each sample was taken:

1. **Sampling rate.** Analysis must know the effective sampling rate
   (frames whose timestamps span the recording). A common rule of thumb
   is the Nyquist criterion: to represent a frequency up to `f_max`
   without aliasing, sampling must exceed `2 × f_max`.
2. **Uneven spacing.** With VFR material the samples are not on a regular
   grid; frequency methods must either use the real timestamps (e.g.
   resampling/interpolation onto a grid, or non-uniform spectral methods)
   or accept timing-induced distortion.
3. **Phase integrity.** Shifting a sample by one frame at 30 fps shifts
   its phase at a 1.2 Hz pulse frequency by 360° × 1.2 × (1/30) ≈ 14.4°.
   Accumulated jitter degrades averaging across beats and across facial
   regions, which must be compared at the *same* instants.

### Pulse frequency and heart rate

Heart rate is conventionally reported in beats per minute (BPM). The
corresponding frequency in hertz (one cycle = one beat) is:

```
Pulse frequency (Hz) = Heart rate (BPM) / 60
```

**Derivation.** BPM counts beats per 60-second minute. Dividing by 60
converts “beats per minute” to “beats per second”, and one beat per
second is 1 Hz.

**Numerical examples.**

| Heart rate | Pulse frequency | Period of one beat |
|---|---|---|
| 40 BPM | 40/60 ≈ 0.67 Hz | 1.50 s |
| 60 BPM | 60/60 = 1.00 Hz | 1.00 s |
| 72 BPM | 72/60 = 1.20 Hz | 0.83 s |
| 100 BPM | 100/60 ≈ 1.67 Hz | 0.60 s |
| 180 BPM | 180/60 = 3.00 Hz | 0.33 s |

The inverse conversion is `Heart rate (BPM) = pulse frequency (Hz) × 60`.
Typical resting rates (≈ 60–100 BPM) therefore correspond to roughly
1.0–1.7 Hz, comfortably below the Nyquist limit of even a 15 fps video
(7.5 Hz) — *provided the timestamps/frame rate used in the analysis are
the actual ones* (§15). A wrong assumed FPS scales the estimated
frequency by the same ratio, e.g. treating a 25 fps clip as 30 fps
inflates the estimated pulse frequency, and hence BPM, by 30/25 = 1.2×
(a true 72 BPM would report as ≈ 86 BPM).

## 18. Why consecutive frames are important

A time series only represents a signal if its samples are consecutive
instants of the *same* measurement:

- **Continuity of phase.** Periodic analysis (filtering, FFT-style
  methods) assumes each sample follows the previous one. A dropped,
  duplicated, or reordered frame introduces a phase jump or gap that
  spreads spectral energy and can create false peaks.
- **Comparability.** All facial regions must be measured on the *same*
  frame (same timestamp) so that channel/region combinations refer to one
  instant; per-frame processing guarantees this.
- **Change detection.** Motion, compression recovery after scene changes,
  and tracking updates are all defined relative to the previous frame.
- **Gap honesty.** If frames are missing, the correct response is to
  record the gap in the timestamps (or reject the sequence), not to
  pretend the samples are evenly spaced (§§10, 15).

This is why PulseGuard's contracts require strictly increasing
timestamps, and why the decoder yields frames in presentation order with
their original indices preserved.

## 19. Caveats

- **RGB variation ≠ heartbeat proof.** Colour fluctuations in a video can
  arise from motion, lighting, compression, or sensor noise (§16).
  Detecting a periodicity near 1–2 Hz in an RGB trace is, at most,
  *evidence consistent with* a pulse signal after confounders are checked
  — it does not by itself prove heartbeat activity.
- **RGB variation ≠ authenticity proof.** Nothing in frame-level RGB
  statistics alone establishes that a video is genuine or manipulated;
  that question requires dedicated forensic analysis beyond this module.
- **Timestamps are metadata, not ground truth.** PTS values describe the
  intended presentation timeline of the file; whether they faithfully
  reflect the original camera timing depends on the recording device and
  any subsequent re-encoding.

## Summary

| Concept | One-line takeaway |
|---|---|
| Digital video | Time-ordered frames in a container, compressed with a codec |
| Frame / pixel | One image; one spatial sample with RGB values 0–255 |
| Resolution / FPS | Pixels per frame; frames per second (average) |
| NumPy array | `(H, W, 3)` `uint8` image; region means give RGB samples |
| RGB vs BGR | Channel order differs (OpenCV BGR); consistency is essential |
| Timestamps | `pts × time_base` per frame; finite, strictly increasing |
| CFR vs VFR | Fixed vs varying intervals; VFR forbids index-based timing |
| Codecs/compression | Lossy storage exploits spatial/temporal redundancy |
| Sequential + generators | One frame at a time: O(frame) memory, early exit possible |
| Nominal vs actual | Labels can mislead; per-frame PTS is the timing authority |
| Pulse frequency | Hz = BPM / 60 (72 BPM = 1.2 Hz) |
| Confounders | Motion, lighting and compression can dominate RGB traces |
