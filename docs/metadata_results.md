# Metadata Extraction Results - Sample Videos

Actual metadata extracted with `inspect_video()` in `pulseguard/video_processing/metadata.py` (PyAV/FFmpeg) from the three files in `Sample_Video/Original_Video/`. No values were invented: duration is container-declared, nominal FPS is the header `average_rate`, and average FPS / timing classification come from an observed pass over actual per-frame presentation timestamps (`pts * time_base`). Unavailable fields would be reported as `None`/`unknown`, not fabricated.

Command used per file:

```powershell
python -m pulseguard.video_processing.metadata Sample_Video/Original_Video/Video<N>.mp4
```

| File | Size (bytes) | Duration (container) | Resolution | WxH | Nominal FPS | Average FPS (observed PTS) | Frame count | Codec | time_base | PTS range | Frames with PTS / decoded | Timing | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Video1.mp4 | 19,154,127 | 10.88 s | 3840x2160 | 3840x2160 | 25.0 | 25.0 | 272 | h264 | 1/25 | 0.0 to 10.84 s | 272/272 | constant | ok |
| Video2.mp4 | 2,973,343 | 8.96 s | 1280x720 | 1280x720 | 25.0 | 25.0 | 224 | h264 | 1/25 | 0.0 to 8.92 s | 224/224 | constant | ok |
| Video3.mp4 | 14,352,909 | 13.72 s | 3840x2160 | 3840x2160 | 25.0 | 25.0 | 343 | h264 | 1/25 | 0.0 to 13.68 s | 343/343 | constant | ok |

Notes:
- Frame count source for all three: container header, independently confirmed by the decoded-frame count in the PTS scan.
- All three are constant-timing (every PTS interval equals the mean interval within float representation noise); this is a property of these files, not a guarantee for other videos.
- Container `format` (PyAV): Video1.mp4 = mov,mp4,m4a,3gp,3g2,mj2, Video2.mp4 = mov,mp4,m4a,3gp,3g2,mj2, Video3.mp4 = mov,mp4,m4a,3gp,3g2,mj2.
- Timestamps are preserved as stored (not rebased); here the first PTS is 0.0 s for each file.

## Errors encountered

None during this extraction: all three files opened, had a video stream, and every decoded frame carried a finite, strictly increasing PTS.
