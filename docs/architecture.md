# Architecture
Use one Python research package and a separate application layer. Decode sequentially; do not retain all frames. RGBTimeSeries is the shared boundary between vision and DSP. Timestamps must be actual presentation times, in seconds. Missing regions are marked invalid; never replace them with fake zero measurements.

The first milestone is a validated physiological analyzer; classification is a separate research stage. Backend jobs should run in a dedicated bounded worker, with server-side file limits, generated paths, access control, timeouts and deletion. No upload endpoint should be released before these are tested.

Quality gate: reject untrackable, low-quality and inconsistent inputs. An inconclusive outcome is not an error. Final API/result schema requires review before UI integration.
