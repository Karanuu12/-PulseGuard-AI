# PulseGuard AI

rPPG-based physiological signal analysis for deepfake video detection.

A GDGC Innovation Team research prototype investigating whether remote photoplethysmography (rPPG) can provide complementary evidence of video manipulation. A detectable pulse does not prove authenticity; a missing pulse does not prove manipulation.

## Project status

**Development skeleton, not a working detector.** The initial API exposes a health check; the analysis modules define interfaces and assignments. No trained model or experimental accuracy is claimed.

## Architecture

```mermaid
flowchart TD
    A[Video upload] --> B[Timestamped decoder]
    B --> C[Face tracking and skin regions]
    C --> D[Regional RGB series]
    D --> E[GREEN / POS rPPG]
    E --> F[Signal and quality analysis]
    F --> G{Usable evidence?}
    G -->|No| H[Inconclusive]
    G -->|Yes| I[Features and experimental ML]
    I --> J[Explainable report]
```

## Repository layout

| Path | Purpose |
|---|---|
| pulseguard/video_processing | Timestamp-aware decoding |
| pulseguard/face_detection | Facial landmarks and ROI measurements |
| pulseguard/signal_processing | Preprocessing, rPPG and frequency analysis |
| pulseguard/ml | Features, training and evaluation |
| backend | FastAPI application |
| frontend | Planned React/TypeScript dashboard |
| datasets, models, experiments, notebooks | Local research assets and documentation |
| tests | Automated checks |
| docs | Architecture, research, assignments and roadmap |

## Setup (Python 3.11)

Windows PowerShell:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
python -m uvicorn backend.main:app --reload
```

macOS/Linux:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
python -m uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000/health or /docs. Optional groups: `vision`, `research`; install with `python -m pip install -e ".[dev,vision,research]"` when needed. Vision dependencies and model assets need platform compatibility checks.

## Team workflow

Read [roles](docs/team_roles.md), [roadmap](docs/roadmap.md), [architecture](docs/architecture.md), [research](docs/research.md), [computer vision](docs/computer_vision.md), and [contributing](CONTRIBUTING.md). Never upload private faces, raw datasets, API keys or model binaries to this public repository.

## Research boundaries

Validate pulse extraction against reference measurements first; then evaluate classification with source/identity-disjoint splits, manipulation-matched controls and independent datasets. This is not a medical device or definitive authenticity verifier.
