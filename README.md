# Driver Fatigue Detection

An end-to-end computer vision project for driver fatigue detection. The repository includes dataset manifest construction, PyTorch image-state classification, evaluation reports, MediaPipe facial landmark features, temporal fatigue scoring, realtime webcam inference, and a Streamlit demo.

## Highlights

- Eye-state classification with `MobileNetV3-Small`, `ResNet18`, or a small CNN.
- Realtime facial feature extraction with OpenCV and MediaPipe Face Mesh.
- Fatigue scoring with EAR, MAR, PERCLOS, continuous eye-closure duration, yawning frequency, and head-pose state.
- Training reports with classification metrics and confusion matrix.
- GitHub-ready project structure for resume and portfolio presentation.

## Project structure

```text
driver-fatigue-detection/
├── app/streamlit_app.py
├── configs/
│   ├── eye_mobilenet.yaml
│   └── fatigue_rules.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
├── docs/
│   ├── DATASETS.md
│   └── RESUME.md
├── outputs/
│   ├── checkpoints/
│   └── reports/
└── src/
    ├── data/
    ├── models/
    ├── evaluate.py
    ├── fatigue_logic.py
    ├── realtime_demo.py
    ├── train.py
    └── vision_features.py
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset preparation

Put eye images into this layout:

```text
data/raw/eye/
├── closed/
└── open/
```

Build a manifest:

```bash
python -m src.data.build_manifest --data-root data/raw/eye --classes closed open --output data/processed/eye_manifest.csv
```

More dataset notes are in [docs/DATASETS.md](docs/DATASETS.md).

You can also collect webcam samples:

```bash
python -m src.data.capture_samples --output-dir data/raw/eye/open --max-samples 300
python -m src.data.capture_samples --output-dir data/raw/eye/closed --max-samples 300
```

## Train

```bash
python -m src.train --config configs/eye_mobilenet.yaml
```

The best checkpoint is saved to:

```text
outputs/checkpoints/eye_state_best.pt
```

## Evaluate

```bash
python -m src.evaluate --config configs/eye_mobilenet.yaml --checkpoint outputs/checkpoints/eye_state_best.pt
```

Reports are saved under:

```text
outputs/reports/
```

## Realtime demo

The realtime demo does not require a trained model. It uses MediaPipe landmarks and temporal rules.

```bash
python -m src.realtime_demo --config configs/fatigue_rules.yaml
```

Press `q` to quit.

## Streamlit demo

```bash
streamlit run app/streamlit_app.py
```

## Method

The project uses two complementary approaches:

1. A learning-based classifier for image-level states such as open eye / closed eye.
2. A rule-based temporal fatigue module for realtime driver-state estimation.

The temporal module computes:

- `EAR`: eye aspect ratio
- `MAR`: mouth aspect ratio
- `PERCLOS`: percentage of eye closure in a sliding window
- continuous eye-closure duration
- yawning event frequency
- head-down ratio estimated from face landmarks

The final fatigue score is:

```text
score = 0.45 * PERCLOS
      + 0.25 * yawn_score
      + 0.20 * head_pose_score
      + 0.10 * blink_abnormal_score
```

## Resume

Resume-ready bullets are provided in [docs/RESUME.md](docs/RESUME.md).

## Privacy

Do not commit raw face images or videos to a public repository. Keep datasets local and only upload code, configs, metrics, model cards, and anonymized examples.
