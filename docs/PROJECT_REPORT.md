# Project Report

## Background

Driver fatigue is a common safety risk in long-distance and night driving scenarios. This project upgrades a MATLAB webcam-based eye-state prototype into a Python end-to-end computer vision system. The system covers dataset construction, image-state classification, realtime facial landmark extraction, temporal fatigue scoring, and portfolio-ready documentation.

## Objectives

- Build a reproducible dataset pipeline for open-eye / closed-eye and yawning states.
- Train lightweight image classifiers that can run on common local hardware.
- Implement a realtime fatigue detector using interpretable facial features.
- Evaluate models with Accuracy, Precision, Recall, F1-score and confusion matrix.
- Package the project for GitHub and resume presentation.

## Technical Pipeline

```text
Webcam / Public datasets
        ↓
Image cleaning and class folder organization
        ↓
Manifest generation and train/val/test split
        ↓
Data augmentation and class balancing
        ↓
MobileNetV3 / ResNet18 / SmallCNN training
        ↓
Image-level evaluation
        ↓
MediaPipe facial landmark extraction
        ↓
EAR, MAR, head pose and PERCLOS calculation
        ↓
Sliding-window fatigue score
        ↓
Realtime webcam demo and Streamlit dashboard
```

## Model Design

The learning-based part focuses on image-level state recognition. The default configuration uses MobileNetV3-Small because it provides a good balance between accuracy and realtime performance. ResNet18 is included as a stronger comparison baseline, while SmallCNN is useful for fast experiments.

## Fatigue Scoring

The realtime fatigue score combines:

- PERCLOS: proportion of closed-eye frames in the sliding window
- Yawning frequency: detected mouth opening events
- Head-down ratio: proportion of frames with downward head pose
- Blink abnormality: whether continuous eye closure exceeds a threshold

Default score:

```text
score = 0.45 * PERCLOS
      + 0.25 * yawn_score
      + 0.20 * head_pose_score
      + 0.10 * blink_abnormal_score
```

## Experiment Plan

| Stage | Goal | Output |
| --- | --- | --- |
| Baseline | Run MediaPipe + rule-based fatigue detection | Realtime demo screenshot |
| Eye classifier | Train open / closed eye model | Checkpoint, F1-score, confusion matrix |
| Yawn classifier | Train yawn / normal mouth model | Checkpoint and report |
| Fusion | Combine model prediction with EAR/MAR rules | Reduced false alarms |
| Optimization | Tune thresholds and model choice | Better FPS and stability |

## Current Status

- Implemented complete project structure.
- Implemented dataset manifest builder and webcam sample collector.
- Implemented PyTorch training and evaluation pipeline.
- Implemented realtime fatigue detection with facial landmarks and sliding-window score.
- Implemented Streamlit dashboard.
- Added resume-ready project description.

## Next Milestones

- Add real training metrics after collecting or downloading datasets.
- Add demo screenshots to the README.
- Export the best lightweight model for deployment.
- Compare MediaPipe-only baseline with model-assisted fatigue detection.

