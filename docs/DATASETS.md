# Dataset Guide

This project supports public datasets and self-collected camera data.

## Recommended public datasets

| Dataset | Main use | Notes |
| --- | --- | --- |
| MRL Eye Dataset | open / closed eye classification | Useful for training the eye-state classifier. |
| CEW Closed Eyes in the Wild | open / closed eye classification | More in-the-wild variation. |
| YawDD | yawning detection | Useful for mouth-state or yawn detection experiments. |
| NTHU Driver Drowsiness Detection Dataset | video-level drowsiness validation | Useful for final temporal evaluation. |

## Expected folder format

For eye-state training:

```text
data/raw/eye/
├── closed/
│   ├── image_001.jpg
│   └── ...
└── open/
    ├── image_001.jpg
    └── ...
```

Build the manifest:

```bash
python -m src.data.build_manifest \
  --data-root data/raw/eye \
  --classes closed open \
  --output data/processed/eye_manifest.csv
```

For yawn detection, use the same convention:

```text
data/raw/mouth/
├── normal/
└── yawn/
```

Then create a second config or change `class_names` and `manifest` in the YAML config.

## Self-collected data

Collect short webcam clips for these scenarios:

- normal driving posture
- normal blinking
- long eye closure
- yawning
- looking down
- looking left / right
- wearing glasses if available
- low-light scenes

Avoid uploading raw face data to a public repository. Keep only scripts, configs, model cards, metrics, and anonymized screenshots.

