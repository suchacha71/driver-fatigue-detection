import sys
import time
from pathlib import Path

import cv2
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.fatigue_logic import FatigueWindow, FrameState
from src.utils.config import load_yaml
from src.vision_features import FaceFeatureExtractor


st.set_page_config(page_title="Driver Fatigue Detection", layout="wide")
st.title("Driver Fatigue Detection")

cfg = load_yaml(ROOT / "configs/fatigue_rules.yaml")
camera_index = st.sidebar.number_input("Camera index", value=cfg["camera"]["index"], min_value=0)
ear_threshold = st.sidebar.slider("EAR threshold", 0.10, 0.35, float(cfg["landmarks"]["ear_threshold"]), 0.01)
mar_threshold = st.sidebar.slider("MAR threshold", 0.30, 1.00, float(cfg["landmarks"]["mar_threshold"]), 0.01)
run = st.sidebar.toggle("Run camera", value=False)

video_slot = st.empty()
metrics_slot = st.empty()

if run:
    cap = cv2.VideoCapture(int(camera_index))
    extractor = FaceFeatureExtractor()
    weights = {
        "perclos": cfg["fatigue_score"]["perclos_weight"],
        "yawn": cfg["fatigue_score"]["yawn_weight"],
        "head_pose": cfg["fatigue_score"]["head_pose_weight"],
        "blink": cfg["fatigue_score"]["blink_weight"],
    }
    window = FatigueWindow(
        seconds=cfg["window"]["seconds"],
        closed_eye_seconds=cfg["window"]["closed_eye_seconds"],
        yawn_cooldown_seconds=cfg["window"]["yawn_cooldown_seconds"],
        weights=weights,
        mild_threshold=cfg["fatigue_score"]["mild_threshold"],
        severe_threshold=cfg["fatigue_score"]["severe_threshold"],
    )

    while run and cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            st.warning("Cannot read frame from camera.")
            break

        metrics, points = extractor.extract(frame)
        if metrics:
            eyes_closed = metrics.ear < ear_threshold
            yawning = metrics.mar > mar_threshold
            head_down = metrics.pitch > cfg["landmarks"]["head_pitch_threshold"]
            status = window.update(FrameState(time.time(), eyes_closed, yawning, head_down))

            for point in points[::12]:
                cv2.circle(frame, point, 1, (120, 220, 255), -1)
            metrics_slot.metric("Fatigue status", status.label, f"score={status.score:.2f}")
            st.sidebar.write(
                {
                    "EAR": round(metrics.ear, 3),
                    "MAR": round(metrics.mar, 3),
                    "PERCLOS": round(status.perclos, 3),
                    "max_closed_seconds": round(status.max_closed_seconds, 2),
                }
            )

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        video_slot.image(frame, channels="RGB", use_container_width=True)

    cap.release()
else:
    st.info("Turn on the camera switch in the sidebar to start realtime detection.")

