import argparse
import time

import cv2

from src.fatigue_logic import FatigueWindow, FrameState
from src.utils.config import load_yaml
from src.vision_features import FaceFeatureExtractor


def draw_panel(frame, metrics, status, eyes_closed, yawning, head_down):
    color = (0, 220, 0)
    if status.label == "mild fatigue":
        color = (0, 180, 255)
    elif status.label == "severe fatigue":
        color = (0, 0, 255)

    lines = [
        f"Status: {status.label}",
        f"Score: {status.score:.2f}",
        f"PERCLOS: {status.perclos:.2f}",
        f"Yawn rate: {status.yawn_rate:.2f}",
        f"Head-down: {status.head_down_ratio:.2f}",
        f"Max closed: {status.max_closed_seconds:.1f}s",
    ]
    if metrics:
        lines.extend(
            [
                f"EAR: {metrics.ear:.3f} closed={eyes_closed}",
                f"MAR: {metrics.mar:.3f} yawn={yawning}",
                f"Pitch: {metrics.pitch:.1f} head_down={head_down}",
            ]
        )

    cv2.rectangle(frame, (10, 10), (390, 260), (20, 20, 20), -1)
    for idx, text in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (24, 42 + idx * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color if idx == 0 else (230, 230, 230),
            2 if idx == 0 else 1,
            cv2.LINE_AA,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run realtime fatigue detection demo.")
    parser.add_argument("--config", default="configs/fatigue_rules.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)

    cap = cv2.VideoCapture(cfg["camera"]["index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera"]["height"])
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera. Try changing camera.index in configs/fatigue_rules.yaml")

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

    print("Press q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        metrics, points = extractor.extract(frame)
        if metrics:
            eyes_closed = metrics.ear < cfg["landmarks"]["ear_threshold"]
            yawning = metrics.mar > cfg["landmarks"]["mar_threshold"]
            head_down = metrics.pitch > cfg["landmarks"]["head_pitch_threshold"]
            status = window.update(FrameState(time.time(), eyes_closed, yawning, head_down))

            for point in points[::12]:
                cv2.circle(frame, point, 1, (120, 220, 255), -1)
            draw_panel(frame, metrics, status, eyes_closed, yawning, head_down)
        else:
            cv2.putText(
                frame,
                "No face detected",
                (24, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("Driver Fatigue Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

