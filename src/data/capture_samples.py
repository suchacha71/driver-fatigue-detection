import argparse
import time
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect webcam samples for a target class.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.25, help="Seconds between saved frames.")
    parser.add_argument("--max-samples", type=int, default=300)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera.")

    saved = 0
    last_save = 0.0
    print("Press SPACE to toggle capture, q to quit.")
    capturing = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.time()
        if capturing and now - last_save >= args.interval and saved < args.max_samples:
            filename = args.output_dir / f"{int(now * 1000)}.jpg"
            cv2.imwrite(str(filename), frame)
            saved += 1
            last_save = now

        status = "CAPTURING" if capturing else "PAUSED"
        cv2.putText(
            frame,
            f"{status} saved={saved}/{args.max_samples}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if capturing else (0, 180, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("Sample capture", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            capturing = not capturing
        if key == ord("q") or saved >= args.max_samples:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} images to {args.output_dir}")


if __name__ == "__main__":
    main()

