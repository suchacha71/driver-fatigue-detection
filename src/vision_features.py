from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np


LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [78, 81, 13, 311, 308, 402, 14, 178]
HEAD_POINTS = [1, 33, 263, 61, 291, 199]


@dataclass
class FaceMetrics:
    ear: float
    mar: float
    pitch: float
    yaw: float
    roll: float


class FaceFeatureExtractor:
    def __init__(self) -> None:
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def extract(self, frame_bgr) -> tuple[FaceMetrics | None, list[tuple[int, int]]]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None, []

        landmarks = result.multi_face_landmarks[0].landmark
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

        left_ear = eye_aspect_ratio([points[i] for i in LEFT_EYE])
        right_ear = eye_aspect_ratio([points[i] for i in RIGHT_EYE])
        mar = mouth_aspect_ratio([points[i] for i in MOUTH])
        pitch, yaw, roll = estimate_head_pose(points, frame_bgr.shape)
        return FaceMetrics((left_ear + right_ear) / 2.0, mar, pitch, yaw, roll), points


def euclidean(a, b) -> float:
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def eye_aspect_ratio(eye_points) -> float:
    vertical_1 = euclidean(eye_points[1], eye_points[5])
    vertical_2 = euclidean(eye_points[2], eye_points[4])
    horizontal = euclidean(eye_points[0], eye_points[3])
    return (vertical_1 + vertical_2) / (2.0 * horizontal + 1e-6)


def mouth_aspect_ratio(mouth_points) -> float:
    vertical_1 = euclidean(mouth_points[1], mouth_points[7])
    vertical_2 = euclidean(mouth_points[2], mouth_points[6])
    horizontal = euclidean(mouth_points[0], mouth_points[4])
    return (vertical_1 + vertical_2) / (2.0 * horizontal + 1e-6)


def estimate_head_pose(points, frame_shape) -> tuple[float, float, float]:
    h, w = frame_shape[:2]
    image_points = np.array([points[i] for i in HEAD_POINTS], dtype=np.float64)
    model_points = np.array(
        [
            (0.0, 0.0, 0.0),
            (-30.0, -30.0, -30.0),
            (30.0, -30.0, -30.0),
            (-25.0, 30.0, -25.0),
            (25.0, 30.0, -25.0),
            (0.0, 60.0, -20.0),
        ],
        dtype=np.float64,
    )
    focal_length = w
    camera_matrix = np.array(
        [[focal_length, 0, w / 2], [0, focal_length, h / 2], [0, 0, 1]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1))
    success, rotation_vector, _ = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return 0.0, 0.0, 0.0

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)
    pitch, yaw, roll = angles
    return float(pitch), float(yaw), float(roll)

