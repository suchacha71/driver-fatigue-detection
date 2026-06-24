from collections import deque
from dataclasses import dataclass


@dataclass
class FrameState:
    timestamp: float
    eyes_closed: bool
    yawning: bool
    head_down: bool


@dataclass
class FatigueStatus:
    label: str
    score: float
    perclos: float
    yawn_rate: float
    head_down_ratio: float
    max_closed_seconds: float


class FatigueWindow:
    def __init__(
        self,
        seconds: float,
        closed_eye_seconds: float,
        yawn_cooldown_seconds: float,
        weights: dict[str, float],
        mild_threshold: float,
        severe_threshold: float,
    ) -> None:
        self.seconds = seconds
        self.closed_eye_seconds = closed_eye_seconds
        self.yawn_cooldown_seconds = yawn_cooldown_seconds
        self.weights = weights
        self.mild_threshold = mild_threshold
        self.severe_threshold = severe_threshold
        self.states: deque[FrameState] = deque()
        self.last_yawn_timestamp = -1e9
        self.yawn_events: deque[float] = deque()

    def update(self, state: FrameState) -> FatigueStatus:
        self.states.append(state)
        while self.states and state.timestamp - self.states[0].timestamp > self.seconds:
            self.states.popleft()

        if state.yawning and state.timestamp - self.last_yawn_timestamp >= self.yawn_cooldown_seconds:
            self.yawn_events.append(state.timestamp)
            self.last_yawn_timestamp = state.timestamp

        while self.yawn_events and state.timestamp - self.yawn_events[0] > self.seconds:
            self.yawn_events.popleft()

        return self._status()

    def _status(self) -> FatigueStatus:
        if not self.states:
            return FatigueStatus("normal", 0.0, 0.0, 0.0, 0.0, 0.0)

        total = len(self.states)
        perclos = sum(s.eyes_closed for s in self.states) / total
        head_down_ratio = sum(s.head_down for s in self.states) / total
        yawn_rate = min(len(self.yawn_events) / 3.0, 1.0)
        max_closed_seconds = self._max_closed_seconds()
        blink_abnormal = 1.0 if max_closed_seconds >= self.closed_eye_seconds else 0.0

        score = (
            self.weights["perclos"] * perclos
            + self.weights["yawn"] * yawn_rate
            + self.weights["head_pose"] * head_down_ratio
            + self.weights["blink"] * blink_abnormal
        )

        if score >= self.severe_threshold:
            label = "severe fatigue"
        elif score >= self.mild_threshold:
            label = "mild fatigue"
        else:
            label = "normal"

        return FatigueStatus(label, score, perclos, yawn_rate, head_down_ratio, max_closed_seconds)

    def _max_closed_seconds(self) -> float:
        max_duration = 0.0
        start = None
        prev_time = None
        for state in self.states:
            if state.eyes_closed and start is None:
                start = state.timestamp
            if not state.eyes_closed and start is not None:
                max_duration = max(max_duration, (prev_time or state.timestamp) - start)
                start = None
            prev_time = state.timestamp

        if start is not None and prev_time is not None:
            max_duration = max(max_duration, prev_time - start)
        return max_duration

