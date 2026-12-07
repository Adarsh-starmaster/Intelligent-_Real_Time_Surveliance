import time
import cv2
import numpy as np
from config import LOITERING_SECONDS, PERSON_CLASS_ID
from tracking import TrackedObject


class LoiteringDetector:
    def __init__(self, threshold_seconds: float = LOITERING_SECONDS, person_class_id: int = PERSON_CLASS_ID):
        self.threshold_seconds = threshold_seconds
        self.person_class_id = person_class_id

    def detect(self, tracked_objects: list[TrackedObject]):
        now = time.monotonic()
        alerts = []
        for obj in tracked_objects:
            if obj.class_id == self.person_class_id:
                elapsed = now - obj.stationary_since
                if elapsed >= self.threshold_seconds:
                    alerts.append((obj, elapsed))
        return alerts

    def draw(self, frame: np.ndarray, alerts) -> np.ndarray:
        for obj, elapsed in alerts:
            x1, y1, x2, y2 = obj.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 140, 255), 2)
            cv2.putText(frame, f"LOITERING #{obj.track_id} ({elapsed:.1f}s)",
                        (x1, max(20, y1 - 26)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
        return frame
