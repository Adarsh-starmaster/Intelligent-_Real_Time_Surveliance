import time
import cv2
import numpy as np
from config import ABANDONED_OBJECT_CLASS_IDS, ABANDONED_SECONDS, PERSON_CLASS_ID
from tracking import TrackedObject


class AbandonedObjectDetector:
    def __init__(self, threshold_seconds: float = ABANDONED_SECONDS,
                 target_class_ids=ABANDONED_OBJECT_CLASS_IDS, person_class_id: int = PERSON_CLASS_ID):
        self.threshold_seconds = threshold_seconds
        self.target_class_ids = target_class_ids
        self.person_class_id = person_class_id

    @staticmethod
    def _is_person_nearby(obj: TrackedObject, persons: list[TrackedObject], max_dist: float = 120.0) -> bool:
        ox, oy = obj.center
        return any(((ox - p.center[0]) ** 2 + (oy - p.center[1]) ** 2) ** 0.5 <= max_dist for p in persons)

    def detect(self, tracked_objects: list[TrackedObject]):
        now = time.monotonic()
        persons = [o for o in tracked_objects if o.class_id == self.person_class_id]
        alerts = []
        for obj in tracked_objects:
            if obj.class_id in self.target_class_ids:
                elapsed = now - obj.stationary_since
                if elapsed >= self.threshold_seconds and not self._is_person_nearby(obj, persons):
                    alerts.append((obj, elapsed))
        return alerts

    def draw(self, frame: np.ndarray, alerts) -> np.ndarray:
        for obj, elapsed in alerts:
            x1, y1, x2, y2 = obj.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame, f"ABANDONED {obj.label} #{obj.track_id} ({elapsed:.1f}s)",
                        (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        return frame
