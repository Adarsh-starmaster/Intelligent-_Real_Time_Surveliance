import cv2
import numpy as np
from config import COUNTING_LINE
from tracking import TrackedObject


def _ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(p1, p2, p3, p4):
    return _ccw(p1, p3, p4) != _ccw(p2, p3, p4) and _ccw(p1, p2, p3) != _ccw(p1, p2, p4)


class LineCounter:
    def __init__(self, line=COUNTING_LINE):
        self.p1 = (float(line[0][0]), float(line[0][1]))
        self.p2 = (float(line[1][0]), float(line[1][1]))
        self._prev_centers: dict[int, tuple[float, float]] = {}
        self._counted_ids: set[int] = set()
        self.total_count: int = 0

    def update(self, tracked_objects: list[TrackedObject], target_class_id: int | None = None):
        newly_counted = []
        for obj in tracked_objects:
            if target_class_id is not None and obj.class_id != target_class_id:
                continue
            prev = self._prev_centers.get(obj.track_id)
            self._prev_centers[obj.track_id] = obj.center
            if prev is not None and obj.track_id not in self._counted_ids:
                if _segments_intersect(prev, obj.center, self.p1, self.p2):
                    self._counted_ids.add(obj.track_id)
                    self.total_count += 1
                    newly_counted.append(obj)
        return newly_counted

    def draw(self, frame: np.ndarray) -> np.ndarray:
        cv2.line(frame, (int(self.p1[0]), int(self.p1[1])), (int(self.p2[0]), int(self.p2[1])), (255, 200, 0), 2)
        cv2.putText(frame, f"Count: {self.total_count}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 200, 0), 2)
        return frame
