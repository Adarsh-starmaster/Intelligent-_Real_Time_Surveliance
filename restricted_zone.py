import cv2
import numpy as np
from config import RESTRICTED_ZONE_POLYGON
from tracking import TrackedObject


class RestrictedZoneMonitor:
    def __init__(self, polygon=RESTRICTED_ZONE_POLYGON):
        self.polygon = np.array(polygon, dtype=np.int32)

    def is_inside(self, point: tuple[float, float]) -> bool:
        return cv2.pointPolygonTest(self.polygon, (float(point[0]), float(point[1])), False) >= 0

    def check_intrusions(self, tracked_objects: list[TrackedObject], target_class_id: int | None = None):
        intruders = []
        for obj in tracked_objects:
            if target_class_id is not None and obj.class_id != target_class_id:
                continue
            x1, y1, x2, y2 = obj.bbox
            foot_pt = ((x1 + x2) / 2.0, float(y2))
            if self.is_inside(obj.center) or self.is_inside(foot_pt):
                intruders.append(obj)
        return intruders

    def draw(self, frame: np.ndarray, alert_active: bool = False) -> np.ndarray:
        color = (0, 0, 255) if alert_active else (0, 255, 255)
        cv2.polylines(frame, [self.polygon], isClosed=True, color=color, thickness=2)
        ax, ay = int(self.polygon[0][0]), max(20, int(self.polygon[0][1]) - 8)
        cv2.putText(frame, "RESTRICTED ZONE" + (" [ALERT]" if alert_active else ""),
                    (ax, ay), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        return frame
