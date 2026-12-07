from dataclasses import dataclass, field
from pathlib import Path
import time
import numpy as np
from ultralytics import YOLO
from config import CONFIDENCE_THRESHOLD, MODEL_WEIGHTS_PATH


@dataclass
class TrackedObject:
    track_id: int
    class_id: int
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    first_seen: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    stationary_since: float = field(default_factory=time.monotonic)
    anchor_center: tuple[float, float] = (0.0, 0.0)


class ObjectTracker:
    def __init__(self, model_path: str | Path = MODEL_WEIGHTS_PATH, conf: float = CONFIDENCE_THRESHOLD):
        self.model = YOLO(str(Path(model_path)))
        self.conf = conf
        self.tracks: dict[int, TrackedObject] = {}

    def update(self, frame: np.ndarray, persist: bool = True) -> list[TrackedObject]:
        now = time.monotonic()
        results = self.model.track(frame, persist=persist, conf=self.conf, verbose=False)
        active_objects: list[TrackedObject] = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            names = results[0].names
            for i in range(len(boxes)):
                if boxes.id is None:
                    continue
                tid = int(boxes.id[i].item())
                cls_id = int(boxes.cls[i].item())
                conf_val = float(boxes.conf[i].item())
                x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[i].tolist()]
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                label = names.get(cls_id, str(cls_id))
                if tid not in self.tracks:
                    self.tracks[tid] = TrackedObject(
                        track_id=tid, class_id=cls_id, label=label, confidence=conf_val,
                        bbox=(x1, y1, x2, y2), center=(cx, cy), first_seen=now, last_seen=now,
                        stationary_since=now, anchor_center=(cx, cy)
                    )
                else:
                    obj = self.tracks[tid]
                    obj.class_id, obj.label, obj.confidence = cls_id, label, conf_val
                    obj.bbox, obj.center, obj.last_seen = (x1, y1, x2, y2), (cx, cy), now
                    dist = ((cx - obj.anchor_center[0]) ** 2 + (cy - obj.anchor_center[1]) ** 2) ** 0.5
                    if dist > 25.0:
                        obj.anchor_center = (cx, cy)
                        obj.stationary_since = now
                active_objects.append(self.tracks[tid])
        for tid in [k for k, v in self.tracks.items() if now - v.last_seen > 3.0]:
            del self.tracks[tid]
        return active_objects
