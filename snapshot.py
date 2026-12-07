from datetime import datetime
from pathlib import Path
import time
import cv2


class SnapshotManager:
    def __init__(self, output_dir: Path, cooldown_seconds: float = 5.0):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for folder in ("intrusion_snapshots", "loitering_snapshots", "snapshots", "videos"):
            (self.output_dir / folder).mkdir(parents=True, exist_ok=True)
        self.cooldown_seconds = cooldown_seconds
        self._last_saved = {}

    def save_snapshot(self, frame, event_type: str, track_id=None, label: str = ""):
        now = time.time()
        key = (event_type, track_id)
        last = self._last_saved.get(key, 0.0)
        if now - last < self.cooldown_seconds:
            return None

        subfolder_map = {
            "restricted_zone": "intrusion_snapshots",
            "loitering": "loitering_snapshots",
        }
        sub_dir = self.output_dir / subfolder_map.get(event_type, "snapshots")
        sub_dir.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        tid_part = f"id{track_id}" if track_id is not None else "na"
        clean_label = f"_{label.replace(' ', '_')}" if label else ""
        filename = f"{event_type}_{tid_part}{clean_label}_{stamp}.jpg"
        filepath = sub_dir / filename

        ok = cv2.imwrite(str(filepath), frame)
        if ok:
            self._last_saved[key] = now
            return filepath
        return None