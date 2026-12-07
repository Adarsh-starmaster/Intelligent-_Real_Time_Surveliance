import argparse
from pathlib import Path
import cv2
from abandoned_object import AbandonedObjectDetector
from config import CONFIDENCE_THRESHOLD, MODEL_WEIGHTS_PATH, OUTPUT_DIR, PERSON_CLASS_ID, VIDEO_SOURCE
from counting import LineCounter
from database import IncidentDatabase
from event_logger import log_event
from loitering import LoiteringDetector
from restricted_zone import RestrictedZoneMonitor
from snapshot import SnapshotManager
from tracking import ObjectTracker


def parse_source(raw_source: str | int) -> str | int:
    if isinstance(raw_source, int):
        return raw_source
    s = str(raw_source).strip()
    return int(s) if s.isdigit() else s


def _ensure_output_dirs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("intrusion_snapshots", "loitering_snapshots", "snapshots", "videos"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)


def run_surveillance(source=VIDEO_SOURCE, weights=MODEL_WEIGHTS_PATH, save_video: bool = False) -> None:
    src = parse_source(source)
    log_event(f"Starting surveillance with source={src}, weights={weights}")
    tracker = ObjectTracker(model_path=weights, conf=CONFIDENCE_THRESHOLD)
    zone_monitor = RestrictedZoneMonitor()
    loitering_detector = LoiteringDetector()
    abandoned_detector = AbandonedObjectDetector()
    line_counter = LineCounter()
    _ensure_output_dirs(OUTPUT_DIR)
    snapshot_mgr = SnapshotManager(OUTPUT_DIR)
    db = IncidentDatabase()

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {src}")

    writers: dict[str, cv2.VideoWriter] = {}
    if save_video:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        result_files = [
            "abandoned_object_result.avi",
            "counting_result.avi",
            "loitering_result.avi",
            "restricted_zone_result.avi",
        ]
        for filename in result_files:
            writer = cv2.VideoWriter(str(OUTPUT_DIR / filename), fourcc, fps, (w, h))
            if writer.isOpened():
                writers[filename] = writer

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            tracked = tracker.update(frame, persist=True)
            for obj in tracked:
                x1, y1, x2, y2 = obj.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{obj.label} #{obj.track_id} {obj.confidence:.2f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )

            crossed = line_counter.update(tracked, target_class_id=PERSON_CLASS_ID)
            for obj in crossed:
                db.log_count(obj.label, "cross", line_counter.total_count)
            frame = line_counter.draw(frame)

            intruders = zone_monitor.check_intrusions(tracked, target_class_id=PERSON_CLASS_ID)
            frame = zone_monitor.draw(frame, alert_active=len(intruders) > 0)
            for obj in intruders:
                snap = snapshot_mgr.save_snapshot(frame, "restricted_zone", obj.track_id, obj.label)
                if snap:
                    db.log_incident("restricted_zone", obj.label, obj.track_id, obj.confidence, "Restricted zone", snap)

            loiter_alerts = loitering_detector.detect(tracked)
            frame = loitering_detector.draw(frame, loiter_alerts)
            for obj, elapsed in loiter_alerts:
                snap = snapshot_mgr.save_snapshot(frame, "loitering", obj.track_id, obj.label)
                if snap:
                    db.log_incident("loitering", obj.label, obj.track_id, obj.confidence, f"{elapsed:.1f}s", snap)

            abandoned_alerts = abandoned_detector.detect(tracked)
            frame = abandoned_detector.draw(frame, abandoned_alerts)
            for obj, elapsed in abandoned_alerts:
                snap = snapshot_mgr.save_snapshot(frame, "abandoned_object", obj.track_id, obj.label)
                if snap:
                    db.log_incident("abandoned_object", obj.label, obj.track_id, obj.confidence, f"{elapsed:.1f}s", snap)

            if writers:
                for writer in writers.values():
                    writer.write(frame)

            cv2.imshow("Intelligent Surveillance System", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        for writer in writers.values():
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default=str(VIDEO_SOURCE))
    parser.add_argument("--weights", type=str, default=str(MODEL_WEIGHTS_PATH))
    parser.add_argument("--save-video", action="store_true")
    args = parser.parse_args()
    run_surveillance(args.source, args.weights, args.save_video)