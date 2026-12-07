import sqlite3
from datetime import datetime
from pathlib import Path
from config import DB_PATH


class IncidentDatabase:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                'CREATE TABLE IF NOT EXISTS incidents ('
                'id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, '
                'event_type TEXT NOT NULL, track_id INTEGER, label TEXT NOT NULL, '
                'confidence REAL, details TEXT, snapshot_path TEXT)'
            )
            conn.execute(
                'CREATE TABLE IF NOT EXISTS counts ('
                'id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, '
                'label TEXT NOT NULL, direction TEXT NOT NULL, total_count INTEGER NOT NULL)'
            )
            conn.commit()

    def log_incident(
        self,
        event_type: str,
        label: str,
        track_id: int | None = None,
        confidence: float | None = None,
        details: str = "",
        snapshot_path: str | Path | None = "",
    ) -> int:
        ts = datetime.now().isoformat(timespec="seconds")
        clean_track_id = int(track_id) if track_id is not None else None
        clean_conf = float(confidence) if confidence is not None else None
        clean_snap = str(snapshot_path) if snapshot_path is not None else ""
        with self._get_connection() as conn:
            cur = conn.execute(
                'INSERT INTO incidents (timestamp, event_type, track_id, label, confidence, details, snapshot_path) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (ts, event_type, clean_track_id, str(label), clean_conf, str(details), clean_snap),
            )
            conn.commit()
            return int(cur.lastrowid)

    def log_count(self, label: str, direction: str, total_count: int) -> None:
        ts = datetime.now().isoformat(timespec="seconds")
        with self._get_connection() as conn:
            conn.execute(
                'INSERT INTO counts (timestamp, label, direction, total_count) VALUES (?, ?, ?, ?)',
                (ts, str(label), str(direction), int(total_count)),
            )
            conn.commit()