"""SQLite storage for intrusion evidence events and access logs."""

from __future__ import annotations

import sqlite3
from pathlib import Path
import threading

from .models import EvidenceRecord

EVENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    confidence REAL NOT NULL,
    image_path TEXT NOT NULL,
    threat_level TEXT NOT NULL,
    alert_sent INTEGER NOT NULL DEFAULT 0,
    alert_timestamp TEXT,
    person_name TEXT,
    recognition_confidence REAL,
    event_type TEXT,
    gemini_summary TEXT,
    gemini_threat_notes TEXT,
    gemini_timestamp TEXT,
    gemini_model TEXT,
    gemini_event_type TEXT
);

CREATE TABLE IF NOT EXISTS access_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id INTEGER NOT NULL,
    person_name TEXT NOT NULL,
    employee_id TEXT,
    recognition_confidence REAL NOT NULL,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL
);
"""


class EventDatabase:
    """Thread-safe SQLite event store."""

    def __init__(self, database_path: Path) -> None:
        self._database_path = database_path
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._lock:
            with self._connect() as connection:
                connection.executescript(EVENTS_SCHEMA)
                self._migrate(connection)
                connection.commit()

    def _migrate(self, connection: sqlite3.Connection) -> None:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(events)")}
        if "alert_sent" not in columns:
            connection.execute(
                "ALTER TABLE events ADD COLUMN alert_sent INTEGER NOT NULL DEFAULT 0"
            )
        if "alert_timestamp" not in columns:
            connection.execute("ALTER TABLE events ADD COLUMN alert_timestamp TEXT")
        if "person_name" not in columns:
            connection.execute("ALTER TABLE events ADD COLUMN person_name TEXT")
        if "recognition_confidence" not in columns:
            connection.execute("ALTER TABLE events ADD COLUMN recognition_confidence REAL")
        if "event_type" not in columns:
            connection.execute("ALTER TABLE events ADD COLUMN event_type TEXT")
        if "gemini_summary" not in columns:
            connection.execute("ALTER TABLE events ADD COLUMN gemini_summary TEXT")
        if "gemini_threat_notes" not in columns:
            connection.execute("ALTER TABLE events ADD COLUMN gemini_threat_notes TEXT")
        if "gemini_timestamp" not in columns:
            connection.execute("ALTER TABLE events ADD COLUMN gemini_timestamp TEXT")
        if "gemini_model" not in columns:
            connection.execute("ALTER TABLE events ADD COLUMN gemini_model TEXT")
        if "gemini_event_type" not in columns:
            connection.execute("ALTER TABLE events ADD COLUMN gemini_event_type TEXT")

    def insert_event(
        self,
        *,
        track_id: int,
        timestamp: str,
        confidence: float,
        image_path: str,
        threat_level: str,
        person_name: str = "UNKNOWN",
        recognition_confidence: float = 0.0,
        event_type: str = "INTRUSION",
    ) -> EvidenceRecord:
        with self._lock:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO events (
                        track_id, timestamp, confidence, image_path, threat_level,
                        alert_sent, person_name, recognition_confidence, event_type
                    )
                    VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?)
                    """,
                    (
                        track_id,
                        timestamp,
                        confidence,
                        image_path,
                        threat_level,
                        person_name,
                        recognition_confidence,
                        event_type,
                    ),
                )
                connection.commit()
                event_id = int(cursor.lastrowid)

        return EvidenceRecord(
            event_id=event_id,
            track_id=track_id,
            timestamp=timestamp,
            confidence=confidence,
            image_path=image_path,
            threat_level=threat_level,
            alert_sent=False,
            alert_timestamp=None,
            person_name=person_name,
            recognition_confidence=recognition_confidence,
            event_type=event_type,
        )

    def insert_access_log(
        self,
        *,
        track_id: int,
        person_name: str,
        employee_id: str | None,
        recognition_confidence: float,
        timestamp: str,
        event_type: str = "ACCESS_GRANTED",
    ) -> None:
        with self._lock:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO access_logs (
                        track_id, person_name, employee_id, recognition_confidence, timestamp, event_type
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (track_id, person_name, employee_id, recognition_confidence, timestamp, event_type),
                )
                connection.commit()

    def mark_alert_sent(self, event_id: int, alert_timestamp: str) -> None:
        with self._lock:
            with self._connect() as connection:
                connection.execute(
                    """
                    UPDATE events
                    SET alert_sent = 1, alert_timestamp = ?
                    WHERE event_id = ?
                    """,
                    (alert_timestamp, event_id),
                )
                connection.commit()

    def list_events(self, limit: int = 100) -> list[EvidenceRecord]:
        with self._lock:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT
                        event_id, track_id, timestamp, confidence, image_path,
                        threat_level, alert_sent, alert_timestamp,
                        person_name, recognition_confidence, event_type
                    FROM events
                    ORDER BY event_id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

        return [self._row_to_record(row) for row in rows]

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> EvidenceRecord:
        return EvidenceRecord(
            event_id=int(row["event_id"]),
            track_id=str(row["track_id"]),
            timestamp=str(row["timestamp"]),
            confidence=float(row["confidence"]),
            image_path=str(row["image_path"]),
            threat_level=str(row["threat_level"]),
            alert_sent=bool(row["alert_sent"]),
            alert_timestamp=str(row["alert_timestamp"]) if row["alert_timestamp"] else None,
            person_name=str(row["person_name"]) if row["person_name"] else "UNKNOWN",
            recognition_confidence=float(row["recognition_confidence"] or 0.0),
            event_type=str(row["event_type"]) if row["event_type"] else "INTRUSION",
            gemini_summary=str(row["gemini_summary"]) if "gemini_summary" in row.keys() and row["gemini_summary"] else None,
            gemini_threat_notes=str(row["gemini_threat_notes"]) if "gemini_threat_notes" in row.keys() and row["gemini_threat_notes"] else None,
            gemini_timestamp=str(row["gemini_timestamp"]) if "gemini_timestamp" in row.keys() and row["gemini_timestamp"] else None,
            gemini_model=str(row["gemini_model"]) if "gemini_model" in row.keys() and row["gemini_model"] else None,
            gemini_event_type=str(row["gemini_event_type"]) if "gemini_event_type" in row.keys() and row["gemini_event_type"] else None,
        )
