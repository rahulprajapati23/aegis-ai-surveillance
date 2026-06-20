"""Memory DB SQLite wrapper."""

import sqlite3
import json
from pathlib import Path

class MemoryDB:
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS track_memory (
                    track_id TEXT PRIMARY KEY,
                    track_type TEXT,
                    first_seen REAL,
                    last_seen REAL,
                    objects TEXT,
                    zone_visits INTEGER,
                    behavior_flags TEXT,
                    identity TEXT,
                    threat_history TEXT,
                    recognition_history TEXT,
                    vehicle_plate TEXT
                )
            ''')
            
            # Auto-migrate existing table if it misses columns
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(track_memory)")
            columns = [info[1] for info in cursor.fetchall()]
            if 'threat_history' not in columns:
                cursor.execute("ALTER TABLE track_memory ADD COLUMN threat_history TEXT DEFAULT '[]'")
            if 'recognition_history' not in columns:
                cursor.execute("ALTER TABLE track_memory ADD COLUMN recognition_history TEXT DEFAULT '[]'")
            if 'vehicle_plate' not in columns:
                cursor.execute("ALTER TABLE track_memory ADD COLUMN vehicle_plate TEXT")
                
            conn.commit()

    def save_memory(self, memory):
        """Save a TrackMemory object."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT OR REPLACE INTO track_memory
                (track_id, track_type, first_seen, last_seen, objects, zone_visits, behavior_flags, identity, threat_history, recognition_history, vehicle_plate)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                memory.track_id,
                memory.track_type,
                memory.first_seen,
                memory.last_seen,
                json.dumps(memory.objects),
                memory.zone_visits,
                json.dumps(memory.behavior_flags),
                memory.identity,
                json.dumps(memory.threat_history),
                json.dumps(memory.recognition_history),
                memory.vehicle_plate
            ))
            conn.commit()

