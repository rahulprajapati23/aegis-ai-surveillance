"""Vehicle DB SQLite wrapper."""

import sqlite3
from pathlib import Path
from datetime import datetime

class VehicleDB:
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS vehicles (
                    track_id TEXT PRIMARY KEY,
                    first_seen REAL,
                    last_seen REAL,
                    plate_number TEXT
                )
            ''')
            conn.commit()

    def save_vehicle(self, track_id: str, first_seen: float, last_seen: float, plate_number: str = ""):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT OR REPLACE INTO vehicles (track_id, first_seen, last_seen, plate_number)
                VALUES (?, ?, ?, ?)
            ''', (track_id, first_seen, last_seen, plate_number))
            conn.commit()

