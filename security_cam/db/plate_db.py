"""License Plate DB SQLite wrapper."""

import sqlite3
from pathlib import Path
from datetime import datetime

class PlateDB:
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS plates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number TEXT,
                    timestamp REAL,
                    confidence REAL
                )
            ''')
            conn.commit()

    def save_plate(self, plate_number: str, timestamp: float, confidence: float):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT INTO plates (plate_number, timestamp, confidence)
                VALUES (?, ?, ?)
            ''', (plate_number, timestamp, confidence))
            conn.commit()
