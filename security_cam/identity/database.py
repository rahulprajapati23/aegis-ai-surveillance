"""Local SQLite face database for employee profiles and embeddings."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
import threading

from .models import AccessLevel, EmployeeProfile

FACE_DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS employees (
    employee_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    department TEXT NOT NULL,
    access_level TEXT NOT NULL DEFAULT 'EMPLOYEE',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS face_embeddings (
    embedding_id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id TEXT NOT NULL,
    embedding_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
);
"""


class FaceDatabase:
    """Thread-safe employee and embedding store."""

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
                connection.executescript(FACE_DB_SCHEMA)
                connection.commit()

    def next_employee_id(self) -> str:
        with self._lock:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT employee_id FROM employees ORDER BY employee_id DESC LIMIT 1"
                ).fetchone()
        if row is None:
            return "E001"
        current = str(row["employee_id"])
        if current.startswith("E") and current[1:].isdigit():
            return f"E{int(current[1:]) + 1:03d}"
        return f"E{self.employee_count() + 1:03d}"

    def employee_count(self) -> int:
        with self._lock:
            with self._connect() as connection:
                row = connection.execute("SELECT COUNT(*) AS total FROM employees").fetchone()
        return int(row["total"]) if row else 0

    def add_employee(
        self,
        *,
        employee_id: str,
        name: str,
        department: str,
        access_level: AccessLevel = AccessLevel.EMPLOYEE,
    ) -> EmployeeProfile:
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO employees (employee_id, name, department, access_level, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (employee_id, name, department, access_level.value, created_at),
                )
                connection.commit()
        return EmployeeProfile(employee_id, name, department, access_level)

    def add_embedding(self, employee_id: str, embedding: list[float]) -> None:
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        payload = json.dumps(embedding)
        with self._lock:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO face_embeddings (employee_id, embedding_json, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (employee_id, payload, created_at),
                )
                connection.commit()

    def list_employees(self) -> list[EmployeeProfile]:
        with self._lock:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT employee_id, name, department, access_level FROM employees ORDER BY name"
                ).fetchall()
        return [
            EmployeeProfile(
                employee_id=str(row["employee_id"]),
                name=str(row["name"]),
                department=str(row["department"]),
                access_level=AccessLevel(str(row["access_level"])),
            )
            for row in rows
        ]

    def load_known_embeddings(self) -> list[tuple[EmployeeProfile, list[float]]]:
        with self._lock:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT e.employee_id, e.name, e.department, e.access_level, f.embedding_json
                    FROM face_embeddings f
                    JOIN employees e ON e.employee_id = f.employee_id
                    """
                ).fetchall()

        known: list[tuple[EmployeeProfile, list[float]]] = []
        for row in rows:
            profile = EmployeeProfile(
                employee_id=str(row["employee_id"]),
                name=str(row["name"]),
                department=str(row["department"]),
                access_level=AccessLevel(str(row["access_level"])),
            )
            embedding = [float(value) for value in json.loads(str(row["embedding_json"]))]
            known.append((profile, embedding))
        return known
