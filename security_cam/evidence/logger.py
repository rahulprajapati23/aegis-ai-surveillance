"""Evidence capture file logging."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import threading


class EvidenceLogger:
    """Append-only evidence activity log."""

    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log_capture(self, *, track_id: int, image_filename: str, observed_at: datetime) -> None:
        time_label = observed_at.strftime("%H:%M:%S")
        entry = (
            f"[{time_label}]\n"
            f"Track ID {track_id}\n"
            f"Evidence Captured\n\n"
            f"Image:\n"
            f"{image_filename}\n"
            "----------------------------------------\n"
        )
        with self._lock:
            with self._log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(entry)
