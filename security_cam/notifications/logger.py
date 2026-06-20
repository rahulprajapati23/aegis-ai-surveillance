"""Alert delivery logging."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import threading


class AlertLogger:
    """Append-only alert activity log."""

    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log_success(self, *, track_id: int, channel: str, observed_at: datetime) -> None:
        time_label = observed_at.strftime("%H:%M:%S")
        entry = (
            f"[{time_label}]\n"
            f"Track ID {track_id}\n"
            f"{channel} Alert Sent Successfully\n"
            "----------------------------------------\n"
        )
        self._append(entry)
        print(
            f"[{time_label}]\n"
            f"Track ID {track_id}\n"
            f"{channel} Alert Sent Successfully\n"
        )

    def log_failure(
        self,
        *,
        track_id: int,
        channel: str,
        error_message: str,
        observed_at: datetime,
        attempt: int,
    ) -> None:
        time_label = observed_at.strftime("%H:%M:%S")
        entry = (
            f"[{time_label}]\n"
            f"Track ID {track_id}\n"
            f"{channel} Alert Failed (attempt {attempt})\n"
            f"Error: {error_message}\n"
            "----------------------------------------\n"
        )
        self._append(entry)
        print(
            f"[{time_label}] WARNING: {channel} alert failed for Track ID {track_id} "
            f"(attempt {attempt}): {error_message}"
        )

    def _append(self, entry: str) -> None:
        with self._lock:
            with self._log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(entry)
