"""Prevents duplicate alert delivery per track ID."""

from __future__ import annotations
import threading


class AlertRegistry:
    """Tracks which track IDs already received an outbound alert."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sent_track_ids: set[int] = set()

    def reserve(self, track_id: int) -> bool:
        """Return True when this track ID can receive one alert."""
        with self._lock:
            if track_id in self._sent_track_ids:
                return False
            self._sent_track_ids.add(track_id)
            return True

    def has_sent(self, track_id: int) -> bool:
        with self._lock:
            return track_id in self._sent_track_ids
