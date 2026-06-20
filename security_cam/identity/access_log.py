"""Track access logging registry."""

from __future__ import annotations


class AccessLogRegistry:
    """Ensure one access log entry per track ID."""

    def __init__(self) -> None:
        self._logged_track_ids: set[int] = set()

    def reserve(self, track_id: int) -> bool:
        if track_id in self._logged_track_ids:
            return False
        self._logged_track_ids.add(track_id)
        return True
