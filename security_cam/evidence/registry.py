"""Prevents duplicate evidence captures per tracked person."""

from __future__ import annotations


class EvidenceRegistry:
    """Tracks which track IDs already have stored evidence."""

    def __init__(self) -> None:
        self._saved_track_ids: set[int] = set()

    def has_evidence(self, track_id: int) -> bool:
        return track_id in self._saved_track_ids

    def mark_saved(self, track_id: int) -> None:
        self._saved_track_ids.add(track_id)

    def reserve(self, track_id: int) -> bool:
        """Return True when this track ID can capture evidence once."""
        if track_id in self._saved_track_ids:
            return False
        self._saved_track_ids.add(track_id)
        return True

    @property
    def saved_count(self) -> int:
        return len(self._saved_track_ids)
