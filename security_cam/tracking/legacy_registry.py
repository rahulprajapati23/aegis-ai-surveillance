"""Per-track intrusion state and registry management."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from ..geometry import Rectangle


@dataclass
class TrackRegistryEntry:
    """Historical and current state for a tracked person."""

    track_id: int
    first_seen_time: datetime
    last_seen_time: datetime
    intrusion_triggered: bool = False
    intrusion_triggered_time: datetime | None = None
    evidence_captured: bool = False
    last_confidence: float = 0.0
    last_overlap_ratio: float = 0.0
    last_box: Rectangle | None = None
    last_objects: tuple[str, ...] = ()
    last_threat_level: str = "LOW"
    zone_entry_time: float | None = None
    threat_duration: float = 0.0


class IntrusionRegistry:
    """Maintains one intrusion event per track ID and historical timestamps."""

    def __init__(self, cooldown_seconds: float, track_ttl_seconds: float) -> None:
        self._entries: dict[int, TrackRegistryEntry] = {}
        self._cooldown_seconds = cooldown_seconds
        self._track_ttl_seconds = track_ttl_seconds
        self._last_intrusion_event_perf: float | None = None
        self._intrusion_count = 0

    @property
    def intrusion_count(self) -> int:
        return self._intrusion_count

    def observe_track(
        self,
        track_id: int,
        observed_at: datetime,
        perf_now: float,
        confidence: float,
        overlap_ratio: float,
        is_intruder: bool,
        box: Rectangle,
        associated_objects: tuple[str, ...] = (),
        threat_level: str = "LOW",
        zone_entry_time: float | None = None,
        threat_duration: float = 0.0,
    ) -> bool:
        """Update a track entry and return True when a new intrusion event occurs."""
        entry = self._entries.get(track_id)
        if entry is None:
            entry = TrackRegistryEntry(
                track_id=track_id,
                first_seen_time=observed_at,
                last_seen_time=observed_at,
            )
            self._entries[track_id] = entry

        entry.last_seen_time = observed_at
        entry.last_confidence = confidence
        entry.last_overlap_ratio = overlap_ratio
        entry.last_box = box
        entry.last_objects = associated_objects
        entry.last_threat_level = threat_level
        entry.zone_entry_time = zone_entry_time
        entry.threat_duration = threat_duration

        if is_intruder and not entry.intrusion_triggered:
            entry.intrusion_triggered = True
            entry.intrusion_triggered_time = observed_at
            self._intrusion_count += 1
            self._last_intrusion_event_perf = perf_now
            return True

        return False

    def mark_evidence_captured(self, track_id: int) -> None:
        entry = self._entries.get(track_id)
        if entry is not None:
            entry.evidence_captured = True

    def active_track_ids(self, observed_at: datetime) -> list[int]:
        """Return currently active track IDs based on a time-to-live window."""
        active_ids: list[int] = []
        for track_id, entry in self._entries.items():
            age_seconds = (observed_at - entry.last_seen_time).total_seconds()
            if age_seconds <= self._track_ttl_seconds:
                active_ids.append(track_id)
        return sorted(active_ids)

    def cooldown_remaining(self, perf_now: float) -> float:
        """Return the remaining UI cooldown after the last intrusion event."""
        if self._last_intrusion_event_perf is None:
            return 0.0

        elapsed = perf_now - self._last_intrusion_event_perf
        return max(0.0, self._cooldown_seconds - elapsed)