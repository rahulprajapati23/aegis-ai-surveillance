"""Evidence capture models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class IntrusionEvent:
    """Intrusion event queued for evidence capture."""

    track_id: str
    confidence: float
    threat_level: str
    observed_at: datetime
    associated_objects: tuple[str, ...] = ()
    person_name: str = "UNKNOWN"
    recognition_confidence: float = 0.0
    event_type: str = "INTRUSION"
    is_critical: bool = False


@dataclass(frozen=True)
class EvidenceRecord:
    """Persisted evidence metadata."""

    event_id: int
    track_id: str
    timestamp: str
    confidence: float
    image_path: str
    threat_level: str
    alert_sent: bool = False
    alert_timestamp: str | None = None
    person_name: str = "UNKNOWN"
    recognition_confidence: float = 0.0
    event_type: str = "INTRUSION"
    gemini_summary: str | None = None
    gemini_threat_notes: str | None = None
    gemini_timestamp: str | None = None
    gemini_model: str | None = None
    gemini_event_type: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "track_id": self.track_id,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "image_path": self.image_path,
            "threat_level": self.threat_level,
            "alert_sent": self.alert_sent,
            "alert_timestamp": self.alert_timestamp,
            "person_name": self.person_name,
            "recognition_confidence": self.recognition_confidence,
            "event_type": self.event_type,
            "gemini_summary": self.gemini_summary,
            "gemini_threat_notes": self.gemini_threat_notes,
            "gemini_timestamp": self.gemini_timestamp,
            "gemini_model": self.gemini_model,
            "gemini_event_type": self.gemini_event_type,
        }
