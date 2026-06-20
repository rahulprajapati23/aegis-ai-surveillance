"""Identity and access verification models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class AccessLevel(str, Enum):
    EMPLOYEE = "EMPLOYEE"
    UNKNOWN = "UNKNOWN"
    BLACKLISTED = "BLACKLISTED"


class EventType(str, Enum):
    ACCESS_GRANTED = "ACCESS_GRANTED"
    INTRUSION = "INTRUSION"
    BLACKLISTED_INTRUSION = "BLACKLISTED_INTRUSION"


@dataclass(frozen=True)
class EmployeeProfile:
    employee_id: str
    name: str
    department: str
    access_level: AccessLevel


@dataclass(frozen=True)
class RecognitionResult:
    """Face recognition outcome for a tracked person."""

    track_id: str
    person_name: str
    employee_id: str | None
    access_level: AccessLevel
    recognition_confidence: float
    face_detected: bool
    department: str | None = None
    distance: float = 1.0
    state: str = "ANALYZING"
    face_width: int = 0
    face_height: int = 0

    @property
    def display_name(self) -> str:
        if self.access_level == AccessLevel.UNKNOWN:
            return "UNKNOWN"
        return self.person_name

    @property
    def is_authorized(self) -> bool:
        return self.access_level == AccessLevel.EMPLOYEE

    @property
    def requires_alert(self) -> bool:
        return self.access_level in {AccessLevel.UNKNOWN, AccessLevel.BLACKLISTED}

    @staticmethod
    def unknown(track_id: str, confidence: float = 0.0, face_detected: bool = False, type_str: str = "UNKNOWN", face_width: int = 0, face_height: int = 0) -> RecognitionResult:
        return RecognitionResult(
            track_id=track_id,
            person_name=type_str,
            employee_id=None,
            access_level=AccessLevel.UNKNOWN,
            recognition_confidence=confidence,
            face_detected=face_detected,
            department=None,
            distance=1.0,
            state="ANALYZING",
            face_width=face_width,
            face_height=face_height
        )
