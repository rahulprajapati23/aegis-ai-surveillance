"""Detection view models shared by the pipeline and UI layer."""

from __future__ import annotations

from dataclasses import dataclass

from .geometry import Rectangle


@dataclass(frozen=True)
class DetectionView:
    """Renderable track observation with identity and object awareness."""

    track_id: str
    confidence: float
    overlap_ratio: float
    bbox: Rectangle
    center: tuple[float, float]
    intruder: bool
    associated_objects: tuple[str, ...] = ()
    threat_level: str = "LOW"
    identity_name: str = "UNKNOWN"
    identity_confidence: float = 0.0
    access_level: str = "UNKNOWN"
    is_authorized: bool = False
    in_restricted_zone: bool = False
    department: str = "N/A"
    employee_id: str | None = None
    zone_entry_time: float | None = None
    threat_duration: float = 0.0
    distance: float = 1.0
    state: str = "ANALYZING"
    face_width: int = 0
    face_height: int = 0
