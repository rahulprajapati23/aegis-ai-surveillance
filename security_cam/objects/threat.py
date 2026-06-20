"""Rule-based threat scoring for person-object combinations."""

from __future__ import annotations

from enum import Enum

from .association import AssociatedObject
from .catalog import MULTIPLE_OBJECT_TYPE_THRESHOLD, ThreatCategory


class ThreatLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class ThreatScorer:
    """Evaluate a basic threat level from associated objects."""

    def score(self, objects: tuple[AssociatedObject, ...]) -> ThreatLevel:
        if not objects:
            return ThreatLevel.LOW

        if any(obj.is_large_container for obj in objects):
            return ThreatLevel.MEDIUM

        distinct_types = {obj.spec.key for obj in objects}
        if len(distinct_types) >= MULTIPLE_OBJECT_TYPE_THRESHOLD:
            return ThreatLevel.MEDIUM

        weapon_objects = [obj for obj in objects if obj.spec.threat_category == ThreatCategory.WEAPON]
        if weapon_objects:
            return ThreatLevel.HIGH

        return ThreatLevel.LOW
