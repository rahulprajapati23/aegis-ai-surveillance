"""Associate nearby object detections with tracked persons."""

from __future__ import annotations

from dataclasses import dataclass
import math

from ..geometry import Rectangle
from .catalog import LARGE_PACKAGE_AREA_RATIO, ObjectClassSpec, ThreatCategory
from .detection import RawObjectDetection


@dataclass(frozen=True)
class AssociatedObject:
    """Object linked to a specific tracked person."""

    spec: ObjectClassSpec
    confidence: float
    bbox: Rectangle
    display_name: str
    area_ratio_to_person: float

    @property
    def is_large_container(self) -> bool:
        if self.spec.threat_category != ThreatCategory.CONTAINER:
            return False
        return self.area_ratio_to_person >= LARGE_PACKAGE_AREA_RATIO


@dataclass(frozen=True)
class PersonObservation:
    """Tracked person used as the anchor for object association."""

    track_id: int
    confidence: float
    bbox: Rectangle
    center: tuple[float, float]


def _expand_bbox(bbox: Rectangle, margin_ratio: float) -> Rectangle:
    margin_x = bbox.width * margin_ratio
    margin_y = bbox.height * margin_ratio
    return Rectangle(
        left=bbox.left - margin_x,
        top=bbox.top - margin_y,
        right=bbox.right + margin_x,
        bottom=bbox.bottom + margin_y,
    )


def _distance_to_bbox(point: tuple[float, float], bbox: Rectangle) -> float:
    px, py = point
    nearest_x = min(max(px, bbox.left), bbox.right)
    nearest_y = min(max(py, bbox.top), bbox.bottom)
    return math.hypot(px - nearest_x, py - nearest_y)


def _association_limit(person_bbox: Rectangle, proximity_ratio: float) -> float:
    return max(person_bbox.width, person_bbox.height) * proximity_ratio


def associate_objects_with_persons(
    persons: list[PersonObservation],
    objects: list[RawObjectDetection],
    *,
    proximity_margin_ratio: float,
    proximity_distance_ratio: float,
) -> dict[int, list[AssociatedObject]]:
    """Map each track ID to nearby objects using nearest-person assignment."""
    assignments: dict[int, list[AssociatedObject]] = {person.track_id: [] for person in persons}
    if not persons or not objects:
        return assignments

    for obj in objects:
        best_person: PersonObservation | None = None
        best_distance = float("inf")

        for person in persons:
            expanded_bbox = _expand_bbox(person.bbox, proximity_margin_ratio)
            inside_expanded = expanded_bbox.contains_point(obj.center)
            distance = _distance_to_bbox(obj.center, person.bbox)
            limit = _association_limit(person.bbox, proximity_distance_ratio)

            if not inside_expanded and distance > limit:
                continue

            if distance < best_distance:
                best_distance = distance
                best_person = person

        if best_person is None:
            continue

        person_area = max(best_person.bbox.area, 1.0)
        area_ratio = obj.area / person_area
        assignments[best_person.track_id].append(
            AssociatedObject(
                spec=obj.spec,
                confidence=obj.confidence,
                bbox=obj.bbox,
                display_name=obj.display_name,
                area_ratio_to_person=area_ratio,
            )
        )

    for track_id, linked_objects in assignments.items():
        deduped: dict[str, AssociatedObject] = {}
        for linked in linked_objects:
            current = deduped.get(linked.spec.key)
            if current is None or linked.confidence > current.confidence:
                deduped[linked.spec.key] = linked
        assignments[track_id] = sorted(deduped.values(), key=lambda item: item.display_name)

    return assignments
