"""Parse object detections from a shared YOLO inference result."""

from __future__ import annotations

from dataclasses import dataclass

from ..geometry import Rectangle
from .catalog import ObjectClassSpec, spec_for_coco_id


@dataclass(frozen=True)
class RawObjectDetection:
    """Single object detection before person association."""

    spec: ObjectClassSpec
    confidence: float
    bbox: Rectangle
    center: tuple[float, float]

    @property
    def display_name(self) -> str:
        return self.spec.label

    @property
    def area(self) -> float:
        return self.bbox.area


def parse_object_detections(
    class_ids,
    confidences,
    xyxy,
    *,
    confidence_threshold: float,
    scale_x: float,
    scale_y: float,
) -> list[RawObjectDetection]:
    """Extract enabled object classes from a YOLO result tensor set."""
    detections: list[RawObjectDetection] = []
    seen: dict[str, RawObjectDetection] = {}

    for index, class_id in enumerate(class_ids):
        spec = spec_for_coco_id(int(class_id))
        if spec is None:
            continue

        confidence = float(confidences[index])
        if confidence < confidence_threshold:
            continue

        bbox = Rectangle.from_xyxy(tuple(xyxy[index])).scale(scale_x, scale_y)
        candidate = RawObjectDetection(
            spec=spec,
            confidence=confidence,
            bbox=bbox,
            center=bbox.center,
        )

        previous = seen.get(spec.key)
        if previous is None or candidate.confidence > previous.confidence:
            seen[spec.key] = candidate

    detections.extend(seen.values())
    return detections
