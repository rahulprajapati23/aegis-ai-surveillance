"""Extensible registry of detectable security object classes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ThreatCategory(str, Enum):
    PERSONAL = "personal"
    CONTAINER = "container"
    ELECTRONICS = "electronics"
    FURNITURE = "furniture"
    WEAPON = "weapon"
    PROTECTIVE = "protective"


@dataclass(frozen=True)
class ObjectClassSpec:
    """Describes one detectable or future-detectable object type."""

    key: str
    display_name: str
    coco_class_id: int | None
    threat_category: ThreatCategory
    enabled: bool = True
    ui_short_name: str | None = None

    @property
    def label(self) -> str:
        return self.ui_short_name or self.display_name


# COCO-backed classes active in the current pipeline.
ACTIVE_OBJECT_SPECS: tuple[ObjectClassSpec, ...] = (
    ObjectClassSpec("backpack", "Backpack", 24, ThreatCategory.PERSONAL),
    ObjectClassSpec("handbag", "Handbag", 26, ThreatCategory.PERSONAL, ui_short_name="Handbag"),
    ObjectClassSpec("suitcase", "Suitcase", 28, ThreatCategory.CONTAINER),
    ObjectClassSpec("bottle", "Bottle", 39, ThreatCategory.PERSONAL),
    ObjectClassSpec("chair", "Chair", 56, ThreatCategory.FURNITURE),
    ObjectClassSpec("laptop", "Laptop", 63, ThreatCategory.ELECTRONICS),
    ObjectClassSpec("cell_phone", "Cell Phone", 67, ThreatCategory.ELECTRONICS, ui_short_name="Phone"),
    ObjectClassSpec(
        "box",
        "Box",
        None,
        ThreatCategory.CONTAINER,
        enabled=False,
    ),
)

# Reserved for future custom-model classes. Not enabled for inference.
FUTURE_OBJECT_SPECS: tuple[ObjectClassSpec, ...] = (
    ObjectClassSpec("knife", "Knife", None, ThreatCategory.WEAPON, enabled=False),
    ObjectClassSpec("gun", "Gun", None, ThreatCategory.WEAPON, enabled=False),
    ObjectClassSpec("crowbar", "Crowbar", None, ThreatCategory.WEAPON, enabled=False),
    ObjectClassSpec("hammer", "Hammer", None, ThreatCategory.WEAPON, enabled=False),
    ObjectClassSpec("helmet", "Helmet", None, ThreatCategory.PROTECTIVE, enabled=False),
    ObjectClassSpec("face_mask", "Face Mask", None, ThreatCategory.PROTECTIVE, enabled=False),
)

ALL_OBJECT_SPECS: tuple[ObjectClassSpec, ...] = ACTIVE_OBJECT_SPECS + FUTURE_OBJECT_SPECS

COCO_ID_TO_SPEC: dict[int, ObjectClassSpec] = {
    spec.coco_class_id: spec
    for spec in ALL_OBJECT_SPECS
    if spec.enabled and spec.coco_class_id is not None
}

ENABLED_COCO_CLASS_IDS: tuple[int, ...] = tuple(sorted(COCO_ID_TO_SPEC))
PERSON_COCO_CLASS_ID = 0

LARGE_PACKAGE_AREA_RATIO = 0.12
MULTIPLE_OBJECT_TYPE_THRESHOLD = 3


def spec_for_coco_id(class_id: int) -> ObjectClassSpec | None:
    return COCO_ID_TO_SPEC.get(class_id)


def display_names_for_ui(names: tuple[str, ...]) -> str:
    if not names:
        return "None"
    return ", ".join(names)
