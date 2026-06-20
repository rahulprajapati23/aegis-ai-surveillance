"""Geometry helpers used by detection and intrusion calculations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rectangle:
    """Axis-aligned rectangle expressed in XYXY pixel coordinates."""

    left: float
    top: float
    right: float
    bottom: float

    @classmethod
    def from_xyxy(cls, values: tuple[float, float, float, float]) -> "Rectangle":
        x1, y1, x2, y2 = values
        return cls(left=float(x1), top=float(y1), right=float(x2), bottom=float(y2))

    @property
    def width(self) -> float:
        return max(0.0, self.right - self.left)

    @property
    def height(self) -> float:
        return max(0.0, self.bottom - self.top)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.left + self.right) / 2.0, (self.top + self.bottom) / 2.0)

    def contains_point(self, point: tuple[float, float]) -> bool:
        x, y = point
        return self.left <= x <= self.right and self.top <= y <= self.bottom

    def intersection_area(self, other: "Rectangle") -> float:
        inter_left = max(self.left, other.left)
        inter_top = max(self.top, other.top)
        inter_right = min(self.right, other.right)
        inter_bottom = min(self.bottom, other.bottom)

        inter_width = max(0.0, inter_right - inter_left)
        inter_height = max(0.0, inter_bottom - inter_top)
        return inter_width * inter_height

    def overlap_ratio(self, other: "Rectangle") -> float:
        """Return the percentage of this rectangle covered by the other."""
        if self.area <= 0.0:
            return 0.0
        return self.intersection_area(other) / self.area

    def scale(self, scale_x: float, scale_y: float) -> "Rectangle":
        return Rectangle(
            left=self.left * scale_x,
            top=self.top * scale_y,
            right=self.right * scale_x,
            bottom=self.bottom * scale_y,
        )

    def to_int_xyxy(self) -> tuple[int, int, int, int]:
        return (int(round(self.left)), int(round(self.top)), int(round(self.right)), int(round(self.bottom)))

    def clamp_point(self, point: tuple[float, float]) -> tuple[int, int]:
        x, y = point
        clamped_x = min(max(int(round(x)), int(round(self.left))), int(round(self.right)))
        clamped_y = min(max(int(round(y)), int(round(self.top))), int(round(self.bottom)))
        return clamped_x, clamped_y
