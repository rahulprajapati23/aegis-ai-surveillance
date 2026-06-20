"""Vehicle detection wrapper."""

from dataclasses import dataclass
from typing import List, Tuple
from ..geometry import Rectangle

# COCO classes: bicycle (1), car (2), motorcycle (3), airplane (4), bus (5), train (6), truck (7), boat (8)
VEHICLE_CLASSES = {1, 2, 3, 5, 7}

@dataclass
class VehicleObservation:
    track_id: int
    class_id: int
    confidence: float
    bbox: Rectangle

class VehicleDetector:
    def __init__(self, confidence: float = 0.6):
        self.confidence = confidence

    def parse_detections(self, boxes) -> List[VehicleObservation]:
        """Extract vehicle detections from YOLO results."""
        # Placeholder
        return []
