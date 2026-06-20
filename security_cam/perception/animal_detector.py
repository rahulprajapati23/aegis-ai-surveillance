"""Animal detection wrapper."""

from dataclasses import dataclass
from typing import List, Tuple
from ..geometry import Rectangle

# COCO classes: bird (14), cat (15), dog (16), horse (17), sheep (18), cow (19), elephant (20), bear (21), zebra (22), giraffe (23)
ANIMAL_CLASSES = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}

@dataclass
class AnimalObservation:
    track_id: int
    class_id: int
    confidence: float
    bbox: Rectangle

class AnimalDetector:
    def __init__(self, confidence: float = 0.4):
        self.confidence = confidence

    def parse_detections(self, boxes) -> List[AnimalObservation]:
        """Extract animal detections from YOLO results."""
        # Placeholder
        return []
