"""Object detection wrapper."""

from typing import List, Tuple
from ..geometry import Rectangle
from ..objects import parse_object_detections as old_parse

class ObjectDetector:
    def __init__(self, confidence: float = 0.5):
        self.confidence = confidence

    def parse_detections(self, class_ids, confidences, xyxy, scale_x, scale_y):
        return old_parse(
            class_ids, 
            confidences, 
            xyxy, 
            confidence_threshold=self.confidence, 
            scale_x=scale_x, 
            scale_y=scale_y
        )
