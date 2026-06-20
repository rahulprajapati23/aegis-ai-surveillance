import cv2
from typing import List, Tuple

class HumanDetector:
    """Detect human bounding boxes using YOLO person class.
    Creates a track even when face is not visible.
    """
    def __init__(self, model, confidence: float = 0.5, min_area: int = 5000):
        self.model = model
        self.confidence = confidence
        self.min_area = min_area

    def detect(self, frame) -> List[Tuple[int, Tuple[int, int, int, int], float]]:
        """Run detection on a frame.
        Returns a list of (track_id_placeholder, bbox_xyxy, confidence).
        Actual track IDs are assigned later by the Tracker.
        """
        # Placeholder implementation – will be replaced with actual YOLO call.
        return []
