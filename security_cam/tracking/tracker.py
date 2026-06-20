"""Advanced tracker managing separate ID spaces."""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import time
from ..geometry import Rectangle

@dataclass
class Track:
    id: str  # e.g., H17, V8
    type: str  # "Human", "Vehicle", "Animal"
    bbox: Rectangle
    confidence: float
    last_seen: float

class Tracker:
    def __init__(self, ttl_seconds: float = 30.0, human_prefix: str = "H", vehicle_prefix: str = "V", animal_prefix: str = "A"):
        self.ttl_seconds = ttl_seconds
        self.human_prefix = human_prefix
        self.vehicle_prefix = vehicle_prefix
        self.animal_prefix = animal_prefix
        
        self.tracks: Dict[str, Track] = {}
        
        # Maps ultralytics ID -> our custom string ID
        self._id_map: Dict[int, str] = {}
        
        # Counters for generating independent IDs
        self._counters = {
            "Human": 0,
            "Vehicle": 0,
            "Animal": 0
        }

    def _get_or_create_id(self, raw_id: int, track_type: str) -> str:
        if raw_id in self._id_map:
            return self._id_map[raw_id]
        
        self._counters[track_type] += 1
        counter_val = self._counters[track_type]
        
        if track_type == "Human":
            new_id = f"{self.human_prefix}{counter_val}"
        elif track_type == "Vehicle":
            new_id = f"{self.vehicle_prefix}{counter_val}"
        else:
            new_id = f"{self.animal_prefix}{counter_val}"
            
        self._id_map[raw_id] = new_id
        return new_id

    def update(self, raw_ids: List[int], track_types: List[str], bboxes: List[Rectangle], confidences: List[float], current_time: float) -> List[Track]:
        """Update tracker state with new observations and return current active tracks in this frame."""
        current_frame_tracks = []
        
        for raw_id, t_type, bbox, conf in zip(raw_ids, track_types, bboxes, confidences):
            custom_id = self._get_or_create_id(raw_id, t_type)
            
            track = Track(
                id=custom_id,
                type=t_type,
                bbox=bbox,
                confidence=conf,
                last_seen=current_time
            )
            self.tracks[custom_id] = track
            current_frame_tracks.append(track)
            
        self._cleanup_stale_tracks(current_time)
        return current_frame_tracks

    def _cleanup_stale_tracks(self, current_time: float):
        """Remove tracks that haven't been seen for ttl_seconds."""
        stale_ids = [tid for tid, track in self.tracks.items() if (current_time - track.last_seen) > self.ttl_seconds]
        for tid in stale_ids:
            del self.tracks[tid]
            
        # Clean up mapping as well
        stale_raw_ids = []
        for raw_id, custom_id in self._id_map.items():
            if custom_id in stale_ids:
                stale_raw_ids.append(raw_id)
        for raw_id in stale_raw_ids:
            del self._id_map[raw_id]

