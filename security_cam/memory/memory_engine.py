"""Persistent per-track memory."""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional
import json

@dataclass
class TrackMemory:
    track_id: str
    track_type: str
    first_seen: float
    last_seen: float
    objects: List[str] = field(default_factory=list)
    zone_visits: int = 0
    behavior_flags: List[str] = field(default_factory=list)
    threat_history: List[str] = field(default_factory=list)
    identity: str = "UNKNOWN"
    recognition_history: List[str] = field(default_factory=list)
    vehicle_plate: Optional[str] = None
    
    @property
    def time_in_scene(self) -> float:
        return max(0.0, self.last_seen - self.first_seen)

class MemoryEngine:
    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        self._cache: Dict[str, TrackMemory] = {}

    def update_track(
        self, 
        track_id: str, 
        track_type: str, 
        current_time: float, 
        objects: List[str] = None, 
        in_zone: bool = False, 
        identity: str = "UNKNOWN",
        plate: str = None
    ) -> TrackMemory:
        """Update memory with new observation."""
        if track_id not in self._cache:
            self._cache[track_id] = TrackMemory(
                track_id=track_id,
                track_type=track_type,
                first_seen=current_time,
                last_seen=current_time,
                identity=identity
            )
        
        mem = self._cache[track_id]
        mem.last_seen = current_time
        
        if identity != "UNKNOWN":
            mem.identity = identity
            if identity not in mem.recognition_history:
                mem.recognition_history.append(identity)
                
        if plate and plate != "PLATE READ FAILED":
            mem.vehicle_plate = plate
            
        if objects:
            # Merge unique objects
            current_objs = set(mem.objects)
            current_objs.update(objects)
            mem.objects = list(current_objs)
            
        return mem

    def get_memory(self, track_id: str) -> Optional[TrackMemory]:
        """Retrieve memory for a given track."""
        return self._cache.get(track_id)
        
    def add_behavior_flag(self, track_id: str, flag: str):
        if track_id in self._cache and flag not in self._cache[track_id].behavior_flags:
            self._cache[track_id].behavior_flags.append(flag)
            
    def increment_zone_visit(self, track_id: str):
        if track_id in self._cache:
            self._cache[track_id].zone_visits += 1

    def append_threat(self, track_id: str, threat: str):
        if track_id in self._cache and (not self._cache[track_id].threat_history or self._cache[track_id].threat_history[-1] != threat):
            self._cache[track_id].threat_history.append(threat)

    def cleanup_stale(self, active_track_ids: List[str]):
        """Remove tracks from cache that are no longer active."""
        stale = [tid for tid in self._cache.keys() if tid not in active_track_ids]
        for tid in stale:
            del self._cache[tid]

