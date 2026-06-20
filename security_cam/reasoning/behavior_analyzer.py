"""Behavior analyzer."""

class BehaviorAnalyzer:
    def __init__(self, loitering_time: float = 30.0):
        self.loitering_time = loitering_time

    def analyze(self, memory, current_time: float):
        """Detect loitering, running, repeated zone visits, etc."""
        flags = []
        duration = current_time - memory.first_seen
        
        if duration >= self.loitering_time:
            flags.append("LOITERING")
            
        if memory.zone_visits >= 3:
            flags.append("FREQUENT_ZONE_VISITS")
            
        return flags

