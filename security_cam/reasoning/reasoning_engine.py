"""Reasoning engine and behavior analysis."""

from dataclasses import dataclass

@dataclass
class ThreatAssessment:
    level: str
    reason: str
    confidence: float

class ReasoningEngine:
    def __init__(self, policy_file: str = "reasoning.yaml"):
        self.policy_file = policy_file

    def evaluate(self, memory, in_restricted_zone: bool = False) -> ThreatAssessment:
        """Evaluate rules and return threat assessment based on memory."""
        identity = memory.identity
        track_type = memory.track_type
        time_in_scene = memory.time_in_scene
        
        # 1. Blacklisted
        if identity == "BLACKLISTED":
            return ThreatAssessment(level="CRITICAL", reason="Known blacklisted individual detected.", confidence=1.0)
            
        # 2. Animals
        if track_type.lower() in ["dog", "cat", "bird", "animal"]:
            return ThreatAssessment(level="INFO", reason=f"Harmless {track_type} detected.", confidence=0.9)
            
        # 3. Employee
        if identity != "UNKNOWN" and "UNKNOWN" not in identity:
            return ThreatAssessment(level="INFO", reason=f"Authorized employee: {identity}.", confidence=0.95)
            
        # 4. Unknown Person in Restricted Zone > 1s
        if "UNKNOWN" in identity and in_restricted_zone and time_in_scene >= 1.0:
            return ThreatAssessment(level="HIGH", reason=f"Unknown person in restricted zone for {time_in_scene:.1f}s.", confidence=0.9)
            
        # 5. Unknown Person with Backpack + multiple visits + > 10m
        if "UNKNOWN" in identity and "backpack" in [obj.lower() for obj in memory.objects] and memory.zone_visits >= 5 and time_in_scene >= 600.0:
            return ThreatAssessment(level="HIGH", reason="Unknown person with backpack, frequent zone visits, long duration.", confidence=0.85)
            
        # 6. Unknown Person (Default)
        if "UNKNOWN" in identity:
            return ThreatAssessment(level="LOW", reason="Unknown person detected.", confidence=0.8)
            
        return ThreatAssessment(level="INFO", reason="Default", confidence=1.0)
