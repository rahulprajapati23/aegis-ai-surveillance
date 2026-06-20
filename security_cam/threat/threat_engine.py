"""Threat Engine for assigning final threat levels."""

class ThreatLevel:
    NONE = "NONE"
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

class ThreatEngine:
    def __init__(self):
        pass

    def assign_level(self, memory, behavior_flags, zone_violation, identity, duration):
        """Determine threat level based on rules."""
        if identity.access_level == "EMPLOYEE":
            return ThreatLevel.NONE
            
        if identity.access_level == "BLACKLISTED":
            return ThreatLevel.CRITICAL
            
        if zone_violation:
            if duration >= 5.0 or "LOITERING" in behavior_flags:
                return ThreatLevel.HIGH
            return ThreatLevel.MEDIUM
            
        if "FREQUENT_ZONE_VISITS" in behavior_flags:
            return ThreatLevel.MEDIUM
            
        return ThreatLevel.LOW
