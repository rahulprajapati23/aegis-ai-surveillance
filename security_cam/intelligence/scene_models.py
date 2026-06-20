from pydantic import BaseModel, Field
from typing import List, Optional

class ThreatAnalysis(BaseModel):
    is_suspicious: bool = Field(description="Whether the scene contains suspicious or threatening activity.")
    threat_level: str = Field(description="Assessed threat level: LOW, INFO, HIGH, or CRITICAL.")
    reasoning: str = Field(description="Detailed explanation of why this threat level was assigned.")

class SceneReport(BaseModel):
    summary: str = Field(description="A concise summary of what is happening in the scene.")
    detailed_observations: List[str] = Field(description="List of key observations (people, objects, behaviors).")
    suspicious_elements: List[str] = Field(description="List of any unusual or suspicious elements.")
    threat_analysis: ThreatAnalysis
    security_recommendation: str = Field(description="Actionable recommendation for security personnel.")
    voice_announcement: str = Field(description="A short, clear sentence to be spoken by the voice assistant.")
