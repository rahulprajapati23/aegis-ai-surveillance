from typing import Any
import json
from .scene_models import SceneReport

class ReportBuilder:
    """Formats Gemini reports for Database and Voice Agent consumption."""
    
    @staticmethod
    def format_for_database(report: SceneReport, model_name: str) -> dict[str, Any]:
        """Converts SceneReport into dictionary mapping to DB columns."""
        return {
            "gemini_summary": report.summary,
            "gemini_threat_notes": json.dumps(
                {
                    "detailed_observations": report.detailed_observations,
                    "suspicious_elements": report.suspicious_elements,
                    "threat_analysis_reasoning": report.threat_analysis.reasoning,
                    "security_recommendation": report.security_recommendation,
                }
            ),
            "gemini_model": model_name,
            "gemini_event_type": report.threat_analysis.threat_level
        }
        
    @staticmethod
    def extract_voice_announcement(report: SceneReport) -> str:
        """Extracts the prioritized voice announcement."""
        return report.voice_announcement
