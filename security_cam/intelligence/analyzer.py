import logging
from PIL import Image

from .gemini_client import GeminiClient
from .prompts import build_scene_prompt
from .scene_models import SceneReport

logger = logging.getLogger(__name__)

class SceneAnalyzer:
    """Orchestrates building prompts and requesting Gemini analysis."""
    
    def __init__(self, client: GeminiClient):
        self.client = client
        
    def analyze(self, image: Image.Image, mem_data: dict) -> SceneReport | None:
        """Runs the Gemini analysis workflow."""
        prompt = build_scene_prompt(
            track_id=mem_data.get("track_id", "UNKNOWN"),
            identity=mem_data.get("identity", "UNKNOWN"),
            threat_level=mem_data.get("threat_level", "UNKNOWN"),
            objects=mem_data.get("objects", []),
            zone_duration=mem_data.get("zone_duration", 0.0),
            zone_visits=mem_data.get("zone_visits", 0),
            behavior_flags=mem_data.get("behavior_flags", []),
            vehicle_plate=mem_data.get("vehicle_plate")
        )
        
        logger.info(f"Requesting Gemini scene analysis for Track {mem_data.get('track_id')}...")
        report = self.client.analyze_scene(prompt, image)
        if report:
            logger.info("Gemini analysis completed successfully.")
        return report
