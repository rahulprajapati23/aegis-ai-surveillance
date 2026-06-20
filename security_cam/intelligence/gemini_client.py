import os
import time
import logging
from PIL import Image
from google import genai
from google.genai import types

from .scene_models import SceneReport

logger = logging.getLogger(__name__)

class GeminiClient:
    """Client for Google's Gemini Vision API."""
    
    def __init__(self, api_key: str | None = None, model_name: str = "gemini-2.5-flash"):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model_name = model_name
        self._client = None
        
        if self.api_key:
            self._client = genai.Client(api_key=self.api_key)
        else:
            logger.warning("GEMINI_API_KEY not set. Gemini integration will be disabled.")

    @property
    def is_enabled(self) -> bool:
        return self._client is not None

    def analyze_scene(self, prompt: str, image: Image.Image, retries: int = 2) -> SceneReport | None:
        """Analyze a scene using Gemini, returning structured SceneReport."""
        if not self.is_enabled:
            return None

        attempt = 0
        while attempt <= retries:
            try:
                # We use structured output format.
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=[image, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SceneReport,
                        temperature=0.4,
                    )
                )
                
                # google-genai structured output can be parsed directly via parsed property
                return response.parsed
                
            except Exception as e:
                attempt += 1
                logger.error(f"Gemini API Error (Attempt {attempt}): {e}")
                if attempt > retries:
                    logger.error("Gemini API retries exhausted.")
                    return None
                time.sleep(2.0 * attempt)
        
        return None
