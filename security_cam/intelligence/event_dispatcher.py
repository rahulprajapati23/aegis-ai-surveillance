import queue
import threading
import logging
import cv2
from PIL import Image
from typing import Callable, Any

from .analyzer import SceneAnalyzer
from .scene_models import SceneReport

logger = logging.getLogger(__name__)

class EventDispatcher:
    """Daemon thread for queuing and executing Gemini requests to avoid blocking YOLO."""
    
    def __init__(self, analyzer: SceneAnalyzer, on_report_ready: Callable[[SceneReport, dict], None]):
        self.analyzer = analyzer
        self.on_report_ready = on_report_ready
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        
        # Track recent analyses to avoid spamming the API for the same event
        self._recent_dispatches = {}

    def dispatch(self, frame_bgr: Any, mem_data: dict, force: bool = False):
        """Submit an event for Gemini analysis."""
        track_id = mem_data.get("track_id")
        threat_level = mem_data.get("threat_level")
        
        if not force:
            # Drop normal tracking / known employees (INFO level)
            if threat_level in ["INFO", "NONE"]:
                return
            
            # Simple rate limit per track
            if track_id in self._recent_dispatches:
                # E.g. only analyze once per HIGH/CRITICAL incident
                return

        if track_id:
            self._recent_dispatches[track_id] = True

        # Compress frame on the main thread so we hold the pixels fast, then queue
        try:
            # Resize image to save Gemini bandwidth
            resized = cv2.resize(frame_bgr, (640, 360))
            # Convert BGR to RGB
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
            
            # Compress to JPEG in memory
            # Instead of writing to disk, PIL handles it in generate_content, 
            # but we can do a save to BytesIO if we want strict sizing.
            # google-genai accepts PIL images directly and handles conversion.
            self._queue.put((pil_image, mem_data))
        except Exception as e:
            logger.error(f"Failed to prep image for Gemini: {e}")

    def _worker(self):
        """Background worker thread."""
        while True:
            try:
                image, mem_data = self._queue.get()
                report = self.analyzer.analyze(image, mem_data)
                if report:
                    self.on_report_ready(report, mem_data)
            except Exception as e:
                logger.error(f"EventDispatcher worker error: {e}")
            finally:
                self._queue.task_done()
