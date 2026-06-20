"""Voice assistant thread."""

import threading
import queue
import time
import pyttsx3

class VoiceAssistant:
    def __init__(self, tts_engine="pyttsx3", cooldowns=None):
        self.tts_engine = tts_engine
        self.cooldowns = cooldowns or {}
        self.event_queue = queue.Queue()
        self.thread = None
        self._stop_event = threading.Event()
        self._last_played = {}

    def start(self):
        """Start the voice thread."""
        self._stop_event.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop the voice thread."""
        self._stop_event.set()
        if self.thread and self.thread.is_alive():
            # Unblock the queue
            self.event_queue.put(None)
            self.thread.join(timeout=2.0)

    def queue_announcement(self, text: str, event_type: str):
        """Queue an announcement if cooldown allows."""
        now = time.time()
        cooldown = self.cooldowns.get(event_type, 5.0)
        
        if event_type in self._last_played:
            if (now - self._last_played[event_type]) < cooldown:
                return # Still in cooldown
                
        self._last_played[event_type] = now
        self.event_queue.put(text)
        
    def _run(self):
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)
        except Exception as e:
            print(f"TTS Init Error: {e}")
            return
            
        while not self._stop_event.is_set():
            try:
                text = self.event_queue.get(timeout=1.0)
                if text is None:
                    continue
                    
                engine.say(text)
                engine.runAndWait()
                self.event_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"TTS Error: {e}")

