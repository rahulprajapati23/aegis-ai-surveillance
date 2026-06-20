"""Voice service using direct Win32 SAPI5 COM API — fully independent of OpenCV.

ROOT CAUSE (documented):
    pyttsx3 uses comtypes SAPI5 driver. engine.runAndWait() runs a Windows message pump.
    When cv2.VideoCapture(CAP_DSHOW) opens, it calls CoInitializeEx(COINIT_MULTITHREADED)
    on the main thread (MTA). cv2.waitKey() then runs its own message loop.
    SAPI5 COM objects are STA — their completion callbacks must marshal through the main
    thread's message queue. Since OpenCV consumes all messages, pyttsx3's runAndWait()
    blocks forever waiting for a callback that never arrives.

ARCHITECTURE FIX:
    - Replace pyttsx3 entirely with direct win32com.client.Dispatch("SAPI.SpVoice")
    - Call pythoncom.CoInitialize() at the START of the voice thread (creates STA context
      for the thread — completely independent of what the main/OpenCV thread does)
    - Use SpVoice.Speak(text, SVSFDefault=0) which is synchronous at the audio driver
      level and does NOT require a Windows message pump
    - Voice thread is now 100% decoupled from OpenCV's COM/message state

THREAD STRUCTURE:
    Main Thread         → Enrollment UI, OpenCV loop, cv2.waitKey()
    Voice Thread        → SAPI5 SpVoice, pythoncom STA, Speak() blocking calls
    (completely separate — no shared COM context, no shared message queue)
"""

import threading
import time
from enum import Enum

try:
    import pythoncom
    import win32com.client
    _SAPI_AVAILABLE = True
except ImportError:
    _SAPI_AVAILABLE = False
    print("[VoiceService] WARNING: pywin32 not found. Voice disabled.")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
HEARTBEAT_INTERVAL: float = 5.0   # Print [VOICE THREAD ALIVE] every N seconds
REPEAT_INTERVAL: float = 3.0      # Seconds before repeating the same message (3s = persistent guidance)


# ---------------------------------------------------------------------------
# VoiceService — direct SAPI5 Win32 COM, isolated from OpenCV
# ---------------------------------------------------------------------------

class VoiceService:
    """Persistent background TTS thread using SAPI5 SpVoice directly.

    Key properties:
        - Does NOT use pyttsx3 (avoids runAndWait/message-pump conflict with OpenCV)
        - Thread calls CoInitialize() for its own STA COM context on startup
        - SpVoice.Speak() blocks at audio driver level, not COM/message-pump level
        - Heartbeat log every 5s confirms thread is alive
        - Auto-recovers by reinitializing SpVoice on any exception
        - Thread is daemon=True so it dies with the main process
    """

    def __init__(self) -> None:
        self._pending: str = ""
        self._pending_lock = threading.Lock()
        self._pending_event = threading.Event()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._init_failed = False

        # Repeat-interval tracking
        self._last_spoken: str = ""
        self._last_spoken_time: float = 0.0

        print("[VoiceService] Starting voice worker thread...")
        self._thread = threading.Thread(
            target=self._speech_worker,
            daemon=True,
            name="VoiceSAPI5",
        )
        self._thread.start()

        # Block until SAPI5 is initialized (or timeout)
        if self._ready_event.wait(timeout=5.0):
            if not self._init_failed:
                print("[VoiceService] [OK] Voice engine ready (SAPI5 SpVoice).")
                self._enqueue_direct("Voice assistant initialized successfully.")
            else:
                print("[VoiceService] [FAIL] Voice engine initialization failed.")
        else:
            print("[VoiceService] [FAIL] Voice engine timed out after 5 seconds.")
            self._init_failed = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def speak(self, text: str, min_interval: float = REPEAT_INTERVAL, force: bool = False) -> None:
        """Request speech. Thread-safe. Non-blocking (enqueues and returns immediately)."""
        if self._init_failed or not text:
            return

        now = time.time()
        if (not force
                and text == self._last_spoken
                and (now - self._last_spoken_time) < min_interval):
            return   # Same message, interval not elapsed

        self._last_spoken = text
        self._last_spoken_time = now
        print(f"[VoiceService] Message added: \"{text[:70]}\"")
        self._enqueue_direct(text)

    def shutdown(self) -> None:
        """Stop the voice thread cleanly."""
        print("[VoiceService] Shutting down...")
        self._stop_event.set()
        self._pending_event.set()       # Wake thread so it sees stop_event
        self._thread.join(timeout=4.0)
        print("[VoiceService] Voice thread stopped.")

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _enqueue_direct(self, text: str) -> None:
        with self._pending_lock:
            self._pending = text
        self._pending_event.set()

    def _speech_worker(self) -> None:
        """
        Background thread main loop.

        COM isolation strategy:
            1. CoInitialize() → creates STA apartment for THIS thread only.
               Completely independent of what cv2 does to the main thread.
            2. SpVoice is created in this thread's STA context.
            3. SpVoice.Speak(text, 0) blocks here without needing any message pump.
            4. CoUninitialize() on exit.
        """
        print("[VoiceService] Worker thread entered.")

        # ---- COM Initialization (MUST be first thing in thread) ----
        if _SAPI_AVAILABLE:
            try:
                pythoncom.CoInitialize()   # STA context for this thread
                print("[VoiceService] COM initialized (STA) for voice thread.")
            except Exception as e:
                print(f"[VoiceService] CoInitialize warning (may be OK): {e}")

        # ---- SAPI5 SpVoice initialization ----
        speaker = self._init_speaker()
        if speaker is None:
            self._init_failed = True
            self._ready_event.set()
            print("[VoiceService] Worker exiting: SAPI5 init failed.")
            return

        self._ready_event.set()

        last_heartbeat = time.time()

        while not self._stop_event.is_set():
            # ---- Heartbeat ----
            now = time.time()
            if now - last_heartbeat >= HEARTBEAT_INTERVAL:
                print(f"[VOICE THREAD ALIVE] {time.strftime('%H:%M:%S')} | thread={threading.current_thread().name}")
                last_heartbeat = now

            # ---- Wait for pending speech (1s timeout for heartbeat checks) ----
            triggered = self._pending_event.wait(timeout=1.0)

            if self._stop_event.is_set():
                break

            if not triggered:
                continue

            # ---- Grab the pending utterance ----
            with self._pending_lock:
                text = self._pending
                self._pending = ""
            self._pending_event.clear()

            if not text:
                continue

            # ---- Speak it (synchronous, no message pump needed) ----
            print(f"[VoiceService] Speaking: \"{text[:70]}\"")
            try:
                SVSFDefault = 0   # Synchronous — blocks until speech completes
                speaker.Speak(text, SVSFDefault)
                print(f"[VoiceService] Message completed: \"{text[:50]}\"")
            except Exception as err:
                print(f"[VoiceService] [FAIL] Speech exception: {err}")
                print("[VoiceService] Attempting to reinitialize SpVoice...")
                speaker = self._init_speaker()
                if speaker is None:
                    print("[VoiceService] Thread restarted: reinitialization failed. Stopping voice.")
                    break
                else:
                    print("[VoiceService] Thread restarted: SpVoice reinitialized successfully.")
                    # Retry speaking the same text
                    try:
                        speaker.Speak(text, 0)
                    except Exception as retry_err:
                        print(f"[VoiceService] Retry failed: {retry_err}")

        # ---- COM Cleanup ----
        if _SAPI_AVAILABLE:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass

        print("[VoiceService] Worker thread exiting.")

    def _init_speaker(self):
        """Create and configure a SAPI5 SpVoice COM object. Returns speaker or None."""
        if not _SAPI_AVAILABLE:
            return None
        try:
            speaker = win32com.client.Dispatch("SAPI.SpVoice")
            speaker.Rate = -1       # -10 (slow) to +10 (fast). -1 is clear and professional.
            speaker.Volume = 100    # 0-100

            # Prefer Microsoft Zira (female, US English) if available
            voices = speaker.GetVoices()
            selected = None
            for i in range(voices.Count):
                v = voices.Item(i)
                desc = v.GetDescription().lower()
                if "zira" in desc:
                    selected = v
                    break
            if selected is None and voices.Count > 0:
                selected = voices.Item(0)
            if selected is not None:
                speaker.Voice = selected
                print(f"[VoiceService] Voice selected: {selected.GetDescription()}")

            return speaker
        except Exception as err:
            print(f"[VoiceService] [FAIL] SpVoice creation failed: {err}")
            return None


# ---------------------------------------------------------------------------
# Voice state taxonomy
# ---------------------------------------------------------------------------

class VoiceState(str, Enum):
    NO_FACE = "NO_FACE"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    LOW_LIGHT = "LOW_LIGHT"
    OVEREXPOSED = "OVEREXPOSED"
    BLUR = "BLUR"
    FACE_OUTSIDE_BOX = "FACE_OUTSIDE_BOX"
    MOVE_CLOSER = "MOVE_CLOSER"
    MOVE_AWAY = "MOVE_AWAY"
    FACE_NOT_CENTERED = "FACE_NOT_CENTERED"
    TURN_RIGHT = "TURN_RIGHT"
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT_MORE = "TURN_RIGHT_MORE"
    TURN_LEFT_MORE = "TURN_LEFT_MORE"
    WRONG_DIRECTION_RIGHT = "WRONG_DIRECTION_RIGHT"
    WRONG_DIRECTION_LEFT = "WRONG_DIRECTION_LEFT"
    POSE_DETECTED = "POSE_DETECTED"
    HOLD_STILL = "HOLD_STILL"
    CAPTURING = "CAPTURING"
    COMPLETED = "COMPLETED"


# ---------------------------------------------------------------------------
# VoiceAssistantManager — state-driven guidance with periodic repetition
# ---------------------------------------------------------------------------

class VoiceAssistantManager:
    """Controls what the voice assistant says, when to repeat, and state transitions.

    Rules:
        - State or message changes → speak immediately.
        - Same state for > REPEAT_INTERVAL seconds → repeat the message.
        - This ensures the user is never left in silence.
    """

    REPEAT_INTERVAL: float = REPEAT_INTERVAL

    def __init__(self, voice_service: VoiceService) -> None:
        self.voice = voice_service
        self.current_state: VoiceState | None = None
        self.current_message: str = ""
        self.last_spoken_time: float = 0.0

    def update_state(self, new_state: VoiceState, message: str) -> None:
        """Evaluate whether to speak based on state change or repeat interval."""
        now = time.time()

        state_changed = (new_state != self.current_state)
        message_changed = (message != self.current_message)
        repeat_due = (now - self.last_spoken_time) >= self.REPEAT_INTERVAL

        if state_changed or message_changed:
            self.current_state = new_state
            self.current_message = message
            self.voice.speak(message, force=True)
            self.last_spoken_time = now
        elif repeat_due:
            self.voice.speak(message, force=True)
            self.last_spoken_time = now
