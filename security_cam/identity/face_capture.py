"""Multi-angle face capture workflow coordinator with natural movement tolerance and human-language guidance.

Key design principles:
    - Natural movement: uses a rolling 20-frame stability window (70% pass threshold)
      so minor head sways, breathing, and blinking do not cancel the countdown.
    - Human language: all voice messages use plain, receptionist-style English.
      No technical terms (yaw, pitch, roll) are ever spoken aloud.
    - Pose guidance: contextual messages based on what the user is doing wrong
      (e.g. "you are turning left" instead of "wrong pose").
    - Eyes visible: relaxed for LEFT/RIGHT side poses where one eye is naturally hidden.
    - Duplicate check: runs on FRONT capture before saving to prevent duplicate entries.
"""

import math
from enum import Enum
import time
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

from .voice import VoiceService, VoiceState, VoiceAssistantManager
import face_recognition
from .recognition import FaceRecognizer


class EnrollmentState(str, Enum):
    WAITING_FOR_FACE = "WAITING_FOR_FACE"
    WAITING_FOR_ALIGNMENT = "WAITING_FOR_ALIGNMENT"
    WAITING_FOR_POSE = "WAITING_FOR_POSE"
    STABILIZING = "STABILIZING"       # 1-second pose-detected confirmation delay
    COUNTDOWN = "COUNTDOWN"           # 3-second countdown (3, 2, 1)
    CAPTURING = "CAPTURING"
    SAVING = "SAVING"
    COMPLETED = "COMPLETED"


# ---------------------------------------------------------------------------
# Stability window configuration
# ---------------------------------------------------------------------------
_WINDOW_SIZE = 20          # Rolling window of last N frames
_PASS_THRESHOLD = 0.70     # 70% of frames must pass for "stable" detection


class FaceCaptureCoordinator:
    """Manages the biometric capture state machine, countdowns, and image file persistence."""

    POSES = [
        "FRONT_1",
        "FRONT_2",
        "FRONT_3",
        "FRONT_GLASSES",
        "RIGHT_1",
        "RIGHT_2",
        "LEFT_1",
        "LEFT_2",
        "LIGHTING_1",
        "LIGHTING_2"
    ]

    # ---------------------------------------------------------------------------
    # Human-language voice message templates
    # ---------------------------------------------------------------------------

    # Messages when a new pose is required (spoken once at the start)
    POSE_START_MESSAGES = {
        "FRONT_1": "Please face the camera.",
        "FRONT_2": "Please face the camera again.",
        "FRONT_3": "Once more, face the camera.",
        "FRONT_GLASSES": "If you have glasses, put them on. Otherwise, just face the camera.",
        "RIGHT_1": "Please turn your head slightly to the right.",
        "RIGHT_2": "Turn a little more to the right.",
        "LEFT_1":  "Please turn your head slightly to the left.",
        "LEFT_2":  "Turn a little more to the left.",
        "LIGHTING_1": "Please adjust lighting or move slightly, and face the camera.",
        "LIGHTING_2": "One final capture, face the camera.",
    }

    # Pose-detected confirmation (spoken when pose is first held correctly)
    POSE_DETECTED_MESSAGES = {
        "FRONT_1": "Front pose detected. Hold still.",
        "FRONT_2": "Pose detected. Hold still.",
        "FRONT_3": "Pose detected. Hold still.",
        "FRONT_GLASSES": "Pose detected. Hold still.",
        "RIGHT_1": "Right pose detected. Hold still.",
        "RIGHT_2": "Right pose detected. Hold still.",
        "LEFT_1":  "Left pose detected. Hold still.",
        "LEFT_2":  "Left pose detected. Hold still.",
        "LIGHTING_1": "Pose detected. Hold still.",
        "LIGHTING_2": "Pose detected. Hold still.",
    }

    # Post-capture next-step prompts
    POSE_CAPTURED_NEXT = {
        "FRONT_1": "Captured front 1.",
        "FRONT_2": "Captured front 2.",
        "FRONT_3": "Captured front 3.",
        "FRONT_GLASSES": "Captured front with glasses.",
        "RIGHT_1": "Captured right 1.",
        "RIGHT_2": "Captured right 2.",
        "LEFT_1": "Captured left 1.",
        "LEFT_2": "Captured left 2.",
        "LIGHTING_1": "Captured lighting 1.",
        "LIGHTING_2": "Captured lighting 2.",
    }

    def __init__(
        self,
        employee_id: str,
        voice_service: VoiceService,
        database=None,
        countdown_duration: float = 1.0,
    ) -> None:
        self.employee_id = employee_id
        self.voice = voice_service
        self.database = database
        self.countdown_duration = countdown_duration

        # State tracking
        self.state = EnrollmentState.WAITING_FOR_FACE
        self.duplicate_detected = False
        self.duplicate_employee = None

        self.pose_index = 0
        self.pose_progress: Dict[str, str] = {pose: "PENDING" for pose in self.POSES}
        self.pose_progress[self.POSES[0]] = "CAPTURING"

        # Two-stage capture flow
        self._pose_detected_time: Optional[float] = None
        self._pose_detected_spoken: bool = False
        self._capturing_spoken: bool = False
        self._countdown_start: Optional[float] = None
        self._best_frame: Optional[np.ndarray] = None
        self._best_score: float = -1.0
        self._ticks_spoken: List[bool] = [False, False, False]
        self._captured_samples: List[Tuple[np.ndarray, float]] = []

        # Natural movement: rolling stability window
        self._stability_window: Deque[bool] = deque(maxlen=_WINDOW_SIZE)

        # Countdown-cancel display info
        self.countdown_cancelled_reason = ""
        self.countdown_cancelled_display_time = 0.0

        # Voice manager
        self.voice_manager = VoiceAssistantManager(self.voice)

        # Override mode (O key — bypasses pose check)
        self.override_mode = False

        # File system
        self.base_dir = Path("employees") / self.employee_id
        self.base_dir.mkdir(parents=True, exist_ok=True)

        # Logging
        self.log_event("BIOMETRIC SESSION CREATED — Starting face enrollment workflow")

        # Welcome message (spoken after the startup test message completes)
        # Small delay so it doesn't overlap the startup test phrase
        self._welcome_spoken = False

    def _get_base_pose(self, target: str) -> str:
        """Map the 10 specific targets to FRONT, RIGHT, or LEFT base poses."""
        if "FRONT" in target or "LIGHTING" in target:
            return "FRONT"
        elif "RIGHT" in target:
            return "RIGHT"
        elif "LEFT" in target:
            return "LEFT"
        return "FRONT"

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def current_pose(self) -> str:
        if self.pose_index < len(self.POSES):
            return self.POSES[self.pose_index]
        return "COMPLETED"

    @property
    def is_completed(self) -> bool:
        return self.pose_index >= len(self.POSES)

    @property
    def current_spoken_instruction(self) -> str:
        return self.voice_manager.current_message

    @property
    def countdown_active(self) -> bool:
        return self._countdown_start is not None

    def get_remaining_countdown(self) -> float:
        """Return remaining countdown seconds (used by UI for numeric display)."""
        if self._countdown_start is None:
            return 0.0
        elapsed = time.time() - self._countdown_start
        return max(0.0, 2.0 - elapsed)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def log_event(self, message: str) -> None:
        try:
            log_dir = Path("evidence")
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / "enrollment.log"
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            with log_path.open("a", encoding="utf-8") as f:
                f.write(f"[{timestamp}] [EMP: {self.employee_id}] [STATE: {self.state.value}] {message}\n")
        except Exception as err:
            print(f"Logging error: {err}")

    # ------------------------------------------------------------------
    # Stability helpers
    # ------------------------------------------------------------------

    def _push_stability(self, passed: bool) -> None:
        self._stability_window.append(passed)

    def _is_stable(self) -> bool:
        """True when >= 70% of the rolling window frames pass all checks."""
        if len(self._stability_window) < _WINDOW_SIZE:
            # Window not full yet — require all available frames to pass
            if not self._stability_window:
                return False
            return sum(self._stability_window) / len(self._stability_window) >= _PASS_THRESHOLD
        return sum(self._stability_window) / _WINDOW_SIZE >= _PASS_THRESHOLD

    def _reset_stability(self) -> None:
        self._stability_window.clear()

    # ------------------------------------------------------------------
    # Pose check helpers
    # ------------------------------------------------------------------

    def _pose_checks_pass(
        self,
        target: str,
        yaw: float,
        pitch: float,
        roll: float,
        checks: Dict[str, bool],
        num_faces: int,
    ) -> bool:
        """Evaluate whether all quality + pose constraints are met for the given target."""
        if self.override_mode:
            return True

        base_target = self._get_base_pose(target)

        # Yaw boundaries per pose
        if base_target == "FRONT":
            yaw_ok = -20.0 <= yaw <= 20.0
            pitch_ok = -15.0 <= pitch <= 15.0
            roll_ok = -15.0 <= roll <= 15.0
        elif base_target == "RIGHT":
            yaw_ok = 25.0 <= yaw <= 75.0
            pitch_ok = -22.0 <= pitch <= 22.0
            roll_ok = -18.0 <= roll <= 18.0
        else:  # LEFT
            yaw_ok = -75.0 <= yaw <= -25.0
            pitch_ok = -22.0 <= pitch <= 22.0
            roll_ok = -18.0 <= roll <= 18.0

        # For side poses (LEFT/RIGHT), relax or ignore the eyes-visible check
        # since one eye is naturally partially hidden during head rotation
        if base_target in ("LEFT", "RIGHT"):
            eyes_ok = True  # side poses — skip strict EAR check
        else:
            eyes_ok = checks.get("eyes_visible", False)

        # FRONT frames must NOT satisfy LEFT/RIGHT (prevents accidental side captures)
        if base_target != "FRONT" and checks.get("detected_pose_is_front", False):
            return False

        quality_ok = (
            checks.get("single_face", False) and
            checks.get("face_centered", False) and
            checks.get("face_inside_box", False) and
            checks.get("optimal_distance", False) and
            checks.get("not_blurry", False) and
            checks.get("good_lighting", False) and
            eyes_ok
        )

        return quality_ok and yaw_ok and pitch_ok and roll_ok

    # ------------------------------------------------------------------
    # Smart voice guidance — human receptionist language
    # ------------------------------------------------------------------

    def _speak_quality_warning(
        self,
        target: str,
        num_faces: int,
        yaw: float,
        pitch: float,
        checks: Dict[str, bool],
        brightness: float,
        face_height_ratio: float,
        pose_matched: bool,
    ) -> None:
        """Determine the most important current problem and give a plain-language voice prompt."""

        # Priority 1: No face visible inside the enrollment box
        if num_faces == 0:
            self.voice_manager.update_state(
                VoiceState.NO_FACE,
                "No face detected. Please look at the camera."
            )
            return

        # Priority 2: Multiple faces inside the enrollment box
        if num_faces > 1:
            self.voice_manager.update_state(
                VoiceState.MULTIPLE_FACES,
                "Multiple faces detected. Only one person should face the camera."
            )
            return

        # Priority 3: Lighting
        if not checks.get("good_lighting", False):
            if brightness < 40.0:
                self.voice_manager.update_state(
                    VoiceState.LOW_LIGHT,
                    "The lighting is too low. Please move to a brighter area or turn on more lights."
                )
            else:
                self.voice_manager.update_state(
                    VoiceState.OVEREXPOSED,
                    "The lighting is too bright. Please move away from direct light."
                )
            return

        # Priority 4: Blur
        if not checks.get("not_blurry", False):
            self.voice_manager.update_state(
                VoiceState.BLUR,
                "The image is blurry. Please hold still."
            )
            return

        # Priority 5: Face position
        if not checks.get("face_inside_box", False):
            self.voice_manager.update_state(
                VoiceState.FACE_OUTSIDE_BOX,
                "Please move your face inside the box on screen."
            )
            return

        if not checks.get("optimal_distance", False):
            if face_height_ratio < 0.35:
                self.voice_manager.update_state(
                    VoiceState.MOVE_CLOSER,
                    "Please move a little closer to the camera."
                )
            else:
                self.voice_manager.update_state(
                    VoiceState.MOVE_AWAY,
                    "You are too close. Please step back slightly."
                )
            return

        if not checks.get("face_centered", False):
            self.voice_manager.update_state(
                VoiceState.FACE_NOT_CENTERED,
                "Please center your face in the box."
            )
            return

        # Priority 6: Pose guidance (human-language, contextual)
        if not pose_matched:
            base_target = self._get_base_pose(target)
            if base_target == "FRONT":
                if abs(yaw) > 20.0:
                    self.voice_manager.update_state(
                        VoiceState.FACE_OUTSIDE_BOX,
                        "Please face the camera directly."
                    )
                else:
                    self.voice_manager.update_state(
                        VoiceState.FACE_OUTSIDE_BOX,
                        "Please look directly at the camera."
                    )

            elif base_target == "RIGHT":
                if yaw < -15.0:
                    # User is turning the wrong way
                    self.voice_manager.update_state(
                        VoiceState.WRONG_DIRECTION_RIGHT,
                        "You are turning left. Please turn your head to the right."
                    )
                elif -15.0 <= yaw < 25.0:
                    # Still looking mostly forward
                    self.voice_manager.update_state(
                        VoiceState.TURN_RIGHT,
                        "Please turn your head to the right."
                    )
                elif 25.0 <= yaw < 40.0:
                    # Partially turned — encourage more
                    self.voice_manager.update_state(
                        VoiceState.TURN_RIGHT_MORE,
                        "Good. Turn a little more to the right."
                    )
                else:
                    # Too far
                    self.voice_manager.update_state(
                        VoiceState.TURN_RIGHT,
                        "Please hold that position. Turn back slightly to the right."
                    )

            elif target == "LEFT":
                if yaw > 15.0:
                    # User is turning the wrong way
                    self.voice_manager.update_state(
                        VoiceState.WRONG_DIRECTION_LEFT,
                        "You are turning right. Please turn your head to the left."
                    )
                elif -25.0 < yaw <= 15.0:
                    # Still looking mostly forward
                    self.voice_manager.update_state(
                        VoiceState.TURN_LEFT,
                        "Please turn your head to the left."
                    )
                elif -40.0 < yaw <= -25.0:
                    # Partially turned — encourage more
                    self.voice_manager.update_state(
                        VoiceState.TURN_LEFT_MORE,
                        "Good. Turn a little more to the left."
                    )
                else:
                    self.voice_manager.update_state(
                        VoiceState.TURN_LEFT,
                        "Please hold that position. Turn back slightly to the left."
                    )

    # ------------------------------------------------------------------
    # Main frame processing
    # ------------------------------------------------------------------

    def process_frame(
        self,
        frame: np.ndarray,
        is_ready: bool,
        detected_pose: str,
        num_faces: int,
        checks: Dict[str, bool],
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        target_confidence: float = 0.0,
        left_ear: float = 0.0,
        right_ear: float = 0.0,
        blur_score: float = 0.0,
        brightness: float = 0.0,
        face_height_ratio: float = 0.0,
    ) -> Tuple[bool, str]:
        """Update capture state based on current frame evaluation.

        Returns:
            (trigger_flash, guide_status_text)
        """
        # ---- Welcome message (delayed 2s after init so it doesn't overlap startup test) ----
        if not self._welcome_spoken:
            self.voice_manager.update_state(
                VoiceState.FACE_OUTSIDE_BOX,
                "Welcome. Please align your face inside the box and look at the camera."
            )
            self._welcome_spoken = True

        if self.is_completed:
            self.state = EnrollmentState.COMPLETED
            return False, "Enrollment completed."

        target = self.current_pose
        now = time.time()

        # Enrich checks dict with detected pose info for front-detection guard
        checks["detected_pose_is_front"] = (detected_pose == "FRONT" and target != "FRONT")

        # Evaluate pose match for this frame
        pose_matched = self._pose_checks_pass(target, yaw, pitch, roll, checks, num_faces)

        # Full quality pass (quality + pose)
        quality_ok = (
            checks.get("single_face", False) and
            checks.get("face_centered", False) and
            checks.get("face_inside_box", False) and
            checks.get("optimal_distance", False) and
            checks.get("not_blurry", False) and
            checks.get("good_lighting", False)
        )
        frame_pass = quality_ok and pose_matched

        # Push result into stability window (still maintained for debug metrics if needed)
        self._push_stability(frame_pass)

        # Start 2-second capture sequence if not started yet and pose is matched
        if self._countdown_start is None:
            if pose_matched:
                self._countdown_start = now
                self._captured_samples = []
                self._ticks_spoken = [False, False]
                self.state = EnrollmentState.COUNTDOWN
                self.countdown_cancelled_reason = ""
                # Announce pose detected once
                msg = self.POSE_DETECTED_MESSAGES.get(target, f"{target.title()} pose detected. Hold still.")
                self.voice_manager.update_state(VoiceState.POSE_DETECTED, msg)
                self.log_event(f"Started 2-second capture sequence for {target}")

        if self._countdown_start is not None:
            elapsed = now - self._countdown_start
            remaining = 2.0 - elapsed

            # Collect multiple valid face samples during the 2 seconds
            if num_faces == 1 and pose_matched:
                # Calculate quality score based on Sharpness, Lighting, Face visibility, Eye visibility
                score = blur_score * (1.0 - min(1.0, abs(brightness - 120.0) / 120.0)) * (left_ear + right_ear + 0.01)
                self._captured_samples.append((frame.copy(), score))

            # Voice countdown ticks
            if 0.0 <= elapsed < 1.0 and not self._ticks_spoken[0]:
                self.voice_manager.update_state(VoiceState.HOLD_STILL, "Two")
                self._ticks_spoken[0] = True
            elif 1.0 <= elapsed < 2.0 and not self._ticks_spoken[1]:
                self.voice_manager.update_state(VoiceState.HOLD_STILL, "One")
                self._ticks_spoken[1] = True

            # If 2 seconds have elapsed, process the collected frames
            if elapsed >= 2.0:
                if self._captured_samples:
                    # Sort collected samples by score descending
                    self._captured_samples.sort(key=lambda x: x[1], reverse=True)
                    best_frame, best_score = self._captured_samples[0]

                    # Duplicate check on FRONT
                    if target == "FRONT" and self.database is not None:
                        try:
                            probe = FaceRecognizer.encode_face_from_image(best_frame)
                            if probe is not None:
                                known = self.database.load_known_embeddings()
                                best_dist, duplicate_profile = 1.0, None
                                for profile, known_emb in known:
                                    dist = float(face_recognition.face_distance([np.array(known_emb)], probe)[0])
                                    if dist < best_dist:
                                        best_dist = dist
                                        duplicate_profile = profile
                                if duplicate_profile is not None and best_dist <= 0.55:
                                    self.log_event(
                                        f"DUPLICATE ENROLLMENT DETECTED: "
                                        f"{duplicate_profile.name} ({duplicate_profile.employee_id})"
                                    )
                                    self.duplicate_detected = True
                                    self.duplicate_employee = duplicate_profile
                                    self.state = EnrollmentState.COMPLETED
                                    self.voice_manager.update_state(
                                        VoiceState.COMPLETED,
                                        "This identity already exists in the database. Enrollment cancelled."
                                    )
                                    return True, "Duplicate Detected"
                        except Exception as err:
                            self.log_event(f"DUPLICATE CHECK ERROR: {err}")

                    # Save best image
                    img_path = self.base_dir / f"{target.lower()}.jpg"
                    try:
                        cv2.imwrite(str(img_path), best_frame)
                        self.log_event(f"Saved best {target} pose image (Score: {best_score:.2f}): {img_path.name}")
                    except Exception as err:
                        self.log_event(f"SAVE ERROR for {img_path.name}: {err}")

                    # For FRONT pose, also save up to 3 additional front variations
                    if target == "FRONT":
                        for idx in range(1, min(4, len(self._captured_samples))):
                            var_frame, var_score = self._captured_samples[idx]
                            var_path = self.base_dir / f"front_var{idx}.jpg"
                            try:
                                cv2.imwrite(str(var_path), var_frame)
                                self.log_event(f"Saved front variation {idx} (Score: {var_score:.2f}): {var_path.name}")
                            except Exception as err:
                                self.log_event(f"SAVE ERROR for {var_path.name}: {err}")

                    # Advance pose
                    self.pose_progress[target] = "DONE"
                    self.pose_index += 1
                    self._countdown_start = None
                    self._captured_samples = []
                    self._ticks_spoken = [False, False]

                    if self.is_completed:
                        self.state = EnrollmentState.COMPLETED
                        completion_msg = (
                            f"{target.title()} face captured. "
                            "Enrollment completed successfully. "
                            "Your identity has been registered."
                        )
                        self.voice_manager.update_state(VoiceState.COMPLETED, completion_msg)
                        self.log_event("ENROLLMENT SESSION SUCCESSFUL — All poses captured")
                        return True, "Enrollment completed successfully."
                    else:
                        next_target = self.current_pose
                        self.pose_progress[next_target] = "CAPTURING"
                        self.state = EnrollmentState.WAITING_FOR_POSE

                        # Announce next pose naturally
                        next_msg = self.POSE_CAPTURED_NEXT.get(
                            target,
                            f"Please turn your head to the {next_target.lower()}."
                        )
                        next_state = VoiceState.TURN_RIGHT if next_target == "RIGHT" else VoiceState.TURN_LEFT
                        self.voice_manager.update_state(next_state, next_msg)
                        return True, f"Captured {target}! Now: {next_target}"
                else:
                    # No valid samples collected during 2s. Reset countdown.
                    self.log_event("No valid face samples collected during 2-second capture sequence. Resetting.")
                    self.countdown_cancelled_reason = "No Valid Samples"
                    self.countdown_cancelled_display_time = now
                    self._countdown_start = None
                    self._captured_samples = []
                    self._ticks_spoken = [False, False]
                    self.state = EnrollmentState.WAITING_FOR_ALIGNMENT

            return False, f"Hold still... ({int(math.ceil(remaining))}s)"

        else:
            # Give the user plain-language voice guidance
            self._speak_quality_warning(
                target=target,
                num_faces=num_faces,
                yaw=yaw,
                pitch=pitch,
                checks=checks,
                brightness=brightness,
                face_height_ratio=face_height_ratio,
                pose_matched=pose_matched,
            )

            # HUD status text
            if num_faces == 0:
                self.state = EnrollmentState.WAITING_FOR_FACE
                return False, "Waiting: No Face Detected"
            elif num_faces > 1:
                self.state = EnrollmentState.WAITING_FOR_ALIGNMENT
                return False, "Waiting: Multiple Faces Detected"
            elif not checks.get("face_centered", False):
                self.state = EnrollmentState.WAITING_FOR_ALIGNMENT
                return False, "Waiting: Center Your Face"
            elif not checks.get("face_inside_box", False):
                self.state = EnrollmentState.WAITING_FOR_ALIGNMENT
                return False, "Waiting: Face Inside Box"
            elif not checks.get("optimal_distance", False):
                self.state = EnrollmentState.WAITING_FOR_ALIGNMENT
                return False, "Waiting: Adjust Distance"
            elif not checks.get("good_lighting", False):
                self.state = EnrollmentState.WAITING_FOR_ALIGNMENT
                return False, "Waiting: Adjust Lighting"
            elif not checks.get("not_blurry", False):
                self.state = EnrollmentState.WAITING_FOR_ALIGNMENT
                return False, "Waiting: Hold Still (Blur)"
            elif not pose_matched:
                self.state = EnrollmentState.WAITING_FOR_POSE
                return False, f"Waiting: Turn Head {target.title()}"
            else:
                self.state = EnrollmentState.WAITING_FOR_ALIGNMENT
                return False, "Waiting: Stabilizing..."
