"""Automated biometric terminal face enrollment workflow manager using face_recognition."""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import face_recognition

from ..config import load_config, project_root
from .database import FaceDatabase
from .models import AccessLevel
from .recognition import FaceRecognizer, FACE_RECOGNITION_AVAILABLE

from .voice import VoiceService
from .head_pose import HeadPoseEstimator
from .face_quality import FaceQualityValidator
from .ui import EnrollmentUI
from .face_capture import FaceCaptureCoordinator, EnrollmentState
from .embedding import EmbeddingGenerator


class EnrollmentService:
    """Orchestrates biometric face capture, quality checks, pose validation, and embedding generation."""

    def __init__(self, database: FaceDatabase) -> None:
        self._database = database

    def enroll_employee(
        self,
        *,
        name: str,
        department: str,
        employee_id: str | None = None,
        access_level: AccessLevel = AccessLevel.EMPLOYEE,
        camera_index: int = 0,
    ) -> str:
        """Run the automated biometric webcam enrollment terminal."""
        # 1. Resolve and validate Employee ID uniqueness
        employee_id = employee_id or self._database.next_employee_id()
        existing_employees = {emp.employee_id for emp in self._database.list_employees()}
        if employee_id in existing_employees:
            raise ValueError(f"Duplicate Enrollment Attempt: Employee ID {employee_id} already exists.")

        # 2. Ensure face recognition dlib models are available
        if not FACE_RECOGNITION_AVAILABLE:
            raise RuntimeError("face_recognition library is not loaded. Biometrics unavailable.")

        # 3. Initialize modular biometric components
        voice = VoiceService()
        pose_estimator = HeadPoseEstimator()
        quality_validator = FaceQualityValidator()
        ui = EnrollmentUI(name=name, employee_id=employee_id, department=department)
        coordinator = FaceCaptureCoordinator(employee_id=employee_id, voice_service=voice, database=self._database)
        embedding_gen = EmbeddingGenerator(self._database)

        # 4. Open and configure camera capture
        if sys.platform.startswith("win"):
            capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        else:
            capture = cv2.VideoCapture(camera_index)

        if not capture.isOpened():
            voice.shutdown()
            raise RuntimeError("Could not open webcam for enrollment.")

        # Match resolution coordinates used in ui layout
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

        # Confirm camera is live via voice — if this is heard, voice works during camera
        print("[Enrollment] Camera opened. Speaking confirmation...")
        voice.speak("Camera started successfully.", force=True)

        # Confirm voice thread is still alive after camera init
        if not voice.is_alive:
            print("[Enrollment] WARNING: Voice thread died during camera initialization!")
        else:
            print("[Enrollment] [OK] Voice thread alive after camera init.")

        print("\n" + "=" * 60)
        print(f"Starting Face Enrollment for {name} ({employee_id})")
        print("Please look at the popup window. Press 'q' or 'ESC' to abort.")
        print("Voice test keys: [1]=Front detected  [2]=Turn right  [3]=Low light")
        print("=" * 60 + "\n")

        try:
            cv2.namedWindow("Biometric Face Enrollment Terminal", cv2.WINDOW_AUTOSIZE)

            while not coordinator.is_completed:
                grabbed, frame = capture.read()
                if not grabbed:
                    print("Warning: Failed to capture frame from webcam.")
                    break

                # Flip frame horizontally to give a mirror view (more natural for user alignment)
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                # -----------------------------------------------------------------------
                # BOX-FIRST FACE DETECTION PIPELINE
                # -----------------------------------------------------------------------
                # CRITICAL DESIGN RULE: Only the face inside the enrollment box matters.
                # Background faces (people walking behind, TV screens, posters, monitors)
                # are completely invisible to enrollment logic.
                #
                # Method: crop the guide box region → detect landmarks inside the crop →
                # remap landmark coordinates back to full-frame space.
                # This guarantees num_faces = count of faces INSIDE THE BOX ONLY.
                # -----------------------------------------------------------------------

                # Step 1: Get the guide box pixel coordinates
                guide_box = ui.get_guide_box(w, h)
                box_l, box_t, box_r, box_b = guide_box

                # Step 2: Crop the RGB frame to just the enrollment zone
                # Add a small margin (15px) outside the box so a face at the edge still registers
                margin = 15
                crop_t = max(0, box_t - margin)
                crop_b = min(h, box_b + margin)
                crop_l = max(0, box_l - margin)
                crop_r = min(w, box_r + margin)
                rgb_crop = cv2.cvtColor(
                    frame[crop_t:crop_b, crop_l:crop_r],
                    cv2.COLOR_BGR2RGB
                )

                # Step 3: Detect faces ONLY inside the cropped enrollment zone
                face_landmarks_crop = face_recognition.face_landmarks(rgb_crop)

                # Step 4: Remap crop-space landmark coordinates back to full-frame space
                def remap(lm_dict: dict) -> dict:
                    """Shift all landmark points from crop space → full frame space."""
                    return {
                        feat: [(x + crop_l, y + crop_t) for (x, y) in pts]
                        for feat, pts in lm_dict.items()
                    }
                face_landmarks_list = [remap(lm) for lm in face_landmarks_crop]

                # num_faces now reflects ONLY the faces inside the enrollment box
                num_faces = len(face_landmarks_list)

                # Initialize validation state
                landmarks = None
                pose_label = "UNKNOWN"
                yaw, pitch, roll = 0.0, 0.0, 0.0
                is_ready = False
                checks = {
                    "single_face": False,
                    "face_centered": False,
                    "face_inside_box": False,
                    "optimal_distance": False,
                    "no_extreme_tilt": False,
                    "not_blurry": False,
                    "good_lighting": False,
                    "eyes_visible": False,
                }

                # Evaluate face metrics if exactly one face is inside the box
                nose_proj = None
                target_confidence = 0.0
                if num_faces == 1:
                    landmarks = face_landmarks_list[0]
                    # Estimate head orientation using full-frame coordinates (already remapped)
                    pose_label, yaw, pitch, roll, nose_proj = pose_estimator.estimate_pose(landmarks, w, h)
                    # Validate frame quality and position checks
                    is_ready, checks = quality_validator.validate_frame(
                        frame, landmarks, num_faces, roll, guide_box
                    )
                    # Calculate how well the current pose matches the required target pose
                    target_confidence = pose_estimator.calculate_pose_confidence(
                        coordinator.current_pose, yaw, pitch, roll
                    )
                else:
                    checks["single_face"] = (num_faces == 1)


                # Calculate Enrollment Readiness Score based on 5 core parameters
                quality_keys = ["face_centered", "optimal_distance", "not_blurry", "good_lighting", "eyes_visible"]
                passed_count = sum(1 for k in quality_keys if checks.get(k, False))
                readiness_score = (passed_count / len(quality_keys)) * 100.0

                # Process capture state machine and countdown logic
                trigger_flash, guide_text = coordinator.process_frame(
                    frame=frame,
                    is_ready=is_ready,
                    detected_pose=pose_label,
                    num_faces=num_faces,
                    checks=checks,
                    yaw=yaw,
                    pitch=pitch,
                    roll=roll,
                    target_confidence=target_confidence,
                    left_ear=quality_validator.last_left_ear,
                    right_ear=quality_validator.last_right_ear,
                    blur_score=quality_validator.last_blur_var,
                    brightness=quality_validator.last_mean_brightness,
                    face_height_ratio=quality_validator.last_face_height_ratio,
                )

                if trigger_flash:
                    ui.trigger_shutter_flash()

                # Build live debug info dictionary
                debug_info = {
                    "num_faces": num_faces,
                    "yaw": yaw,
                    "pitch": pitch,
                    "roll": roll,
                    "detected_pose": pose_label,
                    "nose_proj": nose_proj,
                    "override_mode": coordinator.override_mode,
                    "state": coordinator.state.value,
                    "countdown_cancelled_reason": coordinator.countdown_cancelled_reason,
                    "countdown_cancelled_time": coordinator.countdown_cancelled_display_time,
                    "target_confidence": target_confidence,
                    "readiness_score": readiness_score,
                    "blur_score": quality_validator.last_blur_var,
                    "brightness_score": quality_validator.last_mean_brightness,
                    "face_height_ratio": quality_validator.last_face_height_ratio,
                    "left_ear": quality_validator.last_left_ear,
                    "right_ear": quality_validator.last_right_ear,
                    "min_blur": quality_validator.min_blur_threshold,
                    "min_bright": quality_validator.min_brightness,
                    "max_bright": quality_validator.max_brightness,
                    "min_ear": quality_validator.min_ear,
                    "current_spoken_instruction": coordinator.current_spoken_instruction,
                    "voice_state": coordinator.voice_manager.current_state.value if coordinator.voice_manager.current_state else "UNKNOWN",
                    "voice_msg": coordinator.voice_manager.current_message,
                    "voice_last_spoken": coordinator.voice_manager.last_spoken_time,
                    "duplicate_detected": coordinator.duplicate_detected,
                    "duplicate_employee": coordinator.duplicate_employee,
                }

                # Synchronize guide outline color with countdown status
                hud_ready = coordinator.countdown_active or (coordinator.state in {EnrollmentState.CAPTURING, EnrollmentState.SAVING})

                # Render biometric overlay
                ui.draw(
                    frame=frame,
                    checks=checks,
                    pose_progress=coordinator.pose_progress,
                    current_pose=coordinator.current_pose,
                    countdown_secs=coordinator.get_remaining_countdown(),
                    guide_status_text=guide_text,
                    is_ready=hud_ready,
                    debug_info=debug_info,
                )

                cv2.imshow("Biometric Face Enrollment Terminal", frame)
                
                if coordinator.duplicate_detected:
                    cv2.waitKey(4500)
                    raise ValueError(f"Biometric Enrollment Failed: This identity already exists in the database. (Employee: {coordinator.duplicate_employee.name})")
                
                # Check for keyboard escape / abort (Q or ESC) or override toggle (O)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    coordinator.log_event("Enrollment aborted by user input (Q/ESC)")
                    voice.speak("Enrollment process aborted.", min_interval=0.0, force=True)
                    time.sleep(1.0)
                    raise KeyboardInterrupt("Biometric enrollment cancelled by user.")
                elif key == ord("o"):
                    coordinator.override_mode = not coordinator.override_mode
                    coordinator.log_event(f"Override Mode toggled to: {coordinator.override_mode}")
                elif key == ord("1"):
                    # Voice diagnostic test: should speak even while camera is running
                    print("[VoiceTest] KEY 1 pressed: testing voice...")
                    voice.speak("Front pose detected.", force=True)
                elif key == ord("2"):
                    print("[VoiceTest] KEY 2 pressed: testing voice...")
                    voice.speak("Please turn your head to the right.", force=True)
                elif key == ord("3"):
                    print("[VoiceTest] KEY 3 pressed: testing voice...")
                    voice.speak("Low light detected. Please increase lighting.", force=True)

        finally:
            # Clean up all capture resources and background threads
            capture.release()
            cv2.destroyAllWindows()
            voice.shutdown()

        # 5. Verify the enrollment was completed successfully before database entry
        if not coordinator.is_completed:
            coordinator.log_event("ENROLLMENT FAILED - Webcam session stopped or failed to collect all angles")
            raise RuntimeError("Biometric Enrollment Failed: Terminated before capturing all 3 angles (FRONT, RIGHT, LEFT).")

        # 6. Save Employee Profile to local registry and SQLite
        self._database.add_employee(
            employee_id=employee_id,
            name=name,
            department=department,
            access_level=access_level,
        )

        # 7. Generate face embeddings from the saved images
        print("\nCapture finished. Processing biometric feature vectors...")
        embeddings_count = embedding_gen.generate_and_save_embeddings(
            employee_id=employee_id,
            name=name,
            department=department,
        )

        # 8. Print Console Reporting Screen
        print("\n" + "=" * 60)
        print("✓ Enrollment Completed")
        print(f"Employee: {name}")
        print(f"ID: {employee_id}")
        print(f"Images Captured: 10")
        print(f"Embeddings Generated: Success ({embeddings_count} vectors)")
        print(f"Database Entry: Created")
        print("=" * 60 + "\n")

        # 9. Render graphical Success screen overlay for 4.5 seconds
        success_img = np.zeros((360, 600, 3), dtype=np.uint8)
        success_img[:] = (26, 18, 18)  # Deep custom terminal background

        cv2.putText(
            success_img, "ENROLLMENT COMPLETED SUCCESSFULLY", (110, 65),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 240, 0), 1, cv2.LINE_AA
        )
        cv2.putText(
            success_img, f"Employee: {name}", (70, 130),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            success_img, f"ID: {employee_id}", (70, 170),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            success_img, f"Department: {department}", (70, 210),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            success_img, "Captured Images: 10 (Multi-angle & Lighting)", (70, 250),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            success_img, f"SQLite Embeddings: Registered ({embeddings_count} vectors)", (70, 290),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA
        )

        cv2.imshow("Enrollment Success Summary", success_img)
        cv2.waitKey(4500)
        cv2.destroyAllWindows()

        return employee_id


def run_interactive_enrollment() -> None:
    """Interactively solicit CLI details and launch biometric enrollment service."""
    config = load_config()
    database = FaceDatabase(project_root() / config.face_db_path)
    service = EnrollmentService(database)

    print("\n" + "=" * 50)
    print("  BIOMETRIC ENROLLMENT TERMINAL")
    print("=" * 50)

    name = input("\nEmployee Name: ").strip()
    if not name:
        raise ValueError("Employee Name is required.")

    department = input("Department: ").strip() or "General"

    print("\nStatus:")
    print("  1. Authorized Employee")
    print("  2. Blacklisted Person")
    status_choice = input("Enter choice (1 or 2): ").strip()
    if status_choice == "2":
        access_level = AccessLevel.BLACKLISTED
        status_label = "BLACKLISTED"
    else:
        access_level = AccessLevel.EMPLOYEE
        status_label = "AUTHORIZED EMPLOYEE"

    # Auto-generate employee ID
    employee_id = database.next_employee_id()

    print("\n" + "-" * 50)
    print(f"  Name       : {name}")
    print(f"  Department : {department}")
    print(f"  Status     : {status_label}")
    print(f"  Employee ID: {employee_id}")
    print("-" * 50)
    confirm = input("\nConfirm and start enrollment? (Press ENTER to continue, 'q' to cancel): ").strip().lower()
    if confirm == "q":
        print("Enrollment cancelled.")
        return

    service.enroll_employee(
        name=name,
        department=department,
        employee_id=employee_id,
        access_level=access_level,
        camera_index=config.camera_index,
    )

