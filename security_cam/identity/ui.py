"""Biometric terminal user interface overlays with Live Debug Panel and Quality Metrics HUD."""

import math
import time
from typing import Any, Dict, Tuple
import cv2
import numpy as np


class EnrollmentUI:
    """Renders high-tech biometric overlays, debug panels, checklists, and countdown animations."""

    def __init__(self, name: str, employee_id: str, department: str) -> None:
        self.name = name
        self.employee_id = employee_id
        self.department = department
        self._shutter_flash = 0.0  # Decays over time (0.0 to 1.0)
        self._scan_direction = 1
        self._scan_pos_ratio = 0.0

    def trigger_shutter_flash(self) -> None:
        """Trigger a full-screen white camera flash animation."""
        self._shutter_flash = 0.85

    def draw(
        self,
        frame: np.ndarray,
        checks: Dict[str, bool],
        pose_progress: Dict[str, str],
        current_pose: str,
        countdown_secs: float,
        guide_status_text: str,
        is_ready: bool,
        debug_info: Dict[str, Any],
    ) -> None:
        """Render the complete biometric console UI overlay with Live Debug HUD."""
        h, w = frame.shape[:2]

        # Calculate guide box (centered rectangle)
        box_w = int(w * 0.38)
        box_h = int(h * 0.65)
        left = (w - box_w) // 2
        top = (h - box_h) // 2
        right = left + box_w
        bottom = top + box_h
        guide_box = (left, top, right, bottom)

        # 1. Dark ambient background dimming outside of the scan frame
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (18, 12, 12), -1)
        overlay[top:bottom, left:right] = frame[top:bottom, left:right]
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        # 2. Draw corner brackets for the guide box
        box_color = (0, 235, 0) if is_ready else (0, 60, 230)
        bracket_len = 25
        thick = 3

        # Top-Left
        cv2.line(frame, (left, top), (left + bracket_len, top), box_color, thick)
        cv2.line(frame, (left, top), (left, top + bracket_len), box_color, thick)
        # Top-Right
        cv2.line(frame, (right, top), (right - bracket_len, top), box_color, thick)
        cv2.line(frame, (right, top), (right, top + bracket_len), box_color, thick)
        # Bottom-Left
        cv2.line(frame, (left, bottom), (left + bracket_len, bottom), box_color, thick)
        cv2.line(frame, (left, bottom), (left, bottom - bracket_len), box_color, thick)
        # Bottom-Right
        cv2.line(frame, (right, bottom), (right - bracket_len, bottom), box_color, thick)
        cv2.line(frame, (right, bottom), (right, bottom - bracket_len), box_color, thick)
        cv2.rectangle(frame, (left, top), (right, bottom), box_color, 1)

        # Draw box state text: ALIGN FACE / READY TO CAPTURE
        box_status_text = "READY TO CAPTURE" if is_ready else "ALIGN FACE"
        text_size = cv2.getTextSize(box_status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0]
        tx = left + (box_w - text_size[0]) // 2
        ty = top + 25
        # Draw small background capsule for text
        cv2.rectangle(frame, (tx - 8, ty - 18), (tx + text_size[0] + 8, ty + 6), (15, 15, 15), -1)
        cv2.rectangle(frame, (tx - 8, ty - 18), (tx + text_size[0] + 8, ty + 6), box_color, 1)
        cv2.putText(frame, box_status_text, (tx, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 1, cv2.LINE_AA)

        # 3. Visual Pose Guidance — large semi-transparent arrows in guide box center
        arrow_cx = (left + right) // 2
        arrow_cy = (top + bottom) // 2
        pulse = 0.55 + 0.45 * math.sin(time.time() * 3.5)   # 0.1 → 1.0 pulsing alpha

        if current_pose in ("RIGHT", "LEFT"):
            # Draw 3 large arrow chevrons, pulsing opacity, pointing in direction required
            direction = 1 if current_pose == "RIGHT" else -1
            arrow_color_base = (0, 200, 255)  # Amber-cyan
            t_phase = int(time.time() * 3) % 3   # Which chevron is brightest

            chevron_spacing = 48
            for i in range(3):
                # Brightness: active chevron is fully lit, others dimmer
                if current_pose == "RIGHT":
                    active = (i == t_phase)
                else:
                    active = (i == (2 - t_phase))
                brightness_factor = 1.0 if active else 0.3
                c = tuple(int(v * brightness_factor) for v in arrow_color_base)

                x_off = direction * (i - 1) * chevron_spacing
                tip_x = arrow_cx + direction * 30 + x_off
                top_y = arrow_cy - 28
                bot_y = arrow_cy + 28
                mid_x = tip_x - direction * 28

                pts = np.array([[tip_x, arrow_cy], [mid_x, top_y], [mid_x, bot_y]], np.int32)

                # Semi-transparent fill
                arrow_overlay = frame.copy()
                cv2.fillPoly(arrow_overlay, [pts], c)
                alpha = 0.35 + 0.55 * brightness_factor
                cv2.addWeighted(arrow_overlay, alpha, frame, 1.0 - alpha, 0, frame)
                cv2.polylines(frame, [pts], True, c, 2, cv2.LINE_AA)

        elif current_pose == "FRONT":
            # Larger smiley face icon centered in guide box
            radius = 40
            face_color = (0, 255, 200)
            alpha_face = 0.6 + 0.4 * pulse
            face_overlay = frame.copy()
            cv2.circle(face_overlay, (arrow_cx, arrow_cy), radius, face_color, 3, cv2.LINE_AA)
            cv2.circle(face_overlay, (arrow_cx - 13, arrow_cy - 10), 4, face_color, -1, cv2.LINE_AA)
            cv2.circle(face_overlay, (arrow_cx + 13, arrow_cy - 10), 4, face_color, -1, cv2.LINE_AA)
            cv2.ellipse(face_overlay, (arrow_cx, arrow_cy + 8), (16, 10), 0, 0, 180, face_color, 3, cv2.LINE_AA)
            cv2.addWeighted(face_overlay, alpha_face, frame, 1.0 - alpha_face, 0, frame)

        # 3. Dynamic scanner animation
        self._scan_pos_ratio += 0.02 * self._scan_direction
        if self._scan_pos_ratio >= 1.0:
            self._scan_pos_ratio = 1.0
            self._scan_direction = -1
        elif self._scan_pos_ratio <= 0.0:
            self._scan_pos_ratio = 0.0
            self._scan_direction = 1

        scan_y = top + int((bottom - top) * self._scan_pos_ratio)
        scan_color = (255, 200, 0) if is_ready else (255, 100, 100)
        cv2.line(frame, (left + 2, scan_y), (right - 2, scan_y), scan_color, 1)

        # 4. Top Header Banner
        cv2.rectangle(frame, (0, 0), (w, 65), (28, 20, 20), -1)
        cv2.rectangle(frame, (0, 63), (w, 65), (80, 80, 80), -1)
        cv2.putText(
            frame, "BIOMETRIC IDENTITY ENROLLMENT TERMINAL", (20, 26),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"NAME: {self.name}  |  EMPLOYEE ID: {self.employee_id}  |  DEPT: {self.department}",
            (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA
        )

        # 5. Left Panel: LIVE DEBUG PANEL & STATE MACHINE
        panel_l, panel_r = 15, 245
        panel_t, panel_b = 80, h - 25
        panel_overlay = frame.copy()
        cv2.rectangle(panel_overlay, (panel_l, panel_t), (panel_r, panel_b), (10, 10, 10), -1)
        cv2.addWeighted(panel_overlay, 0.75, frame, 0.25, 0, frame)
        cv2.rectangle(frame, (panel_l, panel_t), (panel_r, panel_b), (80, 80, 80), 1)

        # Live Debug Title
        cv2.putText(
            frame, "LIVE DEBUG PANEL", (panel_l + 12, panel_t + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA
        )

        # Display Validation Metrics
        num_faces = debug_info.get("num_faces", 0)
        face_detected_str = "YES" if num_faces == 1 else "NO"
        det_color = (0, 255, 0) if num_faces == 1 else (50, 50, 255)
        
        centering_passed = checks.get("face_centered", False)
        centering_str = "YES" if centering_passed else "NO"
        center_color = (0, 255, 0) if centering_passed else (50, 50, 255)

        size_passed = checks.get("optimal_distance", False)
        size_str = "VALID" if size_passed else "INVALID"
        size_color = (0, 255, 0) if size_passed else (50, 50, 255)

        blur_passed = checks.get("not_blurry", False)
        blur_str = "PASS" if blur_passed else "FAIL"
        blur_color = (0, 255, 0) if blur_passed else (50, 50, 255)

        light_passed = checks.get("good_lighting", False)
        light_str = "PASS" if light_passed else "FAIL"
        light_color = (0, 255, 0) if light_passed else (50, 50, 255)

        eyes_passed = checks.get("eyes_visible", False)
        eyes_str = "PASS" if eyes_passed else "FAIL"
        eyes_color = (0, 255, 0) if eyes_passed else (50, 50, 255)

        ready_str = "YES" if is_ready else "NO"
        ready_color = (0, 255, 0) if is_ready else (50, 50, 255)

        target_confidence = debug_info.get("target_confidence", 0.0)
        conf_color = (0, 255, 0) if target_confidence >= 80.0 else (50, 50, 255)

        readiness_score = debug_info.get("readiness_score", 0.0)
        readiness_color = (0, 255, 0) if readiness_score > 85.0 else (50, 50, 255)

        debug_items = [
            ("Face Detected", face_detected_str, det_color),
            ("Face Centered", centering_str, center_color),
            ("Face Size", size_str, size_color),
            ("Face Blur", blur_str, blur_color),
            ("Lighting", light_str, light_color),
            ("Eyes Visible", eyes_str, eyes_color),
            ("Head Pose", debug_info.get("detected_pose", "UNKNOWN"), (255, 255, 255)),
            (f"{current_pose} Match", f"{target_confidence:.1f}%", conf_color),
            ("Quality Score", f"{readiness_score:.1f}%", readiness_color),
            ("Capture Ready", ready_str, ready_color),
        ]

        y_offset = panel_t + 46
        for name_str, val_str, color_val in debug_items:
            cv2.putText(
                frame, f"{name_str}:", (panel_l + 12, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA
            )
            cv2.putText(
                frame, val_str, (panel_l + 130, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color_val, 1, cv2.LINE_AA
            )
            y_offset += 22

        # State Machine Display
        cv2.line(frame, (panel_l, y_offset - 10), (panel_r, y_offset - 10), (60, 60, 60), 1)
        cv2.putText(
            frame, "STATE MACHINE", (panel_l + 12, y_offset + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA
        )

        state_val = debug_info.get("state", "WAITING_FOR_FACE")
        cv2.putText(
            frame, f"STATE: {state_val}", (panel_l + 12, y_offset + 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA
        )
        
        required_pose = current_pose
        cv2.putText(
            frame, f"REQUIRED: {required_pose}", (panel_l + 12, y_offset + 54),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1, cv2.LINE_AA
        )

        override_active = debug_info.get("override_mode", False)
        override_str = "ON" if override_active else "OFF"
        override_color = (0, 100, 255) if override_active else (180, 180, 180)
        cv2.putText(
            frame, f"OVERRIDE: {override_str}", (panel_l + 12, y_offset + 74),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, override_color, 1, cv2.LINE_AA
        )

        # Pose list progress
        y_offset = y_offset + 96
        for pose_lbl, status in pose_progress.items():
            if status == "DONE":
                symbol = "[Done]"
                p_color = (0, 240, 0)
            elif status == "CAPTURING":
                symbol = "[Capturing]"
                p_color = (0, 240, 240)
            else:
                symbol = "[Pending]"
                p_color = (130, 130, 130)

            cv2.putText(
                frame, f"{pose_lbl:<7} {symbol}", (panel_l + 12, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, p_color, 1, cv2.LINE_AA
            )
            y_offset += 20

        # 6. Right Panel: QUALITY FILTER DEBUG & HEAD POSE
        prog_l, prog_r = w - 245, w - 15
        prog_t, prog_b = 80, h - 25
        prog_overlay = frame.copy()
        cv2.rectangle(prog_overlay, (prog_l, prog_t), (prog_r, prog_b), (10, 10, 10), -1)
        cv2.addWeighted(prog_overlay, 0.75, frame, 0.25, 0, frame)
        cv2.rectangle(frame, (prog_l, prog_t), (prog_r, prog_b), (80, 80, 80), 1)

        # Pose Metrics Title
        cv2.putText(
            frame, "HEAD POSE DEBUG", (prog_l + 12, prog_t + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA
        )

        yaw_val = debug_info.get("yaw", 0.0)
        pitch_val = debug_info.get("pitch", 0.0)
        roll_val = debug_info.get("roll", 0.0)

        cv2.putText(
            frame, f"Yaw: {yaw_val:+.1f} deg", (prog_l + 12, prog_t + 44),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"Pitch: {pitch_val:+.1f} deg", (prog_l + 12, prog_t + 64),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"Roll: {roll_val:+.1f} deg", (prog_l + 12, prog_t + 84),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA
        )

        # Quality Metrics Title
        cv2.line(frame, (prog_l, prog_t + 100), (prog_r, prog_t + 100), (60, 60, 60), 1)
        cv2.putText(
            frame, "QUALITY FILTER DETAILS", (prog_l + 12, prog_t + 120),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA
        )

        # Blur
        blur_score = debug_info.get("blur_score", 0.0)
        min_blur = debug_info.get("min_blur", 35.0)
        blur_text_color = (0, 255, 0) if blur_score >= min_blur else (50, 50, 255)
        cv2.putText(
            frame, f"Blur Score: {blur_score:.1f}", (prog_l + 12, prog_t + 142),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, blur_text_color, 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"  Threshold: >= {min_blur:.1f}", (prog_l + 12, prog_t + 158),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1, cv2.LINE_AA
        )

        # Brightness
        bright_score = debug_info.get("brightness_score", 0.0)
        min_b = debug_info.get("min_bright", 40.0)
        max_b = debug_info.get("max_bright", 235.0)
        bright_text_color = (0, 255, 0) if min_b <= bright_score <= max_b else (50, 50, 255)
        cv2.putText(
            frame, f"Brightness: {bright_score:.1f}", (prog_l + 12, prog_t + 184),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, bright_text_color, 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"  Threshold: {min_b:.1f} to {max_b:.1f}", (prog_l + 12, prog_t + 200),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1, cv2.LINE_AA
        )

        # Size (Height ratio)
        height_ratio = debug_info.get("face_height_ratio", 0.0) * 100
        size_text_color = (0, 255, 0) if 35.0 <= height_ratio <= 85.0 else (50, 50, 255)
        cv2.putText(
            frame, f"Face Height: {height_ratio:.1f}%", (prog_l + 12, prog_t + 226),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, size_text_color, 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"  Threshold: 35.0% to 85.0%", (prog_l + 12, prog_t + 242),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1, cv2.LINE_AA
        )

        # Eyes Open (EAR Values)
        left_ear = debug_info.get("left_ear", 0.0)
        right_ear = debug_info.get("right_ear", 0.0)
        min_ear = debug_info.get("min_ear", 0.14)
        ear_text_color = (0, 255, 0) if (left_ear >= min_ear and right_ear >= min_ear) else (50, 50, 255)
        cv2.putText(
            frame, f"EAR (L/R): {left_ear:.3f} / {right_ear:.3f}", (prog_l + 12, prog_t + 268),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, ear_text_color, 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"  Threshold: >= {min_ear:.3f}", (prog_l + 12, prog_t + 284),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1, cv2.LINE_AA
        )

        # 7. Bottom Center Instructions panel
        inst_l, inst_r = 265, w - 265
        inst_t, inst_b = h - 145, h - 50
        inst_overlay = frame.copy()
        cv2.rectangle(inst_overlay, (inst_l, inst_t), (inst_r, inst_b), (12, 12, 12), -1)
        cv2.addWeighted(inst_overlay, 0.80, frame, 0.20, 0, frame)
        cv2.rectangle(frame, (inst_l, inst_t), (inst_r, inst_b), (80, 80, 80), 1)

        voice_state = debug_info.get("voice_state", "UNKNOWN")
        voice_msg = debug_info.get("voice_msg", "")
        voice_last_spoken = debug_info.get("voice_last_spoken", 0.0)

        # Calculate time since last announcement
        if voice_last_spoken > 0.0:
            elapsed = time.time() - voice_last_spoken
            elapsed_str = f"{elapsed:.1f}s ago"
        else:
            elapsed_str = "N/A"

        # Helper to draw centered text with auto-scaling to prevent horizontal overflow
        def draw_centered_text(text, y, font_scale, color, thickness=1):
            size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
            max_w = inst_r - inst_l - 24
            scale = font_scale
            if size[0] > max_w:
                scale = font_scale * (max_w / size[0])
                size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
            x = inst_l + (inst_r - inst_l - size[0]) // 2
            cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

        # -------- Line 1: PRIMARY INSTRUCTION (changes based on countdown state) --------
        countdown_remaining = countdown_secs  # passed in from coordinator
        countdown_running = is_ready and countdown_remaining is not None and countdown_remaining > 0

        if current_pose == "COMPLETED":
            pose_label_text = "ALL POSES CAPTURED"
            pose_label_color = (0, 240, 0)
        elif countdown_running:
            # During countdown: big green "HOLD STILL" dominates
            pose_label_text = "HOLD STILL"
            pose_label_color = (0, 255, 80)
        elif current_pose == "FRONT":
            pose_label_text = "LOOK DIRECTLY AT THE CAMERA"
            pose_label_color = (0, 255, 200)
        elif current_pose == "RIGHT":
            t_r = int(time.time() * 3) % 3
            arrows = [">", ">", ">"]
            pose_label_text = f"TURN HEAD RIGHT   >  >  >"
            pose_label_color = (0, 210, 255)
        elif current_pose == "LEFT":
            pose_label_text = f"<  <  <   TURN HEAD LEFT"
            pose_label_color = (0, 210, 255)
        else:
            pose_label_text = f"{current_pose} REQUIRED"
            pose_label_color = (200, 200, 200)

        # Draw primary pose label — large, bold
        draw_centered_text(pose_label_text, inst_t + 28, 0.65, pose_label_color, 2)

        # -------- Separator --------
        sep_y = inst_t + 39
        cv2.line(frame, (inst_l + 16, sep_y), (inst_r - 16, sep_y), (60, 60, 60), 1)

        # -------- Line 3: Voice message --------
        msg_color = (0, 255, 100) if is_ready else (190, 190, 190)
        draw_centered_text(f"[ {voice_msg} ]", inst_t + 58, 0.38, msg_color, 1)

        # -------- Line 4: State and timing info --------
        draw_centered_text(
            f"State: {voice_state}  |  Last guidance: {elapsed_str}",
            inst_t + 80, 0.32, (110, 110, 110), 1
        )

        # 8. Bottom Progress Bar
        bar_l, bar_r = 265, w - 265
        bar_t, bar_b = h - 35, h - 20
        cv2.rectangle(frame, (bar_l, bar_t), (bar_r, bar_b), (40, 40, 40), 1)

        num_done = sum(1 for status in pose_progress.values() if status == "DONE")
        percentage = (num_done / 3.0) * 100
        bar_width = bar_r - bar_l
        fill_r = bar_l + int(bar_width * (num_done / 3.0))

        if num_done > 0:
            cv2.rectangle(frame, (bar_l + 2, bar_t + 2), (fill_r - 2, bar_b - 2), (0, 220, 0), -1)

        cv2.putText(
            frame, f"PROGRESS: {int(percentage)}%", (bar_l, bar_t - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA
        )

        # 9. Giants Countdown Circle Overlay in scan box
        if countdown_secs is not None and countdown_secs > 0:
            cx = (left + right) // 2
            cy = (top + bottom) // 2
            radius = 48
            
            pulse_thick = 2
            cv2.circle(frame, (cx, cy), radius, (0, 255, 255), pulse_thick)
            
            back_circle = frame.copy()
            cv2.circle(back_circle, (cx, cy), radius - 1, (10, 10, 10), -1)
            cv2.addWeighted(back_circle, 0.65, frame, 0.35, 0, frame)

            num_str = f"{int(math.ceil(countdown_secs))}"
            num_size = cv2.getTextSize(num_str, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)[0]
            num_x = cx - num_size[0] // 2
            num_y = cy + num_size[1] // 2
            cv2.putText(frame, num_str, (num_x, num_y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2, cv2.LINE_AA)

        # 10. Draw Countdown Cancelled Warning Overlay
        cancelled_reason = debug_info.get("countdown_cancelled_reason", "")
        cancelled_time = debug_info.get("countdown_cancelled_time", 0.0)
        
        if cancelled_reason and (time.time() - cancelled_time < 2.0):
            # Draw warning banner inside the guide box top area
            warn_str = f"Countdown Cancelled: {cancelled_reason}"
            w_size = cv2.getTextSize(warn_str, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
            wx = left + (box_w - w_size[0]) // 2
            wy = top + 52
            
            # Orange warning box
            cv2.rectangle(frame, (wx - 6, wy - 14), (wx + w_size[0] + 6, wy + 6), (10, 10, 15), -1)
            cv2.rectangle(frame, (wx - 6, wy - 14), (wx + w_size[0] + 6, wy + 6), (0, 100, 255), 1)  # BGR Orange/red
            cv2.putText(frame, warn_str, (wx, wy + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 100, 255), 1, cv2.LINE_AA)

        # Draw head direction vector (nose line)
        nose_proj = debug_info.get("nose_proj")
        if nose_proj is not None:
            p1, p2 = nose_proj
            cv2.line(frame, p1, p2, (255, 235, 0), 2, cv2.LINE_AA)
            cv2.circle(frame, p2, 4, (0, 255, 255), -1, cv2.LINE_AA)

        # 11. Draw shutter flash transition overlay
        if self._shutter_flash > 0.0:
            flash_mask = np.full(frame.shape, 255, dtype=np.uint8)
            cv2.addWeighted(flash_mask, self._shutter_flash, frame, 1.0 - self._shutter_flash, 0, frame)
            self._shutter_flash -= 0.12
            if self._shutter_flash < 0.0:
                self._shutter_flash = 0.0

        # 12. Draw duplicate enrollment warning overlay
        if debug_info.get("duplicate_detected", False):
            dup_emp = debug_info.get("duplicate_employee")
            emp_name = dup_emp.name if dup_emp else "N/A"
            emp_id = dup_emp.employee_id if dup_emp else "N/A"
            emp_dept = dup_emp.department if dup_emp else "N/A"

            # Draw a large translucent rectangle in the center
            pw, ph = 480, 240
            px1, py1 = (w - pw) // 2, (h - ph) // 2
            px2, py2 = px1 + pw, py1 + ph

            cv2.rectangle(frame, (px1, py1), (px2, py2), (12, 12, 12), -1)
            cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 0, 255), 2)

            title_text = "IDENTITY ALREADY ENROLLED"
            tsize = cv2.getTextSize(title_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0]
            tx = px1 + (pw - tsize[0]) // 2
            cv2.putText(frame, title_text, (tx, py1 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)

            details = [
                f"Employee: {emp_name}",
                f"Employee ID: {emp_id}",
                f"Department: {emp_dept}"
            ]
            dy = py1 + 95
            for line in details:
                lsize = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
                lx = px1 + (pw - lsize[0]) // 2
                cv2.putText(frame, line, (lx, dy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                dy += 35

    def get_guide_box(self, frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
        """Expose calculated guide box coordinates to validator components."""
        box_w = int(frame_w * 0.38)
        box_h = int(frame_h * 0.65)
        left = (frame_w - box_w) // 2
        top = (frame_h - box_h) // 2
        right = left + box_w
        bottom = top + box_h
        return left, top, right, bottom
