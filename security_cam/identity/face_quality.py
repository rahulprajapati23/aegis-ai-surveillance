"""Automated biometric face quality validation module with metric caching for live debugging."""

import math
from typing import Dict, List, Tuple
import cv2
import numpy as np


class FaceQualityValidator:
    """Validates face placement, lighting, blurriness, and features against biometric standards."""

    def __init__(
        self,
        min_blur_threshold: float = 35.0,
        min_brightness: float = 40.0,
        max_brightness: float = 235.0,
        min_ear: float = 0.14,
    ) -> None:
        self.min_blur_threshold = min_blur_threshold
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.min_ear = min_ear

        # Cached metrics for live debug panels
        self.last_blur_var = 0.0
        self.last_mean_brightness = 0.0
        self.last_face_height_ratio = 0.0
        self.last_left_ear = 0.0
        self.last_right_ear = 0.0

    @staticmethod
    def _dist_2d(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        """Calculate Euclidean distance in 2D between two points."""
        return math.dist(p1, p2)

    def calculate_ear(self, landmarks: Dict[str, List[Tuple[int, int]]]) -> Tuple[float, float]:
        """Compute Eye Aspect Ratio (EAR) for both eyes to verify they are open.
        
        Dlib 6-point eye layout:
          - Left Eye: 6 points (clockwise: inner corner, top-1, top-2, outer corner, bottom-2, bottom-1)
          - Right Eye: 6 points (clockwise: outer corner, top-1, top-2, inner corner, bottom-2, bottom-1)
        """
        try:
            left_eye = landmarks["left_eye"]
            right_eye = landmarks["right_eye"]

            # Left eye EAR
            l_a = self._dist_2d(left_eye[1], left_eye[5])
            l_b = self._dist_2d(left_eye[2], left_eye[4])
            l_c = self._dist_2d(left_eye[0], left_eye[3])
            left_ear = (l_a + l_b) / (2.0 * l_c) if l_c > 0 else 0.0

            # Right eye EAR
            r_a = self._dist_2d(right_eye[1], right_eye[5])
            r_b = self._dist_2d(right_eye[2], right_eye[4])
            r_c = self._dist_2d(right_eye[0], right_eye[3])
            right_ear = (r_a + r_b) / (2.0 * r_c) if r_c > 0 else 0.0

            return left_ear, right_ear
        except (KeyError, IndexError):
            return 0.0, 0.0

    def validate_frame(
        self,
        frame: np.ndarray,
        landmarks: Dict[str, List[Tuple[int, int]]],
        num_faces: int,
        roll: float,
        guide_box: Tuple[int, int, int, int],  # (left, top, right, bottom) pixel coordinates
    ) -> Tuple[bool, Dict[str, bool]]:
        """Run all biometric validation checks on the current frame.
        
        Returns:
            - overall_pass: True if all critical checks pass, else False
            - checks: Dictionary mapping check names to boolean pass status
        """
        h, w = frame.shape[:2]
        checks = {
            "single_face": num_faces == 1,
            "face_centered": False,
            "face_inside_box": False,
            "optimal_distance": False,
            "no_extreme_tilt": abs(roll) <= 15.0,
            "not_blurry": False,
            "good_lighting": False,
            "eyes_visible": False,
        }

        # Reset caches
        self.last_blur_var = 0.0
        self.last_mean_brightness = 0.0
        self.last_face_height_ratio = 0.0
        self.last_left_ear = 0.0
        self.last_right_ear = 0.0

        if num_faces != 1:
            return False, checks

        # Get face bounding box bounds
        all_pts = []
        for feature in landmarks.values():
            all_pts.extend([pt for pt in feature if pt is not None])
        
        x_coords = [pt[0] for pt in all_pts]
        y_coords = [pt[1] for pt in all_pts]
        
        face_l, face_r = int(min(x_coords)), int(max(x_coords))
        face_t, face_b = int(min(y_coords)), int(max(y_coords))
        face_cx = (face_l + face_r) / 2
        face_cy = (face_t + face_b) / 2
        face_h = face_b - face_t

        # 1. Check center alignment
        guide_l, guide_t, guide_r, guide_b = guide_box
        guide_cx = (guide_l + guide_r) // 2
        guide_cy = (guide_t + guide_b) // 2
        
        # Center check (max 85 pixel offset)
        checks["face_centered"] = (abs(face_cx - guide_cx) < 85) and (abs(face_cy - guide_cy) < 85)

        # 2. Check if completely inside guide box boundaries
        checks["face_inside_box"] = (
            face_l >= (guide_l - 35) and
            face_r <= (guide_r + 35) and
            face_t >= (guide_t - 35) and
            face_b <= (guide_b + 35)
        )

        # 3. Check distance (face height must occupy a reasonable portion of the guide height)
        guide_height = guide_b - guide_t
        face_to_guide_ratio = face_h / guide_height if guide_height > 0 else 0.0
        self.last_face_height_ratio = face_to_guide_ratio
        checks["optimal_distance"] = 0.35 <= face_to_guide_ratio <= 0.85

        # Extract quality metrics from the guide box region for consistency
        # (face detection already runs on the box crop, so box-region metrics are coherent)
        guide_l, guide_t, guide_r, guide_b = guide_box
        box_crop = frame[guide_t:guide_b, guide_l:guide_r]

        if box_crop.size > 0:
            gray_box = cv2.cvtColor(box_crop, cv2.COLOR_BGR2GRAY)

            # 4. Blur check using Laplacian variance on the box region
            blur_var = cv2.Laplacian(gray_box, cv2.CV_64F).var()
            self.last_blur_var = blur_var
            checks["not_blurry"] = blur_var >= self.min_blur_threshold

            # 5. Brightness check using mean pixel intensity of the box region
            mean_brightness = float(gray_box.mean())
            self.last_mean_brightness = mean_brightness
            checks["good_lighting"] = self.min_brightness <= mean_brightness <= self.max_brightness
        else:
            checks["not_blurry"] = False
            checks["good_lighting"] = False

        # 6. Eye openness checks
        left_ear, right_ear = self.calculate_ear(landmarks)
        self.last_left_ear = left_ear
        self.last_right_ear = right_ear
        checks["eyes_visible"] = (left_ear >= self.min_ear) and (right_ear >= self.min_ear)

        # Overall pass requires all items to be True
        overall_pass = all(checks.values())
        return overall_pass, checks
