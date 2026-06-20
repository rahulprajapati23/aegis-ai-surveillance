"""Head pose estimation using face_recognition (dlib) landmarks, solvePnP, and confidence scoring."""

import math
from typing import Dict, List, Tuple
import cv2
import numpy as np


class HeadPoseEstimator:
    """Estimates head pose (yaw, pitch, roll) and computes pose confidence levels."""

    # 3D facial model coordinates aligned with OpenCV camera space:
    # X points right, Y points down, Z points forward (away from camera)
    FACE_3D_MODEL = np.array([
        [0.0, 0.0, 0.0],            # Nose tip (Origin)
        [0.0, 330.0, 65.0],         # Chin (below nose, further back)
        [225.0, -170.0, 135.0],     # Left eye outer corner (to the right, above nose, further back)
        [-225.0, -170.0, 135.0],    # Right eye outer corner (to the left, above nose, further back)
        [150.0, 150.0, 125.0],      # Left mouth corner (to the right, below nose, further back)
        [-150.0, 150.0, 125.0]      # Right mouth corner (to the left, below nose, further back)
    ], dtype=np.float32)

    def __init__(self) -> None:
        pass

    @staticmethod
    def calculate_pose_confidence(target: str, yaw: float, pitch: float, roll: float) -> float:
        """Compute alignment confidence (0% to 100%) for a target posture.
        
        Boundary thresholds map to exactly 80.0% confidence.
        """
        if target == "FRONT":
            # FRONT ideal: yaw=0, pitch=0, roll=0. Bounds: yaw 20, pitch 15, roll 15.
            dev_y = abs(yaw) / 20.0
            dev_p = abs(pitch) / 15.0
            dev_r = abs(roll) / 15.0
            max_dev = max(dev_y, dev_p, dev_r)
            confidence = 100.0 - 20.0 * max_dev
            
        elif target == "LEFT":
            # LEFT ideal: yaw=-35, pitch=0. Boundary: yaw=-25.
            if yaw <= -35.0:
                dev_y = 0.0
            else:
                dev_y = (yaw - (-35.0)) / 10.0  # at -25, dev_y is 1.0
            dev_p = abs(pitch) / 20.0
            max_dev = max(dev_y, dev_p)
            confidence = 100.0 - 20.0 * max_dev
            
        elif target == "RIGHT":
            # RIGHT ideal: yaw=35, pitch=0. Boundary: yaw=25.
            if yaw >= 35.0:
                dev_y = 0.0
            else:
                dev_y = (35.0 - yaw) / 10.0  # at 25, dev_y is 1.0
            dev_p = abs(pitch) / 20.0
            max_dev = max(dev_y, dev_p)
            confidence = 100.0 - 20.0 * max_dev
            
        elif target == "UP":
            # UP ideal: pitch=30, yaw=0. Boundary: pitch=20.
            if pitch >= 30.0:
                dev_p = 0.0
            else:
                dev_p = (30.0 - pitch) / 10.0  # at 20, dev_p is 1.0
            dev_y = abs(yaw) / 20.0
            max_dev = max(dev_p, dev_y)
            confidence = 100.0 - 20.0 * max_dev
            
        elif target == "DOWN":
            # DOWN ideal: pitch=-30, yaw=0. Boundary: pitch=-20.
            if pitch <= -30.0:
                dev_p = 0.0
            else:
                dev_p = (pitch - (-30.0)) / 10.0  # at -20, dev_p is 1.0
            dev_y = abs(yaw) / 20.0
            max_dev = max(dev_p, dev_y)
            confidence = 100.0 - 20.0 * max_dev
            
        else:
            confidence = 0.0

        return max(0.0, min(100.0, confidence))

    def estimate_pose(
        self, landmarks: Dict[str, List[Tuple[int, int]]], frame_width: int, frame_height: int
    ) -> Tuple[str, float, float, float, Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Calculate head pose angles and nose projection vectors.
        
        Returns:
            Tuple of:
                - pose_label: 'FRONT', 'LEFT', 'RIGHT', 'UP', 'DOWN', or 'UNKNOWN'
                - yaw: degree of rotation left/right (negative is left, positive is right)
                - pitch: degree of rotation up/down (negative is down, positive is up)
                - roll: degree of rotation tilt (rotation around Z-axis)
                - nose_proj: ((p1_x, p1_y), (p2_x, p2_y)) projection pixels for 3D vector drawing
        """
        w, h = frame_width, frame_height

        try:
            # Extract 2D points from the dlib landmarks dictionary
            nose_tip = landmarks["nose_tip"][2]
            chin = landmarks["chin"][8]
            
            # Viewer's right-of-image eye outer corner (anatomical left eye outer, larger X)
            img_right_eye = landmarks["right_eye"][3]
            # Viewer's left-of-image eye outer corner (anatomical right eye outer, smaller X)
            img_left_eye = landmarks["left_eye"][0]
            
            # Viewer's right-of-image mouth corner (anatomical left, larger X)
            img_right_mouth = landmarks["top_lip"][6]
            # Viewer's left-of-image mouth corner (anatomical right, smaller X)
            img_left_mouth = landmarks["top_lip"][0]

            image_points = np.array([
                [float(nose_tip[0]), float(nose_tip[1])],
                [float(chin[0]), float(chin[1])],
                [float(img_right_eye[0]), float(img_right_eye[1])],
                [float(img_left_eye[0]), float(img_left_eye[1])],
                [float(img_right_mouth[0]), float(img_right_mouth[1])],
                [float(img_left_mouth[0]), float(img_left_mouth[1])]
            ], dtype=np.float32)
        except (KeyError, IndexError) as err:
            print(f"[HeadPoseEstimator] Landmarks parsing error: {err}")
            return "UNKNOWN", 0.0, 0.0, 0.0, ((w // 2, h // 2), (w // 2, h // 2))

        # Approximate camera parameters
        focal_length = w
        center = (w / 2.0, h / 2.0)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float32)

        dist_coeffs = np.zeros((4, 1), dtype=np.float32)

        # Solve Perspective-n-Point to find head orientation
        success, rvec, tvec = cv2.solvePnP(
            self.FACE_3D_MODEL, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return "UNKNOWN", 0.0, 0.0, 0.0, ((w // 2, h // 2), (w // 2, h // 2))

        # Calculate rotation matrix from rotation vector
        rmat, _ = cv2.Rodrigues(rvec)

        # Extract Euler angles (yaw, pitch, roll) from rotation matrix
        pitch = math.asin(np.clip(rmat[1, 2], -1.0, 1.0))
        yaw = math.atan2(rmat[0, 2], rmat[2, 2])
        roll = math.atan2(rmat[1, 0], rmat[1, 1])

        # Convert to degrees
        pitch = math.degrees(pitch)
        yaw = math.degrees(yaw)
        roll = math.degrees(roll)

        # Re-orient yaw / pitch signs for intuitive labels:
        # Yaw: looking right -> positive, looking left -> negative
        # Pitch: looking up -> positive, looking down -> negative
        yaw = -yaw
        pitch = -pitch

        # Project 3D vector straight out from the nose (along Z-axis)
        nose_end_point3D = np.array([[0.0, 0.0, 120.0]], dtype=np.float32)
        nose_end_point2D, _ = cv2.projectPoints(
            nose_end_point3D, rvec, tvec, camera_matrix, dist_coeffs
        )
        
        p1 = (int(image_points[0][0]), int(image_points[0][1]))
        p2 = (int(nose_end_point2D[0][0][0]), int(nose_end_point2D[0][0][1]))
        nose_proj = (p1, p2)

        # Classification using user requested dead-zones:
        # FRONT: Yaw -20 to +20, Pitch -15 to +15, Roll -15 to +15
        # LEFT: Yaw < -25
        # RIGHT: Yaw > +25
        # UP: Pitch > +20
        # DOWN: Pitch < -20
        # Dead-zones between:
        # Yaw: [-25 to -20] and [20 to 25] -> UNKNOWN
        # Pitch: [-20 to -15] and [15 to 20] -> UNKNOWN
        pose_label = "UNKNOWN"

        if abs(yaw) <= 20.0 and abs(pitch) <= 15.0 and abs(roll) <= 15.0:
            pose_label = "FRONT"
        elif yaw < -25.0 and abs(pitch) <= 20.0:
            pose_label = "LEFT"
        elif yaw > 25.0 and abs(pitch) <= 20.0:
            pose_label = "RIGHT"
        elif pitch > 20.0 and abs(yaw) <= 20.0:
            pose_label = "UP"
        elif pitch < -20.0 and abs(yaw) <= 20.0:
            pose_label = "DOWN"

        return pose_label, yaw, pitch, roll, nose_proj
