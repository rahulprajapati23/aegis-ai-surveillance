"""Face recognition with per-track caching for performance."""

from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np

from ..geometry import Rectangle
from .database import FaceDatabase
from .models import AccessLevel, RecognitionResult

try:
    import face_recognition

    FACE_RECOGNITION_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    face_recognition = None
    FACE_RECOGNITION_AVAILABLE = False


@dataclass
class _CachedIdentity:
    result: RecognitionResult
    cached_at: float
    history: list[str]
    state: str = "ANALYZING"

class TrackIdentityCache:
    """Reuse recognition results per track ID and apply temporal averaging."""

    def __init__(self, ttl_seconds: float = 10.0, history_size: int = 4, required_confirmations: int = 3) -> None:
        self._ttl_seconds = ttl_seconds
        self._history_size = history_size
        self._required_confirmations = required_confirmations
        self._entries: dict[str, _CachedIdentity] = {}

    def get(self, track_id: str) -> RecognitionResult | None:
        entry = self._entries.get(track_id)
        if entry is None:
            return None
        if time.perf_counter() - entry.cached_at > self._ttl_seconds:
            del self._entries[track_id]
            return None
            
        return entry.result

    def set(self, track_id: str, result: RecognitionResult) -> None:
        now = time.perf_counter()
        existing = self._entries.get(track_id)
        
        history = existing.history if existing else []
        history.append(result.person_name)
        if len(history) > self._history_size:
            history.pop(0)
            
        state = "ANALYZING"
        final_result = result
        
        # Temporal averaging: if a name appears >= required_confirmations in history, it becomes STABLE
        if existing and existing.state == "STABLE":
            # Once stable, it stays stable unless history is completely overridden
            if history.count(result.person_name) >= self._required_confirmations:
                state = "STABLE"
            elif history.count(existing.result.person_name) > 0:
                # Keep the previous stable identity if we still have traces of it
                state = "STABLE"
                final_result = existing.result
        else:
            if history.count(result.person_name) >= self._required_confirmations:
                state = "STABLE"
                
        # Inject state
        import dataclasses
        final_result = dataclasses.replace(final_result, state=state)
        
        self._entries[track_id] = _CachedIdentity(result=final_result, cached_at=now, history=history, state=state)

    def clear_stale(self, active_track_ids: set[str]) -> None:
        stale_ids = [track_id for track_id in self._entries if track_id not in active_track_ids]
        for track_id in stale_ids:
            del self._entries[track_id]


class FaceRecognizer:
    """Detect and identify faces inside tracked person bounding boxes."""

    def __init__(
        self,
        database: FaceDatabase,
        *,
        match_threshold: float = 0.55,
        recognition_interval: int = 4,
        enabled: bool = True,
    ) -> None:
        self._database = database
        self._match_threshold = match_threshold
        self._recognition_interval = max(1, recognition_interval)
        self._enabled = enabled and FACE_RECOGNITION_AVAILABLE
        self._cache = TrackIdentityCache()
        self._known_embeddings: list[tuple] = []
        self._frame_counter = 0
        self._last_attempt_time: dict[str, float] = {}
        self._cooldown_seconds = 1.0
        self._reload_embeddings()

    @property
    def is_available(self) -> bool:
        return self._enabled

    def reload_database(self) -> None:
        self._reload_embeddings()
        self._cache = TrackIdentityCache()
        self._last_attempt_time.clear()

    def _reload_embeddings(self) -> None:
        self._known_embeddings = self._database.load_known_embeddings()

    def recognize_tracks(
        self,
        frame,
        persons: list[tuple[str, Rectangle, bool]],
        ) -> dict[str, RecognitionResult]:
        if not persons:
            return {}

        self._frame_counter += 1
        active_ids = {track_id for track_id, _, _ in persons}
        self._cache.clear_stale(active_ids)
        
        now = time.perf_counter()
        stale_attempts = [tid for tid in self._last_attempt_time if tid not in active_ids]
        for tid in stale_attempts:
            del self._last_attempt_time[tid]

        results: dict[str, RecognitionResult] = {}
        should_run_batch = self._frame_counter % self._recognition_interval == 0

        for track_id, bbox, in_restricted_zone in persons:
            cached = self._cache.get(track_id)
            # If they are in the restricted zone and face has not been detected yet, we retry face recognition
            if cached is not None and not (in_restricted_zone and not cached.face_detected):
                results[track_id] = cached
                continue

            if not self._enabled:
                results[track_id] = RecognitionResult.unknown(track_id)
                self._cache.set(track_id, results[track_id])
                continue

            # If the person is in the restricted zone, we bypass the frame stride check to try finding their face immediately!
            if not should_run_batch and not in_restricted_zone:
                results[track_id] = cached if cached is not None else RecognitionResult.unknown(track_id, face_detected=False)
                continue
                
            # Check cooldown for failed attempts
            if track_id in self._last_attempt_time:
                if (now - self._last_attempt_time[track_id]) < self._cooldown_seconds:
                    results[track_id] = cached if cached is not None else RecognitionResult.unknown(track_id, face_detected=False)
                    continue

            result = self._recognize_person(frame, track_id, bbox)
            results[track_id] = result
            self._cache.set(track_id, result)
            
            if not result.is_authorized:
                self._last_attempt_time[track_id] = now
            else:
                self._last_attempt_time.pop(track_id, None)

        return results

    def _recognize_person(self, frame, track_id: str, bbox: Rectangle) -> RecognitionResult:
        crop_info = self._extract_face_region(frame, bbox)
        if crop_info is None:
            return RecognitionResult.unknown(track_id, face_detected=False)
            
        crop, face_width, face_height = crop_info
        
        # Save crop to debug directory
        import os
        debug_dir = "debug_faces"
        os.makedirs(debug_dir, exist_ok=True)
        cv2.imwrite(os.path.join(debug_dir, f"track_{track_id}_{self._frame_counter}.jpg"), crop)

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb, model="hog")
        if not locations:
            return RecognitionResult.unknown(track_id, face_detected=False, face_width=face_width, face_height=face_height)

        encodings = face_recognition.face_encodings(rgb, locations)
        if not encodings:
            return RecognitionResult.unknown(track_id, face_detected=True, face_width=face_width, face_height=face_height)

        probe = encodings[0]
        if not self._known_embeddings:
            confidence = self._estimate_unknown_confidence(probe)
            return RecognitionResult.unknown(track_id, confidence=confidence, face_detected=True, face_width=face_width, face_height=face_height)

        best_profile = None
        best_distance = 1.0
        for profile, known_embedding in self._known_embeddings:
            distance = float(face_recognition.face_distance([np.array(known_embedding)], probe)[0])
            if distance < best_distance:
                best_distance = distance
                best_profile = profile

        confidence = max(0.0, min(1.0, 1.0 - best_distance))
        if best_profile is not None and best_distance <= self._match_threshold:
            return RecognitionResult(
                track_id=track_id,
                person_name=best_profile.name,
                employee_id=best_profile.employee_id,
                access_level=best_profile.access_level,
                recognition_confidence=confidence,
                face_detected=True,
                department=best_profile.department,
                distance=best_distance,
                face_width=face_width,
                face_height=face_height
            )

        res = RecognitionResult.unknown(track_id, confidence=confidence, face_detected=True, face_width=face_width, face_height=face_height)
        import dataclasses
        return dataclasses.replace(res, distance=best_distance)

    @staticmethod
    def _extract_face_region(frame, bbox: Rectangle):
        x1, y1, x2, y2 = bbox.to_int_xyxy()
        person_height = y2 - y1
        person_width = x2 - x1
        
        # Estimate head region from upper body
        face_bottom = y1 + int(person_height * 0.4) 
        face_width = int(person_width * 0.6)
        face_height = int((face_bottom - y1))
        
        if face_width < 120:  # Skip tiny faces
            return None

        # 20% padding to include chin, hair and ears
        pad_w = int(face_width * 0.2)
        pad_h = int(face_height * 0.2)
        
        left = max(0, x1 + int(person_width * 0.2) - pad_w)
        top = max(0, y1 - pad_h)
        right = min(frame.shape[1], x2 - int(person_width * 0.2) + pad_w)
        bottom = min(frame.shape[0], face_bottom + pad_h)
        
        if right - left < 30 or bottom - top < 30:
            return None
            
        crop = frame[top:bottom, left:right]
        return crop, right - left, bottom - top

    @staticmethod
    def _estimate_unknown_confidence(probe) -> float:
        return 0.82

    @staticmethod
    def encode_face_from_image(image) -> list[float] | None:
        if not FACE_RECOGNITION_AVAILABLE:
            raise RuntimeError(
                "face_recognition is not installed. Run: pip install face_recognition"
            )
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb, model="hog")
        if not locations:
            return None
        encodings = face_recognition.face_encodings(rgb, locations)
        if not encodings:
            return None
        return [float(value) for value in encodings[0]]
