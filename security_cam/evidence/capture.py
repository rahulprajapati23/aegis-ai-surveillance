"""Asynchronous intrusion evidence capture service."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2

from .database import EventDatabase
from .logger import EvidenceLogger
from .models import EvidenceRecord, IntrusionEvent
from .registry import EvidenceRegistry

OnEvidenceSavedCallback = Callable[[EvidenceRecord, IntrusionEvent], None]


class EvidenceCaptureService:
    """Capture frames, persist images, and store metadata without blocking the camera loop."""

    def __init__(
        self,
        *,
        evidence_dir: Path,
        database_path: Path,
        log_path: Path,
        enabled: bool = True,
        max_workers: int = 2,
        on_evidence_saved: OnEvidenceSavedCallback | None = None,
        database: EventDatabase | None = None,
    ) -> None:
        self._enabled = enabled
        self._evidence_dir = evidence_dir
        self._registry = EvidenceRegistry()
        self._database = database or EventDatabase(database_path)
        self._logger = EvidenceLogger(log_path)
        self._on_evidence_saved = on_evidence_saved
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="evidence")
        self._evidence_dir.mkdir(parents=True, exist_ok=True)

    @property
    def database(self) -> EventDatabase:
        return self._database

    @staticmethod
    def build_image_filename(track_id: int, observed_at: datetime) -> str:
        stamp = observed_at.strftime("%Y_%m_%d_%H_%M_%S")
        return f"track{track_id}_{stamp}.jpg"

    def capture_async(self, frame, event: IntrusionEvent) -> bool:
        """Queue one evidence capture. Returns True when a new capture is scheduled."""
        if not self._enabled:
            return False

        if not self._registry.reserve(event.track_id):
            return False

        frame_copy = frame.copy()
        self._executor.submit(self._persist_capture, frame_copy, event)
        return True

    def _persist_capture(self, frame, event: IntrusionEvent) -> EvidenceRecord:
        day_folder = self._evidence_dir / event.observed_at.strftime("%Y-%m-%d")
        day_folder.mkdir(parents=True, exist_ok=True)

        filename = self.build_image_filename(event.track_id, event.observed_at)
        image_path = day_folder / filename
        cv2.imwrite(str(image_path), frame)

        timestamp = event.observed_at.strftime("%Y-%m-%d %H:%M:%S")
        record = self._database.insert_event(
            track_id=event.track_id,
            timestamp=timestamp,
            confidence=event.confidence,
            image_path=str(image_path),
            threat_level=event.threat_level,
            person_name=event.person_name,
            recognition_confidence=event.recognition_confidence,
            event_type=event.event_type,
        )
        self._logger.log_capture(
            track_id=event.track_id,
            image_filename=filename,
            observed_at=event.observed_at,
        )
        print(
            f"[{event.observed_at.strftime('%H:%M:%S')}]\n"
            f"Track ID {event.track_id}\n"
            f"Evidence Captured\n\n"
            f"Image:\n"
            f"{filename}\n"
        )
        if self._on_evidence_saved is not None:
            self._on_evidence_saved(record, event)
        return record

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)

    @property
    def registry(self) -> EvidenceRegistry:
        return self._registry
