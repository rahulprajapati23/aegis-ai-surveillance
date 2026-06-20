"""Temporary on-screen evidence and alert notifications."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time


@dataclass(frozen=True)
class EvidenceNotification:
    track_id: int


@dataclass(frozen=True)
class AlertSentNotification:
    track_id: int


class EvidenceNotificationManager:
    """Shows a short-lived evidence captured banner."""

    def __init__(self, duration_seconds: float = 2.5) -> None:
        self._duration_seconds = duration_seconds
        self._active_until: float | None = None
        self._track_id: int | None = None

    def trigger(self, track_id: int, perf_now: float) -> None:
        self._track_id = track_id
        self._active_until = perf_now + self._duration_seconds

    def current(self, perf_now: float) -> EvidenceNotification | None:
        if self._active_until is None or self._track_id is None:
            return None
        if perf_now >= self._active_until:
            self._active_until = None
            self._track_id = None
            return None
        return EvidenceNotification(track_id=self._track_id)


class AlertNotificationManager:
    """Shows a short-lived alert sent banner (thread-safe trigger)."""

    def __init__(self, duration_seconds: float = 2.5) -> None:
        self._duration_seconds = duration_seconds
        self._lock = threading.Lock()
        self._active_until: float | None = None
        self._track_id: int | None = None

    def trigger(self, track_id: int) -> None:
        with self._lock:
            self._track_id = track_id
            self._active_until = time.perf_counter() + self._duration_seconds

    def current(self, perf_now: float) -> AlertSentNotification | None:
        with self._lock:
            if self._active_until is None or self._track_id is None:
                return None
            if perf_now >= self._active_until:
                self._active_until = None
                self._track_id = None
                return None
            return AlertSentNotification(track_id=self._track_id)
