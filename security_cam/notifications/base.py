"""Notification payload and channel interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class AlertPayload:
    """Alert data sent to external notification channels."""

    event_id: int
    track_id: int
    camera_name: str
    threat_level: str
    confidence: float
    timestamp: str
    objects: tuple[str, ...]
    image_path: str
    person_name: str = "UNKNOWN"
    recognition_confidence: float = 0.0
    is_critical: bool = False

    def format_caption(self) -> str:
        detection_pct = int(round(self.recognition_confidence * 100))
        confidence_pct = int(round(self.confidence * 100))
        objects_text = ", ".join(self.objects) if self.objects else "None"

        if self.is_critical:
            header = "🔴 CRITICAL SECURITY ALERT"
            person_line = f"Person:\n{self.person_name}\n\nBLACKLISTED"
        else:
            header = "🚨 SECURITY ALERT"
            person_line = f"Person:\n{self.person_name}"

        return (
            f"{header}\n\n"
            f"{person_line}\n\n"
            f"Track ID:\n{self.track_id}\n\n"
            f"Threat Level:\n{self.threat_level}\n\n"
            f"Recognition:\n{detection_pct}%\n\n"
            f"Detection Confidence:\n{confidence_pct}%\n\n"
            f"Time:\n{self.timestamp}\n\n"
            f"Objects:\n{objects_text}\n\n"
            "Evidence attached."
        )


class NotificationChannel(ABC):
    """Base interface for alert delivery channels."""

    @property
    @abstractmethod
    def channel_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def is_enabled(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def send(self, payload: AlertPayload) -> bool:
        """Send an alert. Returns True on success."""
        raise NotImplementedError
