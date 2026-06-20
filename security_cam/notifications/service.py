"""Asynchronous multi-channel notification orchestrator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Callable

from ..evidence.database import EventDatabase
from ..evidence.models import EvidenceRecord, IntrusionEvent
from .base import AlertPayload, NotificationChannel
from .logger import AlertLogger
from .registry import AlertRegistry


class NotificationService:
    """Queue and deliver intrusion alerts without blocking the camera loop."""

    def __init__(
        self,
        *,
        channels: list[NotificationChannel],
        database: EventDatabase,
        log_path: Path,
        camera_name: str,
        on_alert_sent: Callable[[int], None] | None = None,
        max_workers: int = 2,
    ) -> None:
        self._channels = [channel for channel in channels if channel.is_enabled()]
        self._database = database
        self._logger = AlertLogger(log_path)
        self._camera_name = camera_name
        self._on_alert_sent = on_alert_sent
        self._registry = AlertRegistry()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="alerts")

    @property
    def has_enabled_channels(self) -> bool:
        return bool(self._channels)

    def queue_intrusion_alert(self, record: EvidenceRecord, event: IntrusionEvent) -> bool:
        """Queue an alert after evidence was saved. Returns True when queued."""
        if not self._channels:
            return False

        if not self._registry.reserve(event.track_id):
            return False

        self._executor.submit(self._deliver_alert, record, event)
        return True

    def _deliver_alert(self, record: EvidenceRecord, event: IntrusionEvent) -> None:
        payload = AlertPayload(
            event_id=record.event_id,
            track_id=record.track_id,
            camera_name=self._camera_name,
            threat_level=record.threat_level,
            confidence=record.confidence,
            timestamp=record.timestamp,
            objects=event.associated_objects,
            image_path=record.image_path,
            person_name=event.person_name,
            recognition_confidence=event.recognition_confidence,
            is_critical=event.is_critical,
        )

        for channel in self._channels:
            self._send_with_retries(channel, payload, event.observed_at)

    def _send_with_retries(self, channel: NotificationChannel, payload: AlertPayload, observed_at: datetime) -> None:
        try:
            if channel.send(payload):
                alert_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self._database.mark_alert_sent(payload.event_id, alert_timestamp)
                self._logger.log_success(
                    track_id=payload.track_id,
                    channel=channel.channel_name,
                    observed_at=observed_at,
                )
                if self._on_alert_sent is not None:
                    self._on_alert_sent(payload.track_id)
        except Exception as error:  # noqa: BLE001 - alert channel must never crash monitoring
            self._logger.log_failure(
                track_id=payload.track_id,
                channel=channel.channel_name,
                error_message=str(error),
                observed_at=observed_at,
                attempt=1,
            )
            print(
                f"WARNING: {channel.channel_name} delivery failed for "
                f"Track ID {payload.track_id}: {error}"
            )

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)
