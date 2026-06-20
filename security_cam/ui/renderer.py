"""Top-level surveillance UI renderer."""

from __future__ import annotations

import cv2
import time

from ..geometry import Rectangle
from ..visuals import DetectionView
from .components import (
    AlertSentNotificationRenderer,
    DetectionOverlayRenderer,
    EvidenceNotificationRenderer,
    RestrictedZoneRenderer,
    StatusPanelRenderer,
    StatusSnapshot,
    DiagnosticPanelRenderer,
)
from .notifications import AlertSentNotification, EvidenceNotification
from .theme import SurveillanceTheme


class SurveillanceUIRenderer:
    def __init__(self) -> None:
        self._zone_renderer = RestrictedZoneRenderer()
        self._detection_renderer = DetectionOverlayRenderer()
        self._status_renderer = StatusPanelRenderer()
        self._evidence_notification_renderer = EvidenceNotificationRenderer()
        self._alert_notification_renderer = AlertSentNotificationRenderer()
        self._diagnostic_renderer = DiagnosticPanelRenderer()

    def render(
        self,
        frame,
        *,
        zone: Rectangle,
        detections: list[DetectionView],
        status: StatusSnapshot,
        stats=None,
        evidence_notification: EvidenceNotification | None = None,
        alert_notification: AlertSentNotification | None = None,
    ) -> None:
        height, width = frame.shape[:2]
        theme = SurveillanceTheme.from_frame(width, height)
        self._zone_renderer.render(frame, zone, theme)
        for detection in detections:
            self._detection_renderer.render(frame, detection, theme)
        self._status_renderer.render(frame, status, theme)
        if evidence_notification is not None:
            self._evidence_notification_renderer.render(frame, evidence_notification, theme)
        if alert_notification is not None:
            self._alert_notification_renderer.render(frame, alert_notification, theme)
        if stats is not None:
            self._diagnostic_renderer.render(frame, stats, theme)

        # Flashing red border and text alert if any blacklisted person is detected
        is_blacklisted = any(d.access_level == "BLACKLISTED" for d in detections)
        if is_blacklisted:
            cv2.rectangle(frame, (0, 0), (width - 1, height - 1), theme.colors.intrusion, 12)
            if int(time.time() * 2.5) % 2 == 0:
                cv2.putText(
                    frame, "CRITICAL THREAT: BLACKLISTED TARGET DETECTED",
                    (width // 2 - 250, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, theme.colors.intrusion, 2, cv2.LINE_AA
                )
