"""Composable overlay renderers for the surveillance interface."""

from __future__ import annotations

from dataclasses import dataclass

import cv2

from ..geometry import Rectangle
from ..visuals import DetectionView
from .notifications import AlertSentNotification, EvidenceNotification
from .primitives import draw_multiline_translucent_label, draw_text, draw_translucent_rounded_rect
from .theme import SurveillanceTheme


@dataclass(frozen=True)
class StatusSnapshot:
    is_intrusion: bool
    time_text: str
    people_count: int
    intrusion_count: int
    fps: float


class RestrictedZoneRenderer:
    LABEL = "RESTRICTED AREA"

    def render(self, frame, zone: Rectangle, theme: SurveillanceTheme) -> None:
        x1, y1, x2, y2 = zone.to_int_xyxy()
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            theme.colors.restricted,
            theme.layout.zone_border_thickness,
            cv2.LINE_AA,
        )
        draw_text(
            frame,
            self.LABEL,
            (x1 + max(6, int(6 * theme.scale)), y1 + max(18, int(18 * theme.scale))),
            theme,
            color=theme.colors.restricted,
            scale=theme.typography.zone_label_scale,
            thickness=theme.typography.zone_label_thickness,
        )


class DetectionOverlayRenderer:
    def render(self, frame, detection: DetectionView, theme: SurveillanceTheme) -> None:
        if detection.access_level == "BLACKLISTED":
            color = (0, 0, 139)  # Dark Red in BGR
            thickness = max(theme.layout.intruder_box_thickness, theme.layout.intruder_box_thickness + 1)
        elif detection.is_authorized:
            color = (0, 255, 0)  # Green in BGR
            thickness = theme.layout.safe_box_thickness
        else:  # UNAUTHORIZED / UNKNOWN
            color = (0, 0, 255)  # Red in BGR
            thickness = theme.layout.intruder_box_thickness

        x1, y1, x2, y2 = detection.bbox.to_int_xyxy()
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        status_str = "AUTHORIZED"
        if detection.access_level == "BLACKLISTED":
            status_str = "BLACKLISTED"
        elif detection.access_level == "UNKNOWN":
            status_str = "UNAUTHORIZED"

        identity_pct = int(round(detection.identity_confidence * 100))
        lines = [
            f"Track ID: {detection.track_id}",
            f"Face Size: {detection.face_width}x{detection.face_height}",
            f"Name: {detection.identity_name}",
            f"Distance: {detection.distance:.2f}",
            f"Confidence: {identity_pct}%",
            f"Rec State: {detection.state}",
            f"Status: {status_str}",
            f"Threat Level: {detection.threat_level}",
        ]

        if detection.in_restricted_zone and not detection.is_authorized:
            lines.append(f"Zone Presence: {detection.threat_duration:.1f}s")

        # Determine name line color
        if status_str == "AUTHORIZED":
            name_color = (0, 255, 0)  # Green
        elif status_str == "BLACKLISTED":
            name_color = (0, 0, 139)  # Dark Red
        else:
            name_color = theme.colors.text

        # Determine status line color
        if status_str == "AUTHORIZED":
            status_color = (0, 255, 0)  # Green
        elif status_str == "BLACKLISTED":
            status_color = (0, 0, 139)  # Dark Red
        else:
            status_color = (0, 0, 255)  # Red for unauthorized

        line_colors = [
            theme.colors.text,  # Track ID
            name_color,  # Name
            theme.colors.text,  # Employee ID
            theme.colors.text,  # Department
            theme.colors.text,  # Confidence
            status_color,  # Status
            theme.threat_color(detection.threat_level),  # Threat Level
        ]

        if detection.in_restricted_zone and not detection.is_authorized:
            # Orange for pending, Red for confirmed (>= 5.0 seconds)
            line_colors.append((0, 0, 255) if detection.threat_duration >= 5.0 else (0, 165, 255))

        draw_multiline_translucent_label(
            frame,
            (x1, y1),
            lines,
            theme,
            accent_color=color,
            line_colors=line_colors,
        )


class StatusPanelRenderer:
    def render(self, frame, status: StatusSnapshot, theme: SurveillanceTheme) -> None:
        status_text = "INTRUSION" if status.is_intrusion else "SAFE"
        status_color = theme.colors.intrusion if status.is_intrusion else theme.colors.safe
        metric_lines = [
            f"Time: {status.time_text}",
            f"People: {status.people_count}",
            f"Intrusions: {status.intrusion_count}",
            f"FPS: {int(round(status.fps))}",
        ]

        padding = theme.typography.panel_padding
        margin = theme.layout.panel_margin
        font = theme.typography.font
        (status_width, status_height), _ = cv2.getTextSize(
            status_text, font, theme.typography.status_scale, theme.typography.status_thickness
        )
        metric_width = 0
        metric_height = 0
        for line in metric_lines:
            (width, height), _ = cv2.getTextSize(
                line, font, theme.typography.metric_scale, theme.typography.metric_thickness
            )
            metric_width = max(metric_width, width)
            metric_height += height + int(6 * theme.scale)

        status_row_width = theme.typography.status_dot_radius * 2 + int(10 * theme.scale) + status_width
        panel_width = max(status_row_width, metric_width) + padding * 2
        panel_height = padding + status_height + int(10 * theme.scale) + metric_height + padding
        x1, y1 = margin, margin
        x2, y2 = x1 + panel_width, y1 + panel_height

        draw_translucent_rounded_rect(
            frame, x1, y1, x2, y2, theme,
            fill_color=theme.colors.panel_fill,
            border_color=theme.colors.panel_border,
        )

        dot_center = (x1 + padding + theme.typography.status_dot_radius, y1 + padding + status_height // 2)
        cv2.circle(frame, dot_center, theme.typography.status_dot_radius, status_color, cv2.FILLED, cv2.LINE_AA)
        status_y = y1 + padding + status_height
        draw_text(
            frame,
            status_text,
            (dot_center[0] + theme.typography.status_dot_radius + int(10 * theme.scale), status_y),
            theme,
            color=status_color,
            scale=theme.typography.status_scale,
            thickness=theme.typography.status_thickness,
        )

        metric_y = status_y + int(12 * theme.scale)
        for line in metric_lines:
            (_, height), _ = cv2.getTextSize(
                line, font, theme.typography.metric_scale, theme.typography.metric_thickness
            )
            draw_text(
                frame,
                line,
                (x1 + padding, metric_y + height),
                theme,
                scale=theme.typography.metric_scale,
                thickness=theme.typography.metric_thickness,
            )
            metric_y += theme.typography.line_spacing


class EvidenceNotificationRenderer:
    """Draw a temporary evidence captured banner."""

    TITLE = "EVIDENCE CAPTURED"

    def render(self, frame, notification: EvidenceNotification, theme: SurveillanceTheme) -> None:
        frame_height, frame_width = frame.shape[:2]
        padding = theme.typography.panel_padding
        title_scale = theme.typography.status_scale
        detail_scale = theme.typography.metric_scale
        font = theme.typography.font

        detail_text = f"Track ID: {notification.track_id}"
        (title_width, title_height), _ = cv2.getTextSize(
            self.TITLE, font, title_scale, theme.typography.status_thickness
        )
        (detail_width, detail_height), _ = cv2.getTextSize(
            detail_text, font, detail_scale, theme.typography.metric_thickness
        )

        panel_width = max(title_width, detail_width) + padding * 3
        panel_height = title_height + detail_height + padding * 3 + int(8 * theme.scale)
        x1 = (frame_width - panel_width) // 2
        y1 = max(theme.layout.panel_margin, int(frame_height * 0.12))
        x2 = x1 + panel_width
        y2 = y1 + panel_height

        draw_translucent_rounded_rect(
            frame,
            x1,
            y1,
            x2,
            y2,
            theme,
            fill_color=theme.colors.panel_fill,
            border_color=theme.colors.safe,
            alpha=0.84,
        )

        draw_text(
            frame,
            self.TITLE,
            (x1 + padding, y1 + padding + title_height),
            theme,
            color=theme.colors.safe,
            scale=title_scale,
            thickness=theme.typography.status_thickness,
        )
        draw_text(
            frame,
            detail_text,
            (x1 + padding, y2 - padding),
            theme,
            scale=detail_scale,
            thickness=theme.typography.metric_thickness,
        )


class AlertSentNotificationRenderer:
    """Draw a temporary alert sent banner."""

    TITLE = "ALERT SENT"

    def render(self, frame, notification: AlertSentNotification, theme: SurveillanceTheme) -> None:
        frame_height, frame_width = frame.shape[:2]
        padding = theme.typography.panel_padding
        title_scale = theme.typography.status_scale
        detail_scale = theme.typography.metric_scale
        font = theme.typography.font

        detail_text = f"Track ID: {notification.track_id}"
        (title_width, title_height), _ = cv2.getTextSize(
            self.TITLE, font, title_scale, theme.typography.status_thickness
        )
        (detail_width, detail_height), _ = cv2.getTextSize(
            detail_text, font, detail_scale, theme.typography.metric_thickness
        )

        panel_width = max(title_width, detail_width) + padding * 3
        panel_height = title_height + detail_height + padding * 3 + int(8 * theme.scale)
        x1 = (frame_width - panel_width) // 2
        y1 = max(theme.layout.panel_margin, int(frame_height * 0.22))
        x2 = x1 + panel_width
        y2 = y1 + panel_height

        draw_translucent_rounded_rect(
            frame,
            x1,
            y1,
            x2,
            y2,
            theme,
            fill_color=theme.colors.panel_fill,
            border_color=theme.colors.restricted,
            alpha=0.84,
        )

        draw_text(
            frame,
            self.TITLE,
            (x1 + padding, y1 + padding + title_height),
            theme,
            color=theme.colors.restricted,
            scale=title_scale,
            thickness=theme.typography.status_thickness,
        )
        draw_text(
            frame,
            detail_text,
            (x1 + padding, y2 - padding),
            theme,
            scale=detail_scale,
            thickness=theme.typography.metric_thickness,
        )

class DiagnosticPanelRenderer:
    def render(self, frame, stats, theme: SurveillanceTheme) -> None:
        lines = [
            f"Capture: {stats.capture_ms:.1f}ms",
            f"Inference: {stats.inference_ms:.1f}ms",
            f"Face Rec: {stats.face_ms:.1f}ms",
            f"Memory/DB: {stats.memory_ms:.1f}ms",
            f"Total E2E: {stats.total_ms:.1f}ms"
        ]
        
        font = theme.typography.font
        scale = theme.typography.metric_scale * 0.9
        thickness = theme.typography.metric_thickness
        padding = theme.typography.panel_padding
        margin = theme.layout.panel_margin
        
        max_width = 0
        total_height = 0
        for line in lines:
            (w, h), _ = cv2.getTextSize(line, font, scale, thickness)
            max_width = max(max_width, w)
            total_height += h + int(6 * theme.scale)
            
        panel_width = max_width + padding * 2
        panel_height = total_height + padding * 2
        
        # Position at top right
        frame_height, frame_width = frame.shape[:2]
        x1 = frame_width - panel_width - margin
        y1 = margin
        x2 = frame_width - margin
        y2 = margin + panel_height
        
        draw_translucent_rounded_rect(
            frame, x1, y1, x2, y2, theme,
            fill_color=(20, 20, 20),
            border_color=(100, 100, 100),
            alpha=0.7
        )
        
        y = y1 + padding
        for line in lines:
            (w, h), _ = cv2.getTextSize(line, font, scale, thickness)
            draw_text(
                frame,
                line,
                (x1 + padding, y + h),
                theme,
                scale=scale,
                thickness=thickness,
                color=(0, 255, 255) # Yellow text for diagnostics
            )
            y += h + int(6 * theme.scale)
