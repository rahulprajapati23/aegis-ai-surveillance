"""Visual theme: colors, typography, and resolution-aware scaling."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ColorPalette:
    safe: tuple[int, int, int] = (80, 200, 0)
    intrusion: tuple[int, int, int] = (40, 40, 230)
    restricted: tuple[int, int, int] = (0, 200, 255)
    text: tuple[int, int, int] = (255, 255, 255)
    text_shadow: tuple[int, int, int] = (0, 0, 0)
    panel_fill: tuple[int, int, int] = (38, 38, 38)
    panel_border: tuple[int, int, int] = (85, 85, 85)
    label_fill: tuple[int, int, int] = (20, 20, 20)
    threat_low: tuple[int, int, int] = (80, 200, 0)
    threat_medium: tuple[int, int, int] = (0, 165, 255)
    threat_high: tuple[int, int, int] = (40, 40, 230)
    employee: tuple[int, int, int] = (255, 180, 0)


@dataclass(frozen=True)
class Typography:
    font: int
    status_scale: float
    status_thickness: int
    metric_scale: float
    metric_thickness: int
    label_scale: float
    label_thickness: int
    zone_label_scale: float
    zone_label_thickness: int
    line_spacing: int
    panel_padding: int
    panel_radius: int
    status_dot_radius: int


@dataclass(frozen=True)
class LayoutMetrics:
    panel_margin: int
    safe_box_thickness: int
    intruder_box_thickness: int
    zone_border_thickness: int
    label_padding_x: int
    label_padding_y: int
    label_gap: int


@dataclass(frozen=True)
class SurveillanceTheme:
    colors: ColorPalette
    typography: Typography
    layout: LayoutMetrics
    frame_width: int
    frame_height: int
    scale: float
    BASE_HEIGHT = 720

    @classmethod
    def from_frame(cls, frame_width: int, frame_height: int) -> SurveillanceTheme:
        scale = max(0.72, min(2.1, frame_height / cls.BASE_HEIGHT))
        colors = ColorPalette()

        def s(value: float) -> int:
            return max(1, int(round(value * scale)))

        def sf(value: float) -> float:
            return round(value * scale, 2)

        typography = Typography(
            font=0,
            status_scale=sf(0.62),
            status_thickness=max(1, s(2)),
            metric_scale=sf(0.48),
            metric_thickness=max(1, s(1)),
            label_scale=sf(0.44),
            label_thickness=max(1, s(1)),
            zone_label_scale=sf(0.50),
            zone_label_thickness=max(1, s(1)),
            line_spacing=s(20),
            panel_padding=s(14),
            panel_radius=s(10),
            status_dot_radius=s(7),
        )
        layout = LayoutMetrics(
            panel_margin=s(16),
            safe_box_thickness=max(1, s(1)),
            intruder_box_thickness=max(2, s(2)),
            zone_border_thickness=max(1, s(1)),
            label_padding_x=s(6),
            label_padding_y=s(4),
            label_gap=s(4),
        )
        return cls(colors, typography, layout, frame_width, frame_height, scale)

    def threat_color(self, threat_level: str) -> tuple[int, int, int]:
        normalized = threat_level.upper()
        if normalized in ("HIGH", "CRITICAL"):
            return self.colors.threat_high
        if normalized == "MEDIUM":
            return self.colors.threat_medium
        return self.colors.threat_low
