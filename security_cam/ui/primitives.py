"""Low-level OpenCV drawing primitives for the surveillance UI."""

from __future__ import annotations

import cv2

from .theme import SurveillanceTheme


def draw_text(
    frame,
    text: str,
    position: tuple[int, int],
    theme: SurveillanceTheme,
    *,
    color: tuple[int, int, int] | None = None,
    scale: float | None = None,
    thickness: int | None = None,
    shadow: bool = True,
) -> tuple[int, int]:
    """Draw anti-aliased text and return its (width, height)."""
    font = theme.typography.font
    scale = scale if scale is not None else theme.typography.metric_scale
    thickness = thickness if thickness is not None else theme.typography.metric_thickness
    color = color if color is not None else theme.colors.text

    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    if shadow:
        cv2.putText(
            frame,
            text,
            position,
            font,
            scale,
            theme.colors.text_shadow,
            thickness + 1,
            cv2.LINE_AA,
        )
    cv2.putText(frame, text, position, font, scale, color, thickness, cv2.LINE_AA)
    return width, height + baseline


def draw_translucent_rounded_rect(
    frame,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    theme: SurveillanceTheme,
    *,
    fill_color: tuple[int, int, int],
    border_color: tuple[int, int, int],
    alpha: float = 0.72,
) -> None:
    """Draw a semi-transparent rounded panel with a subtle border."""
    radius = theme.typography.panel_radius
    overlay = frame.copy()

    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), fill_color, cv2.FILLED)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), fill_color, cv2.FILLED)
    cv2.circle(overlay, (x1 + radius, y1 + radius), radius, fill_color, cv2.FILLED)
    cv2.circle(overlay, (x2 - radius, y1 + radius), radius, fill_color, cv2.FILLED)
    cv2.circle(overlay, (x1 + radius, y2 - radius), radius, fill_color, cv2.FILLED)
    cv2.circle(overlay, (x2 - radius, y2 - radius), radius, fill_color, cv2.FILLED)

    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
    _draw_rounded_border(frame, x1, y1, x2, y2, radius, border_color, 1)


def draw_translucent_label(
    frame,
    top_left: tuple[int, int],
    text: str,
    theme: SurveillanceTheme,
    *,
    accent_color: tuple[int, int, int],
    alpha: float = 0.78,
) -> None:
    """Draw a compact tag label above a bounding box."""
    font = theme.typography.font
    scale = theme.typography.label_scale
    thickness = theme.typography.label_thickness
    padding_x = theme.layout.label_padding_x
    padding_y = theme.layout.label_padding_y

    (text_width, text_height), _baseline = cv2.getTextSize(text, font, scale, thickness)
    x, anchor_y = top_left
    label_height = text_height + padding_y * 2
    label_width = text_width + padding_x * 2 + theme.layout.label_gap + max(2, int(3 * theme.scale))

    top = max(0, anchor_y - label_height - theme.layout.label_gap)
    left = max(0, x)
    right = left + label_width
    bottom = top + label_height

    overlay = frame.copy()
    cv2.rectangle(overlay, (left, top), (right, bottom), theme.colors.label_fill, cv2.FILLED)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    accent_width = max(2, int(3 * theme.scale))
    cv2.rectangle(frame, (left, top), (left + accent_width, bottom), accent_color, cv2.FILLED)

    text_x = left + accent_width + padding_x
    text_y = bottom - padding_y
    draw_text(
        frame,
        text,
        (text_x, text_y),
        theme,
        color=theme.colors.text,
        scale=scale,
        thickness=thickness,
        shadow=False,
    )


def draw_multiline_translucent_label(
    frame,
    top_left: tuple[int, int],
    lines: list[str],
    theme: SurveillanceTheme,
    *,
    accent_color: tuple[int, int, int],
    line_colors: list[tuple[int, int, int]] | None = None,
    alpha: float = 0.78,
) -> None:
    """Draw a compact multi-line tag above a bounding box."""
    if not lines:
        return

    font = theme.typography.font
    scale = theme.typography.label_scale
    thickness = theme.typography.label_thickness
    padding_x = theme.layout.label_padding_x
    padding_y = theme.layout.label_padding_y
    line_step = int(16 * theme.scale)

    max_width = 0
    total_text_height = 0
    for line in lines:
        (width, height), _ = cv2.getTextSize(line, font, scale, thickness)
        max_width = max(max_width, width)
        total_text_height += height

    line_gap = max(2, int(3 * theme.scale))
    label_height = total_text_height + line_gap * (len(lines) - 1) + padding_y * 2
    accent_width = max(2, int(3 * theme.scale))
    label_width = max_width + padding_x * 2 + accent_width

    x, anchor_y = top_left
    top = max(0, anchor_y - label_height - theme.layout.label_gap)
    left = max(0, x)
    right = left + label_width
    bottom = top + label_height

    overlay = frame.copy()
    cv2.rectangle(overlay, (left, top), (right, bottom), theme.colors.label_fill, cv2.FILLED)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
    cv2.rectangle(frame, (left, top), (left + accent_width, bottom), accent_color, cv2.FILLED)

    text_x = left + accent_width + padding_x
    text_y = top + padding_y
    for index, line in enumerate(lines):
        (_, height), _ = cv2.getTextSize(line, font, scale, thickness)
        text_y += height
        color = theme.colors.text
        if line_colors and index < len(line_colors):
            color = line_colors[index]
        draw_text(
            frame,
            line,
            (text_x, text_y),
            theme,
            color=color,
            scale=scale,
            thickness=thickness,
            shadow=False,
        )
        text_y += line_gap


def _draw_rounded_border(
    frame,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    radius: int,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    cv2.line(frame, (x1 + radius, y1), (x2 - radius, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1 + radius, y2), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y1 + radius), (x1, y2 - radius), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1 + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)
    cv2.ellipse(frame, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(frame, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(frame, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(frame, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness, cv2.LINE_AA)
