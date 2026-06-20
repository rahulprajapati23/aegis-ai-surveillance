"""Telegram Bot API alert channel."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
import urllib.error
import urllib.request

from .base import AlertPayload, NotificationChannel


class TelegramChannel(NotificationChannel):
    """Send intrusion alerts with evidence photos via Telegram."""

    API_BASE = "https://api.telegram.org/bot{token}/sendPhoto"

    def __init__(
        self,
        *,
        bot_token: str,
        chat_id: str,
        enabled: bool,
        retry_attempts: int = 3,
        retry_delay_seconds: float = 2.0,
    ) -> None:
        self._bot_token = bot_token.strip()
        self._chat_id = chat_id.strip()
        self._enabled = enabled
        self._retry_attempts = max(1, retry_attempts)
        self._retry_delay_seconds = max(0.5, retry_delay_seconds)

    @property
    def channel_name(self) -> str:
        return "Telegram"

    def is_enabled(self) -> bool:
        return self._enabled and bool(self._bot_token) and bool(self._chat_id)

    def send(self, payload: AlertPayload) -> bool:
        if not self.is_enabled():
            return False

        image_path = Path(payload.image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Evidence image not found: {image_path}")

        last_error: Exception | None = None
        for attempt in range(1, self._retry_attempts + 1):
            try:
                self._send_photo_once(image_path, payload.format_caption())
                return True
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
                last_error = error
                if attempt < self._retry_attempts:
                    time.sleep(self._retry_delay_seconds * attempt)

        if last_error is not None:
            raise last_error
        return False

    def _send_photo_once(self, image_path: Path, caption: str) -> None:
        url = self.API_BASE.format(token=self._bot_token)
        boundary = f"----CamAIBoundary{uuid.uuid4().hex}"
        image_bytes = image_path.read_bytes()

        body = self._build_multipart_body(
            boundary=boundary,
            fields={
                "chat_id": self._chat_id,
                "caption": caption,
            },
            file_field="photo",
            file_name=image_path.name,
            file_bytes=image_bytes,
            file_content_type="image/jpeg",
        )

        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=30) as response:
            response_body = response.read().decode("utf-8")
            payload = json.loads(response_body)
            if not payload.get("ok"):
                description = payload.get("description", "Unknown Telegram API error")
                raise ValueError(description)

    @staticmethod
    def _build_multipart_body(
        *,
        boundary: str,
        fields: dict[str, str],
        file_field: str,
        file_name: str,
        file_bytes: bytes,
        file_content_type: str,
    ) -> bytes:
        lines: list[bytes] = []

        for name, value in fields.items():
            lines.append(f"--{boundary}\r\n".encode())
            lines.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
            lines.append(value.encode("utf-8"))
            lines.append(b"\r\n")

        lines.append(f"--{boundary}\r\n".encode())
        lines.append(
            f'Content-Disposition: form-data; name="{file_field}"; filename="{file_name}"\r\n'.encode()
        )
        lines.append(f"Content-Type: {file_content_type}\r\n\r\n".encode())
        lines.append(file_bytes)
        lines.append(b"\r\n")
        lines.append(f"--{boundary}--\r\n".encode())
        return b"".join(lines)
