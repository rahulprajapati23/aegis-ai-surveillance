"""Application configuration loading and defaults."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration for the security camera application."""

    model_name: str = "yolo11n.pt"
    tracker_config: str = "bytetrack.yaml"
    camera_index: int = 0
    capture_width: int = 960
    capture_height: int = 540
    inference_width: int = 640
    inference_height: int = 360
    confidence_threshold: float = 0.8
    min_box_width: int = 40
    min_box_height: int = 80
    min_box_area: int = 3200
    min_aspect_ratio: float = 0.18
    max_aspect_ratio: float = 1.10
    overlap_threshold: float = 0.50
    frame_stride: int = 2
    cooldown_seconds: float = 2.5
    track_ttl_seconds: float = 3.0
    zone_left: int = 150
    zone_top: int = 110
    zone_right: int = 490
    zone_bottom: int = 370
    window_name: str = "AI Security Camera - Intrusion Detection"
    show_debug_lines: bool = False
    enable_object_detection: bool = True
    object_confidence_threshold: float = 0.45
    object_proximity_margin_ratio: float = 0.30
    object_proximity_distance_ratio: float = 0.55
    evidence_dir: str = "evidence"
    evidence_db_path: str = "evidence/events.db"
    evidence_log_path: str = "evidence/evidence.log"
    enable_evidence_capture: bool = True
    evidence_notification_seconds: float = 2.5
    camera_name: str = "Main Gate"
    telegram_enabled: bool = False
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    telegram_retry_attempts: int = 3
    telegram_retry_delay_seconds: float = 2.0
    alert_log_path: str = "evidence/alerts.log"
    alert_notification_seconds: float = 2.5
    enable_face_recognition: bool = True
    face_db_path: str = "face_db/faces.db"
    face_match_threshold: float = 0.55
    face_recognition_interval: int = 4
    face_enrollment_samples: int = 3
    
    # AI Security Guard specific config
    perception: dict = None
    tracking: dict = None
    memory: dict = None
    reasoning: dict = None
    voice: dict = None
    vehicle: dict = None
    license_plate: dict = None

    def __post_init__(self):
        # Initialize default dicts if None
        if self.perception is None:
            object.__setattr__(self, "perception", {
                "human_confidence": 0.5,
                "animal_confidence": 0.4,
                "vehicle_confidence": 0.6,
                "object_confidence": 0.5,
                "human_min_bbox_area": 5000
            })
        if self.tracking is None:
            object.__setattr__(self, "tracking", {
                "track_ttl_seconds": 30,
                "human_id_prefix": "H",
                "vehicle_id_prefix": "V"
            })
        if self.memory is None:
            object.__setattr__(self, "memory", {"db_path": "db/track_memory.db"})
        if self.reasoning is None:
            object.__setattr__(self, "reasoning", {"policy_file": "reasoning.yaml"})
        if self.voice is None:
            object.__setattr__(self, "voice", {
                "enabled": True,
                "tts_engine": "pyttsx3",
                "cooldown_seconds": {
                    "identity": 5, "zone": 3, "threat": 2
                }
            })
        if self.vehicle is None:
            object.__setattr__(self, "vehicle", {"plate_ocr_confidence": 0.75, "db_path": "db/vehicle.db"})
        if self.license_plate is None:
            object.__setattr__(self, "license_plate", {"db_path": "db/plates.db"})

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "AppConfig":
        """Build a config from a JSON dictionary."""
        defaults = cls()
        return cls(
            model_name=str(data.get("model_name", defaults.model_name)),
            tracker_config=str(data.get("tracker_config", defaults.tracker_config)),
            camera_index=int(data.get("camera_index", defaults.camera_index)),
            capture_width=int(data.get("capture_width", defaults.capture_width)),
            capture_height=int(data.get("capture_height", defaults.capture_height)),
            inference_width=int(data.get("inference_width", defaults.inference_width)),
            inference_height=int(data.get("inference_height", defaults.inference_height)),
            confidence_threshold=float(data.get("confidence_threshold", defaults.confidence_threshold)),
            min_box_width=int(data.get("min_box_width", defaults.min_box_width)),
            min_box_height=int(data.get("min_box_height", defaults.min_box_height)),
            min_box_area=int(data.get("min_box_area", defaults.min_box_area)),
            min_aspect_ratio=float(data.get("min_aspect_ratio", defaults.min_aspect_ratio)),
            max_aspect_ratio=float(data.get("max_aspect_ratio", defaults.max_aspect_ratio)),
            overlap_threshold=float(data.get("overlap_threshold", defaults.overlap_threshold)),
            frame_stride=max(1, int(data.get("frame_stride", defaults.frame_stride))),
            cooldown_seconds=float(data.get("cooldown_seconds", defaults.cooldown_seconds)),
            track_ttl_seconds=float(data.get("track_ttl_seconds", defaults.track_ttl_seconds)),
            zone_left=int(data.get("zone_left", defaults.zone_left)),
            zone_top=int(data.get("zone_top", defaults.zone_top)),
            zone_right=int(data.get("zone_right", defaults.zone_right)),
            zone_bottom=int(data.get("zone_bottom", defaults.zone_bottom)),
            window_name=str(data.get("window_name", defaults.window_name)),
            show_debug_lines=bool(data.get("show_debug_lines", defaults.show_debug_lines)),
            enable_object_detection=bool(data.get("enable_object_detection", defaults.enable_object_detection)),
            object_confidence_threshold=float(
                data.get("object_confidence_threshold", defaults.object_confidence_threshold)
            ),
            object_proximity_margin_ratio=float(
                data.get("object_proximity_margin_ratio", defaults.object_proximity_margin_ratio)
            ),
            object_proximity_distance_ratio=float(
                data.get("object_proximity_distance_ratio", defaults.object_proximity_distance_ratio)
            ),
            evidence_dir=str(data.get("evidence_dir", defaults.evidence_dir)),
            evidence_db_path=str(data.get("evidence_db_path", defaults.evidence_db_path)),
            evidence_log_path=str(data.get("evidence_log_path", defaults.evidence_log_path)),
            enable_evidence_capture=bool(data.get("enable_evidence_capture", defaults.enable_evidence_capture)),
            evidence_notification_seconds=float(
                data.get("evidence_notification_seconds", defaults.evidence_notification_seconds)
            ),
            camera_name=str(data.get("camera_name", defaults.camera_name)),
            telegram_enabled=bool(data.get("telegram_enabled", defaults.telegram_enabled)),
            telegram_bot_token=str(data.get("telegram_bot_token", defaults.telegram_bot_token)),
            telegram_chat_id=str(data.get("telegram_chat_id", defaults.telegram_chat_id)),
            telegram_retry_attempts=max(1, int(data.get("telegram_retry_attempts", defaults.telegram_retry_attempts))),
            telegram_retry_delay_seconds=float(
                data.get("telegram_retry_delay_seconds", defaults.telegram_retry_delay_seconds)
            ),
            alert_log_path=str(data.get("alert_log_path", defaults.alert_log_path)),
            alert_notification_seconds=float(
                data.get("alert_notification_seconds", defaults.alert_notification_seconds)
            ),
            enable_face_recognition=bool(data.get("enable_face_recognition", defaults.enable_face_recognition)),
            face_db_path=str(data.get("face_db_path", defaults.face_db_path)),
            face_match_threshold=float(data.get("face_match_threshold", defaults.face_match_threshold)),
            face_recognition_interval=max(1, int(data.get("face_recognition_interval", defaults.face_recognition_interval))),
            face_enrollment_samples=max(1, int(data.get("face_enrollment_samples", defaults.face_enrollment_samples))),
            perception=data.get("perception", defaults.perception),
            tracking=data.get("tracking", defaults.tracking),
            memory=data.get("memory", defaults.memory),
            reasoning=data.get("reasoning", defaults.reasoning),
            voice=data.get("voice", defaults.voice),
            vehicle=data.get("vehicle", defaults.vehicle),
            license_plate=data.get("license_plate", defaults.license_plate)
        )


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_config_path() -> Path:
    """Return the project-level configuration path."""
    return Path(__file__).resolve().parent.parent / "config.json"


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load configuration from disk, falling back to defaults."""
    path = config_path or default_config_path()
    if not path.exists():
        return AppConfig()

    with path.open("r", encoding="utf-8") as config_file:
        raw_data = json.load(config_file)

    if not isinstance(raw_data, dict):
        raise ValueError(f"Invalid configuration file: {path}")

    return AppConfig.from_dict(raw_data)
