"""Main security monitoring application."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import sys
import time

import cv2
from ultralytics import YOLO

from .config import AppConfig, load_config, project_root
from .evidence import EvidenceCaptureService, EvidenceRecord, IntrusionEvent
from .evidence.database import EventDatabase
from .geometry import Rectangle
from .identity import AccessLevel, EventType, FaceDatabase, FaceRecognizer, FACE_RECOGNITION_AVAILABLE
from .identity.access_log import AccessLogRegistry
from .identity.models import RecognitionResult
from .notifications import NotificationService, TelegramChannel

# New AI Security Guard Imports
from .perception import HumanDetector, AnimalDetector, VehicleDetector, ObjectDetector
from .tracking import Tracker, Track
from .memory import MemoryEngine, TrackMemory
from .reasoning import ReasoningEngine, BehaviorAnalyzer, ThreatAssessment
from .threat import ThreatEngine, ThreatLevel
from .voice import VoiceAssistant
from .vehicle import VehicleModule
from .license_plate import LicensePlateRecognizer
from .intelligence import GeminiClient, EventDispatcher, SceneAnalyzer, ReportBuilder
from .objects import (
    ENABLED_COCO_CLASS_IDS,
    PERSON_COCO_CLASS_ID,
    PersonObservation,
    ThreatScorer,
    associate_objects_with_persons,
    parse_object_detections,
)
from .tracking.legacy_registry import IntrusionRegistry # Keep legacy if needed temporarily
from .ui import StatusSnapshot, SurveillanceUIRenderer
from .ui.notifications import AlertNotificationManager, EvidenceNotificationManager
from .visuals import DetectionView
from .camera import ThreadedCamera


@dataclass(frozen=True)
class FrameStats:
    """Operator-facing metrics for the status panel."""

    fps: float
    current_time_text: str
    capture_ms: float
    inference_ms: float
    face_ms: float
    memory_ms: float
    total_ms: float


class SecurityMonitorApp:
    """YOLO tracking-based intrusion detection with object awareness and evidence capture."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config()
        root = project_root()
        evidence_root = root / self.config.evidence_dir

        self.zone = Rectangle(
            left=self.config.zone_left,
            top=self.config.zone_top,
            right=self.config.zone_right,
            bottom=self.config.zone_bottom,
        )
        self.model = YOLO(self.config.model_name)
        
        self.tracker = Tracker(
            ttl_seconds=self.config.tracking.get("track_ttl_seconds", 30.0),
            human_prefix=self.config.tracking.get("human_id_prefix", "H"),
            vehicle_prefix=self.config.tracking.get("vehicle_id_prefix", "V"),
            animal_prefix="A"
        )
        self.memory_engine = MemoryEngine(root / self.config.memory.get("db_path", "db/track_memory.db"))
        self.reasoning_engine = ReasoningEngine(self.config.reasoning.get("policy_file", "reasoning.yaml"))
        self.behavior_analyzer = BehaviorAnalyzer()
        self.threat_engine = ThreatEngine()
        self.voice_assistant = VoiceAssistant(
            tts_engine=self.config.voice.get("tts_engine", "pyttsx3"),
            cooldowns=self.config.voice.get("cooldown_seconds", {})
        )
        self.vehicle_module = VehicleModule(root / self.config.vehicle.get("db_path", "db/vehicle.db"))
        self.plate_recognizer = LicensePlateRecognizer(root / self.config.license_plate.get("db_path", "db/plates.db"))
        
        self.registry = IntrusionRegistry(
            cooldown_seconds=self.config.cooldown_seconds,
            track_ttl_seconds=self.config.track_ttl_seconds,
        )
        self.threat_scorer = ThreatScorer()
        database_path = root / self.config.evidence_db_path

        self.event_database = EventDatabase(database_path)
        self.access_log_registry = AccessLogRegistry()
        self.face_database = FaceDatabase(root / self.config.face_db_path)
        self.face_recognizer = FaceRecognizer(
            self.face_database,
            match_threshold=self.config.face_match_threshold,
            recognition_interval=self.config.face_recognition_interval,
            enabled=self.config.enable_face_recognition,
        )
        if self.config.enable_face_recognition and not FACE_RECOGNITION_AVAILABLE:
            print(
                "WARNING: face_recognition is not installed. "
                "Identity verification is disabled. Run: pip install face_recognition"
            )
        self.alert_notifications = AlertNotificationManager(
            duration_seconds=self.config.alert_notification_seconds,
        )
        self.notification_service = NotificationService(
            channels=[
                TelegramChannel(
                    bot_token=self.config.telegram_bot_token,
                    chat_id=self.config.telegram_chat_id,
                    enabled=self.config.telegram_enabled,
                    retry_attempts=self.config.telegram_retry_attempts,
                    retry_delay_seconds=self.config.telegram_retry_delay_seconds,
                ),
            ],
            database=self.event_database,
            log_path=root / self.config.alert_log_path,
            camera_name=self.config.camera_name,
            on_alert_sent=self.alert_notifications.trigger,
        )
        self.evidence_service = EvidenceCaptureService(
            evidence_dir=evidence_root,
            database_path=database_path,
            log_path=root / self.config.evidence_log_path,
            enabled=self.config.enable_evidence_capture,
            database=self.event_database,
            on_evidence_saved=self._on_evidence_saved,
        )
        self.evidence_notifications = EvidenceNotificationManager(
            duration_seconds=self.config.evidence_notification_seconds,
        )
        self.capture = self._create_capture()
        self.window_name = self.config.window_name
        self.frame_index = 0
        self.last_views: list[DetectionView] = []
        self.pending_intrusion_events: list[IntrusionEvent] = []
        
        # Latency tracking
        self.latency_capture_ms = 0.0
        self.latency_inference_ms = 0.0
        self.latency_face_ms = 0.0
        self.latency_memory_ms = 0.0
        self.latency_total_ms = 0.0
        
        self.last_fps = 0.0
        self.previous_loop_time: float | None = None
        self.ui_renderer = SurveillanceUIRenderer()
        self.restricted_zone_frames: dict[int, int] = {}
        self._zone_entry_times: dict[int, float] = {}

        # AI Security Supervisor (Gemini)
        self.gemini_client = GeminiClient()
        self.scene_analyzer = SceneAnalyzer(self.gemini_client)
        self.event_dispatcher = EventDispatcher(
            analyzer=self.scene_analyzer,
            on_report_ready=self._on_gemini_report
        )

    def _on_gemini_report(self, report, mem_data: dict) -> None:
        """Callback from EventDispatcher when Gemini finishes analysis."""
        # 1. Trigger voice announcement
        voice_text = ReportBuilder.extract_voice_announcement(report)
        if voice_text:
            self.voice_assistant.queue_announcement(voice_text, event_type="gemini_announcement")
            
        # 2. In a real system, we'd update the latest event in the DB with these notes.
        # For now, we print them to the console to avoid a complex DB join if the event
        # ID isn't directly available.
        print(f"\n[GEMINI SUPERVISOR] Track {mem_data.get('track_id')}")
        print(f"Summary: {report.summary}")
        print(f"Suspicious: {', '.join(report.suspicious_elements)}")
        print(f"Action: {report.security_recommendation}\n")

    def _inference_classes(self) -> list[int]:
        classes = [PERSON_COCO_CLASS_ID]
        
        # Add animal classes
        classes.extend([14, 15, 16, 17, 18, 19, 20, 21, 22, 23])
        # Add vehicle classes
        classes.extend([1, 2, 3, 5, 7])
        
        if self.config.enable_object_detection:
            classes.extend(ENABLED_COCO_CLASS_IDS)
            
        return list(set(classes))

    def _create_capture(self) -> ThreadedCamera:
        cam = ThreadedCamera(self.config.camera_index, self.config.capture_width, self.config.capture_height)
        return cam.start()

    def _prepare_inference_frame(self, frame):
        inference_frame = cv2.resize(frame, (self.config.inference_width, self.config.inference_height))
        scale_x = frame.shape[1] / float(self.config.inference_width)
        scale_y = frame.shape[0] / float(self.config.inference_height)
        return inference_frame, scale_x, scale_y

    def _passes_filters(self, bbox: Rectangle) -> bool:
        width = bbox.width
        height = bbox.height
        if width < self.config.min_box_width or height < self.config.min_box_height:
            return False

        if bbox.area < self.config.min_box_area:
            return False

        if height <= 0.0:
            return False

        aspect_ratio = width / height
        return self.config.min_aspect_ratio <= aspect_ratio <= self.config.max_aspect_ratio

    def _on_evidence_saved(self, record: EvidenceRecord, event: IntrusionEvent) -> None:
        if self.notification_service.has_enabled_channels:
            self.notification_service.queue_intrusion_alert(record, event)

    def _run_tracking(self, frame, observed_at: datetime, perf_now: float) -> tuple[list[DetectionView], list[IntrusionEvent]]:
        inference_frame, scale_x, scale_y = self._prepare_inference_frame(frame)
        start_time = time.perf_counter()
        results = self.model.track(
            source=inference_frame,
            persist=True,
            classes=self._inference_classes(),
            conf=min(self.config.confidence_threshold, self.config.object_confidence_threshold),
            imgsz=self.config.inference_width,
            verbose=False,
            tracker=self.config.tracker_config,
        )
        self.latency_inference_ms = (time.perf_counter() - start_time) * 1000.0

        if not results:
            self.tracker.update([], [], [], [], perf_now)
            return [], []

        result = results[0]
        boxes = result.boxes
        if boxes is None or boxes.xyxy is None or boxes.conf is None or boxes.cls is None:
            self.tracker.update([], [], [], [], perf_now)
            return [], []

        ids_tensor = getattr(boxes, "id", None)
        if ids_tensor is None:
            self.tracker.update([], [], [], [], perf_now)
            return [], []

        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        track_ids = ids_tensor.cpu().numpy().astype(int)

        # 1. Parse Detections
        raw_ids = []
        track_types = []
        bboxes = []
        confs = []
        
        person_observations = []
        raw_objects = []

        # Vehicle and Animal COCO classes
        VEHICLE_CLASSES = {1, 2, 3, 5, 7}
        ANIMAL_CLASSES = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}

        for index, coords in enumerate(xyxy):
            class_id = int(class_ids[index])
            confidence = float(confidences[index])
            track_id = int(track_ids[index])
            bbox = Rectangle.from_xyxy(tuple(coords)).scale(scale_x, scale_y)

            if class_id == PERSON_COCO_CLASS_ID:
                if confidence >= self.config.confidence_threshold and self._passes_filters(bbox):
                    raw_ids.append(track_id)
                    track_types.append("Human")
                    bboxes.append(bbox)
                    confs.append(confidence)
                    person_observations.append(PersonObservation(track_id=track_id, confidence=confidence, bbox=bbox, center=bbox.center))
            elif class_id in VEHICLE_CLASSES:
                if confidence >= self.config.perception.get("vehicle_confidence", 0.6):
                    raw_ids.append(track_id)
                    track_types.append("Vehicle")
                    bboxes.append(bbox)
                    confs.append(confidence)
            elif class_id in ANIMAL_CLASSES:
                if confidence >= self.config.perception.get("animal_confidence", 0.4):
                    raw_ids.append(track_id)
                    track_types.append("Animal")
                    bboxes.append(bbox)
                    confs.append(confidence)
            elif self.config.enable_object_detection and class_id in ENABLED_COCO_CLASS_IDS:
                if confidence >= self.config.object_confidence_threshold:
                    # We just need it in the parse_object_detections format
                    # Since we parse here individually, let's append to raw_objects format
                    pass # We will use the original parse_object_detections over all arrays

        # Parse carry-on objects
        if self.config.enable_object_detection:
            raw_objects = parse_object_detections(
                class_ids,
                confidences,
                xyxy,
                confidence_threshold=self.config.object_confidence_threshold,
                scale_x=scale_x,
                scale_y=scale_y,
            )

        # 2. Update Tracker
        active_tracks = self.tracker.update(raw_ids, track_types, bboxes, confs, perf_now)
        
        # 3. Object Association
        # To reuse old function, we need a list of PersonObservations mapping the newly assigned Tracker IDs
        # Wait, the associate_objects_with_persons uses the raw integer track_id.
        # It's better to map them via our custom string IDs.
        mapped_person_observations = []
        for track in active_tracks:
            if track.type == "Human":
                mapped_person_observations.append(PersonObservation(
                    track_id=track.id,  # Using custom string ID here
                    confidence=track.confidence,
                    bbox=track.bbox,
                    center=track.bbox.center
                ))
                
        object_map = associate_objects_with_persons(
            mapped_person_observations,
            raw_objects,
            proximity_margin_ratio=self.config.object_proximity_margin_ratio,
            proximity_distance_ratio=self.config.object_proximity_distance_ratio,
        )

        # 4. Identity Recognition (Faces)
        # Determine if each person is inside the zone
        persons_with_zone = []
        for person in mapped_person_observations:
            overlap_ratio = person.bbox.overlap_ratio(self.zone)
            zone_violation = overlap_ratio >= self.config.overlap_threshold
            # Note: face_recognizer needs the raw integer track_id or string? It uses whatever we pass.
            persons_with_zone.append((person.track_id, person.bbox, zone_violation))

        face_start = time.perf_counter()
        identity_map = self.face_recognizer.recognize_tracks(frame, persons_with_zone)
        self.latency_face_ms = (time.perf_counter() - face_start) * 1000.0

        detections: list[DetectionView] = []
        intrusion_events: list[IntrusionEvent] = []

        # Clean up stale tracks in MemoryEngine
        self.memory_engine.cleanup_stale([t.id for t in active_tracks])
        
        # Clean up zone_entry_times (if still used)
        current_track_ids = {t.id for t in active_tracks}
        stale_tracks = [tid for tid in self._zone_entry_times if tid not in current_track_ids]
        for tid in stale_tracks:
            self._zone_entry_times.pop(tid, None)

        mem_start = time.perf_counter()
        # 5. Process Active Tracks (Memory, Reasoning, Threat)
        for track in active_tracks:
            overlap_ratio = track.bbox.overlap_ratio(self.zone)
            zone_violation = overlap_ratio >= self.config.overlap_threshold
            
            associated = tuple(object_map.get(track.id, ()))
            object_names = [item.display_name for item in associated]
            
            # Identity assignment
            if track.type == "Human":
                identity = identity_map.get(track.id, RecognitionResult.unknown(track.id))
            else:
                identity = RecognitionResult.unknown(track.id, type_str=f"UNKNOWN {track.type.upper()}")

            # Memory update
            mem = self.memory_engine.update_track(
                track_id=track.id,
                track_type=track.type,
                current_time=perf_now,
                objects=object_names,
                in_zone=zone_violation,
                identity=identity.person_name
            )
            
            # Zone timing
            if zone_violation:
                if track.id not in self._zone_entry_times:
                    self._zone_entry_times[track.id] = perf_now
                    self.memory_engine.increment_zone_visit(track.id)
                threat_duration = perf_now - self._zone_entry_times[track.id]
            else:
                self._zone_entry_times.pop(track.id, None)
                threat_duration = 0.0

            # Behavior analysis
            behavior_flags = self.behavior_analyzer.analyze(mem, perf_now)
            for flag in behavior_flags:
                self.memory_engine.add_behavior_flag(track.id, flag)

            # Old HUD defaults
            hud_name = identity.display_name if track.type == "Human" else track.type.upper()
            hud_dept = identity.department if identity.department else "N/A"
            hud_confidence = identity.recognition_confidence if track.type == "Human" else track.confidence
            hud_access_level = identity.access_level.value if track.type == "Human" else "UNKNOWN"
            hud_is_authorized = identity.is_authorized if track.type == "Human" else False

            # Reasoning and Threat assessment
            assessment = self.reasoning_engine.evaluate(mem, in_restricted_zone=zone_violation)
            threat_level = assessment.level
            
            if track.type == "Human":
                hud_name = identity.person_name if identity.person_name != "UNKNOWN" else "UNKNOWN PERSON"
                security_intruder = threat_level in ["HIGH", "CRITICAL"]
            elif track.type == "Vehicle":
                plate_text = self.plate_recognizer.recognize(frame, track.bbox)
                mem = self.memory_engine.update_track(track.id, track.type, perf_now, plate=plate_text)
                hud_name = f"CAR - Plate: {plate_text}" if plate_text and plate_text != "PLATE READ FAILED" else "CAR - UNKNOWN PLATE"
                security_intruder = False
            else: # Animal
                security_intruder = False
                hud_name = "ANIMAL"

            # Legacy intrusion registry (keep to not break alerts)
            is_new_intrusion = self.registry.observe_track(
                track_id=track.id,
                observed_at=observed_at,
                perf_now=perf_now,
                confidence=track.confidence,
                overlap_ratio=overlap_ratio,
                is_intruder=security_intruder,
                box=track.bbox,
                associated_objects=object_names,
                threat_level=threat_level,
                zone_entry_time=self._zone_entry_times.get(track.id),
                threat_duration=threat_duration,
            )

            if is_new_intrusion:
                event_type = (
                    EventType.BLACKLISTED_INTRUSION.value
                    if track.type == "Human" and identity.access_level == AccessLevel.BLACKLISTED
                    else EventType.INTRUSION.value
                )
                
                # --- GEMINI INTELLIGENCE LAYER ---
                # Dispatch frame and memory data to Gemini for scene understanding automatically
                mem_dict = {
                    "track_id": track.id,
                    "identity": identity.person_name,
                    "threat_level": threat_level,
                    "objects": object_names,
                    "zone_duration": threat_duration,
                    "zone_visits": mem.zone_visits,
                    "behavior_flags": mem.behavior_flags,
                    "vehicle_plate": mem.vehicle_plate
                }
                self.event_dispatcher.dispatch(frame, mem_dict)
                # ---------------------------------

                intrusion_events.append(
                    IntrusionEvent(
                        track_id=track.id,
                        confidence=track.confidence,
                        threat_level=threat_level,
                        observed_at=observed_at,
                        associated_objects=object_names,
                        person_name=hud_name,
                        recognition_confidence=hud_confidence,
                        event_type=event_type,
                        is_critical=track.type == "Human" and identity.access_level == AccessLevel.BLACKLISTED,
                    )
                )
            elif zone_violation and hud_is_authorized and self.access_log_registry.reserve(track.id):
                import threading
                threading.Thread(
                    target=self.event_database.insert_access_log,
                    kwargs={
                        "track_id": track.id,
                        "person_name": identity.person_name,
                        "employee_id": identity.employee_id,
                        "recognition_confidence": identity.recognition_confidence,
                        "timestamp": observed_at.strftime("%Y-%m-%d %H:%M:%S"),
                        "event_type": EventType.ACCESS_GRANTED.value,
                    },
                    daemon=True
                ).start()

            detections.append(
                DetectionView(
                    track_id=track.id, # Now a string e.g., 'H5'
                    confidence=track.confidence,
                    overlap_ratio=overlap_ratio,
                    bbox=track.bbox,
                    center=track.bbox.center,
                    intruder=security_intruder,
                    associated_objects=object_names,
                    threat_level=threat_level,
                    identity_name=hud_name,
                    identity_confidence=hud_confidence,
                    access_level=hud_access_level,
                    is_authorized=hud_is_authorized,
                    in_restricted_zone=zone_violation,
                    department=hud_dept,
                    employee_id=identity.employee_id,
                    zone_entry_time=self._zone_entry_times.get(track.id),
                    threat_duration=threat_duration,
                    distance=getattr(identity, 'distance', 1.0),
                    state=getattr(identity, 'state', 'ANALYZING'),
                    face_width=getattr(identity, 'face_width', 0),
                    face_height=getattr(identity, 'face_height', 0),
                )
            )

        self.latency_memory_ms = (time.perf_counter() - mem_start) * 1000.0
        return detections, intrusion_events

    def _update_fps(self, loop_time: float) -> float:
        if self.previous_loop_time is None:
            self.previous_loop_time = loop_time
            self.last_fps = 0.0
            return self.last_fps

        frame_time = loop_time - self.previous_loop_time
        self.previous_loop_time = loop_time
        instant_fps = 1.0 / frame_time if frame_time > 0 else 0.0
        if self.last_fps <= 0.0:
            self.last_fps = instant_fps
        else:
            self.last_fps = 0.85 * self.last_fps + 0.15 * instant_fps
        return self.last_fps

    def _process_evidence_captures(self, frame, perf_now: float) -> None:
        for event in self.pending_intrusion_events:
            if self.evidence_service.capture_async(frame, event):
                self.registry.mark_evidence_captured(event.track_id)
                self.evidence_notifications.trigger(event.track_id, perf_now)
        self.pending_intrusion_events.clear()

    def _render_frame(self, frame, detections: list[DetectionView], stats: FrameStats, perf_now: float) -> None:
        is_intrusion = any(detection.intruder for detection in detections)
        self.ui_renderer.render(
            frame,
            zone=self.zone,
            detections=detections,
            status=StatusSnapshot(
                is_intrusion=is_intrusion,
                time_text=stats.current_time_text,
                people_count=len(detections),
                intrusion_count=self.registry.intrusion_count,
                fps=stats.fps,
            ),
            evidence_notification=self.evidence_notifications.current(perf_now),
            alert_notification=self.alert_notifications.current(perf_now),
        )

    def run(self) -> None:
        """Start the live security monitoring loop."""
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.config.capture_width, self.config.capture_height)

        self.voice_assistant.start()
        
        try:
            while True:
                loop_start = time.perf_counter()
                
                cap_start = time.perf_counter()
                grabbed, frame = self.capture.read()
                self.latency_capture_ms = (time.perf_counter() - cap_start) * 1000.0
                
                if not grabbed or frame is None:
                    print("Warning: failed to read frame from the webcam.")
                    time.sleep(0.01)
                    continue

                now_perf = time.perf_counter()
                observed_at = datetime.now()
                self.frame_index += 1

                should_infer = self.frame_index % self.config.frame_stride == 0 or not self.last_views
                if should_infer:
                    detections, intrusion_events = self._run_tracking(frame, observed_at, now_perf)
                    self.last_views = detections
                    self.pending_intrusion_events = intrusion_events
                else:
                    detections = self.last_views

                fps = self._update_fps(now_perf)
                
                self.latency_total_ms = (time.perf_counter() - loop_start) * 1000.0
                
                stats = FrameStats(
                    fps=fps,
                    current_time_text=observed_at.strftime("%H:%M:%S"),
                    capture_ms=self.latency_capture_ms,
                    inference_ms=self.latency_inference_ms,
                    face_ms=self.latency_face_ms,
                    memory_ms=self.latency_memory_ms,
                    total_ms=self.latency_total_ms
                )

                self._render_frame(frame, detections, stats, now_perf)
                self._process_evidence_captures(frame, now_perf)
                cv2.imshow(self.window_name, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("a"):
                    # Manual Operator Request for Scene Analysis
                    print("Manual scene analysis requested...")
                    # Gather top priority track to analyze if any
                    top_track_id = "UNKNOWN"
                    if self.last_views:
                        top_track = self.last_views[0] # Pick the first tracked entity
                        top_track_id = top_track.track_id
                        
                    mem_data = {
                        "track_id": top_track_id,
                        "identity": "MANUAL_REQUEST",
                        "threat_level": "INFO",
                        "objects": [],
                        "zone_duration": 0.0,
                        "zone_visits": 0,
                        "behavior_flags": ["Operator requested analysis"],
                        "vehicle_plate": None
                    }
                    self.event_dispatcher.dispatch(frame, mem_data, force=True)
        finally:
            self.capture.release()
            cv2.destroyAllWindows()
            self.evidence_service.shutdown()
            self.notification_service.shutdown()


def main() -> None:
    """Program entry point."""
    app = SecurityMonitorApp()
    app.run()
