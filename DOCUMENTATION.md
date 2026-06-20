# AI Security Camera — Complete Documentation

**camai** is a commercial-style AI security monitoring system built with Python, OpenCV, and Ultralytics YOLO. It detects people, tracks them with persistent IDs, monitors a restricted zone, associates carried objects, scores threat levels, and automatically captures intrusion evidence.

---

## Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [System Requirements](#system-requirements)
4. [Installation](#installation)
5. [How to Run](#how-to-run)
6. [Project Structure](#project-structure)
7. [System Architecture](#system-architecture)
8. [Detection Pipeline](#detection-pipeline)
9. [Restricted Zone & Intrusion Logic](#restricted-zone--intrusion-logic)
10. [Object Awareness](#object-awareness)
11. [Threat Scoring](#threat-scoring)
12. [Professional UI](#professional-ui)
13. [Evidence Capture System](#evidence-capture-system)
14. [Configuration Reference](#configuration-reference)
15. [Evidence Output](#evidence-output)
16. [SQLite Database](#sqlite-database)
17. [Performance Tuning](#performance-tuning)
18. [Troubleshooting](#troubleshooting)
19. [Future Roadmap](#future-roadmap)

---

## Overview

This system transforms a standard webcam into an intelligent security monitor suitable for warehouses, factories, industrial sites, and control rooms.

**Core workflow:**

```
Person Detected
      ↓
Track ID Assigned
      ↓
Person Enters Restricted Zone
      ↓
Intrusion Triggered (once per track)
      ↓
Evidence Image Captured
      ↓
Saved to Database + Log
      ↓
"EVIDENCE CAPTURED" Notification
      ↓
Continue Monitoring
```

---

## Features

### Phase 1 — Person Detection & Tracking
- YOLO11 person detection
- ByteTrack-based persistent Track IDs
- Confidence and geometry filtering
- Frame skipping for better FPS

### Phase 2 — Intrusion Detection
- Configurable restricted zone rectangle
- Overlap-ratio based intrusion test
- One intrusion event per Track ID
- Intrusion counter

### Phase 3 — Professional UI
- Compact status panel (SAFE / INTRUSION)
- Thin green/red bounding boxes
- Yellow restricted zone outline
- Resolution-aware scaling (720p / 1080p / 1440p)
- Clean operator-focused layout

### Phase 4 — Object Awareness
- Detects objects near tracked persons:
  - Backpack, Handbag, Suitcase
  - Laptop, Cell Phone, Bottle
  - Chair
- Person-centric association (ignores unrelated objects)
- Threat level scoring (LOW / MEDIUM / HIGH)
- On-screen object and threat display

### Phase 5 — Evidence Capture
- Automatic frame capture on intrusion
- Date-organized image folders
- SQLite event database
- Append-only log file
- On-screen "EVIDENCE CAPTURED" notification (2.5s)
- Async saving (non-blocking camera loop)
- Duplicate protection per Track ID

---

## System Requirements

| Requirement | Details |
|-------------|---------|
| Python | 3.12 or newer |
| Webcam | Built-in or USB camera |
| OS | Windows, macOS, or Linux |
| RAM | 4 GB minimum (8 GB recommended) |
| GPU | Optional (CPU inference supported) |

**Dependencies:**
- `opencv-python` >= 4.10.0
- `ultralytics` >= 8.3.0
- SQLite (built into Python)

---

## Installation

### 1. Clone or download the project

```bash
cd camai
```

### 2. Create a virtual environment

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify installation

```bash
pip show ultralytics opencv-python
python -c "from security_cam.app import SecurityMonitorApp; print('OK')"
```

> **Note:** On first run, YOLO will automatically download `yolo11n.pt` model weights (~6 MB).

---

## How to Run

### Windows (recommended)

```bash
run.bat
```

### Manual start

```bash
python main.py
```

### Quit

Press **`q`** while the camera window is focused.

---

## Project Structure

```text
camai/
├── main.py                    # Application entry point
├── config.json                # Runtime settings (editable)
├── requirements.txt           # Python dependencies
├── run.bat                    # Windows launcher
├── README.md                  # Quick start guide
├── DOCUMENTATION.md           # This file
│
├── evidence/                  # Auto-created on first intrusion
│   ├── events.db              # SQLite database
│   ├── evidence.log           # Text activity log
│   └── YYYY-MM-DD/            # Daily image folders
│       └── track5_2026_06_18_08_45_22.jpg
│
└── security_cam/
    ├── app.py                 # Main application loop
    ├── config.py              # Config loader
    ├── geometry.py            # Rectangle math & overlap
    ├── tracking.py            # Intrusion registry
    ├── visuals.py             # DetectionView data model
    │
    ├── objects/               # Object awareness module
    │   ├── catalog.py         # Object class registry
    │   ├── detection.py       # Parse YOLO object results
    │   ├── association.py     # Link objects to persons
    │   └── threat.py          # Threat scoring rules
    │
    ├── evidence/              # Evidence capture module
    │   ├── capture.py         # Async image + DB service
    │   ├── database.py        # SQLite events table
    │   ├── registry.py        # Duplicate prevention
    │   ├── logger.py          # File logging
    │   └── models.py          # Event data models
    │
    └── ui/                    # Professional overlay UI
        ├── theme.py           # Colors, fonts, scaling
        ├── primitives.py      # Drawing helpers
        ├── components.py      # Zone, detection, status renderers
        ├── notifications.py   # Evidence captured banner
        └── renderer.py        # UI orchestrator
```

---

## System Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│                     SecurityMonitorApp                       │
├─────────────────────────────────────────────────────────────┤
│  Webcam → YOLO Track (single pass) → Person + Object Parse  │
│       → Object Association → Threat Scoring                  │
│       → Intrusion Registry → DetectionView                    │
│       → UI Renderer → Evidence Capture (async)              │
└─────────────────────────────────────────────────────────────┘
```

| Module | Responsibility |
|--------|----------------|
| `app.py` | Main loop, inference orchestration |
| `tracking.py` | Per-track intrusion state |
| `objects/` | Object detection, association, threat |
| `evidence/` | Image capture, SQLite, logging |
| `ui/` | On-frame professional overlays |

---

## Detection Pipeline

### Single-pass YOLO inference

The system runs **one** `model.track()` call per processed frame with all required classes:

- Person (COCO class 0) — tracked with persistent IDs
- Objects (backpack, phone, etc.) — detected and associated

This avoids running YOLO twice and keeps FPS high.

### Person filtering

A detection is accepted only if:

| Filter | Default |
|--------|---------|
| Confidence | >= 0.80 |
| Min box width | >= 40 px |
| Min box height | >= 80 px |
| Min box area | >= 3200 px² |
| Aspect ratio | 0.18 – 1.10 |

### Frame stride

With `frame_stride: 2`, inference runs every 2nd frame. Detection results are cached between frames to maintain smooth tracking display.

---

## Restricted Zone & Intrusion Logic

### Zone configuration

The restricted area is a rectangle in `config.json`:

```json
"zone_left": 150,
"zone_top": 110,
"zone_right": 490,
"zone_bottom": 370
```

### Overlap calculation

```
overlap_ratio = intersection_area(person_box, zone) / person_box_area
```

If `overlap_ratio >= overlap_threshold` (default 0.50), the person is an **intruder**.

### Duplicate prevention

| Track ID | Behavior |
|----------|----------|
| ID 5 enters zone | Intrusion triggered once |
| ID 5 stays in zone | No repeat intrusion |
| ID 8 enters later | New intrusion event |

---

## Object Awareness

### Detected object classes

| Object | COCO ID | UI Label |
|--------|---------|----------|
| Backpack | 24 | Backpack |
| Handbag | 26 | Handbag |
| Suitcase | 28 | Suitcase |
| Bottle | 39 | Bottle |
| Chair | 56 | Chair |
| Laptop | 63 | Laptop |
| Cell Phone | 67 | Phone |

### Association logic

Objects are linked to the **nearest tracked person** only when:

1. Object center is inside an expanded person bounding box (30% margin), **or**
2. Object center is within proximity distance (55% of person size)

Unrelated objects elsewhere in the frame are **ignored**.

### On-screen display per person

```
ID:4 | 94%
Objects: Backpack, Phone
Threat: LOW
```

---

## Threat Scoring

Rule-based scoring (extensible for future weapon classes):

| Condition | Threat Level |
|-----------|--------------|
| Person only | LOW |
| Person + backpack / phone / laptop | LOW |
| Person + large container (suitcase ≥ 12% of person area) | MEDIUM |
| Person + 3 or more distinct object types | MEDIUM |
| Person + weapon (future custom classes) | HIGH |

Threat line color:
- **LOW** — Green
- **MEDIUM** — Amber
- **HIGH** — Red

---

## Professional UI

### Status panel (top-left)

```
┌─────────────────────┐
│ 🟢 SAFE             │
│ Time: 07:49:29      │
│ People: 1           │
│ Intrusions: 1       │
│ FPS: 55             │
└─────────────────────┘
```

### Color scheme (BGR)

| Element | Color |
|---------|-------|
| Safe person | Green |
| Intruder | Red |
| Restricted zone | Yellow |
| Text | White |
| Panel background | Dark transparent gray |

### Resolution scaling

UI automatically scales based on frame height (base: 720p). Works on 720p, 1080p, and 1440p feeds.

---

## Evidence Capture System

### When evidence is captured

Evidence is saved **once** when a tracked person triggers their **first** intrusion.

### What is saved

| Field | Example |
|-------|---------|
| Track ID | 5 |
| Timestamp | 2026-06-18 08:45:22 |
| Confidence | 0.94 |
| Threat Level | LOW |
| Image Path | evidence/2026-06-18/track5_2026_06_18_08_45_22.jpg |

### Folder structure

```text
evidence/
├── events.db
├── evidence.log
└── 2026-06-18/
    ├── track5_2026_06_18_08_45_22.jpg
    └── track8_2026_06_18_09_12_04.jpg
```

### File naming

```
track{ID}_{YYYY}_{MM}_{DD}_{HH}_{MM}_{SS}.jpg
```

Example: `track5_2026_06_18_08_45_22.jpg`

### On-screen notification

After capture, a banner appears for 2.5 seconds:

```
EVIDENCE CAPTURED
Track ID: 5
```

### Async performance

Image saving, database writes, and log entries run in a background thread pool. The main camera loop is not blocked.

### Log file format

`evidence/evidence.log`:

```text
[08:45:22]
Track ID 5
Evidence Captured

Image:
track5_2026_06_18_08_45_22.jpg
----------------------------------------
```

---

## Configuration Reference

Edit `config.json` to tune the system without changing code.

### Camera & display

| Key | Default | Description |
|-----|---------|-------------|
| `camera_index` | 0 | Webcam device index |
| `capture_width` | 960 | Capture resolution width |
| `capture_height` | 540 | Capture resolution height |
| `window_name` | AI Security Camera... | OpenCV window title |

### YOLO model

| Key | Default | Description |
|-----|---------|-------------|
| `model_name` | yolo11n.pt | YOLO model file |
| `tracker_config` | bytetrack.yaml | Tracker configuration |
| `inference_width` | 640 | Inference resize width |
| `inference_height` | 360 | Inference resize height |
| `confidence_threshold` | 0.8 | Minimum person confidence |
| `frame_stride` | 2 | Process every Nth frame |

### Person filters

| Key | Default | Description |
|-----|---------|-------------|
| `min_box_width` | 40 | Minimum detection width |
| `min_box_height` | 80 | Minimum detection height |
| `min_box_area` | 3200 | Minimum bounding box area |
| `min_aspect_ratio` | 0.18 | Minimum width/height ratio |
| `max_aspect_ratio` | 1.10 | Maximum width/height ratio |

### Restricted zone

| Key | Default | Description |
|-----|---------|-------------|
| `zone_left` | 150 | Zone left X coordinate |
| `zone_top` | 110 | Zone top Y coordinate |
| `zone_right` | 490 | Zone right X coordinate |
| `zone_bottom` | 370 | Zone bottom Y coordinate |
| `overlap_threshold` | 0.5 | Intrusion overlap ratio (0–1) |

### Tracking

| Key | Default | Description |
|-----|---------|-------------|
| `cooldown_seconds` | 2.5 | UI cooldown after intrusion |
| `track_ttl_seconds` | 3.0 | Track ID time-to-live |

### Object awareness

| Key | Default | Description |
|-----|---------|-------------|
| `enable_object_detection` | true | Enable object detection |
| `object_confidence_threshold` | 0.45 | Minimum object confidence |
| `object_proximity_margin_ratio` | 0.30 | Person bbox expansion for association |
| `object_proximity_distance_ratio` | 0.55 | Max distance for object linking |

### Evidence capture

| Key | Default | Description |
|-----|---------|-------------|
| `enable_evidence_capture` | true | Enable automatic evidence saving |
| `evidence_dir` | evidence | Root evidence folder |
| `evidence_db_path` | evidence/events.db | SQLite database path |
| `evidence_log_path` | evidence/evidence.log | Log file path |
| `evidence_notification_seconds` | 2.5 | Banner display duration |

---

## Evidence Output

### View captured images

Navigate to:

```text
evidence/YYYY-MM-DD/
```

Open any `.jpg` file to review the annotated intrusion frame.

### Query the database

Using Python:

```python
from pathlib import Path
from security_cam.evidence.database import EventDatabase

db = EventDatabase(Path("evidence/events.db"))
for event in db.list_events(limit=20):
    print(event.track_id, event.timestamp, event.image_path, event.threat_level)
```

Using SQLite CLI:

```bash
sqlite3 evidence/events.db "SELECT * FROM events ORDER BY event_id DESC LIMIT 10;"
```

---

## SQLite Database

### Schema

```sql
CREATE TABLE events (
    event_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id    INTEGER NOT NULL,
    timestamp   TEXT NOT NULL,
    confidence  REAL NOT NULL,
    image_path  TEXT NOT NULL,
    threat_level TEXT NOT NULL
);
```

### Example row

| event_id | track_id | timestamp | confidence | image_path | threat_level |
|----------|----------|-----------|------------|------------|--------------|
| 1 | 5 | 2026-06-18 08:45:22 | 0.94 | evidence/2026-06-18/track5_...jpg | LOW |

---

## Performance Tuning

### If FPS is low

1. Increase `frame_stride` to `3` or `4`
2. Reduce `capture_width` / `capture_height` to `640` x `360`
3. Reduce `inference_width` / `inference_height`
4. Set `enable_object_detection` to `false` temporarily
5. Close other camera applications

### If false positives occur

1. Raise `confidence_threshold` to `0.85`
2. Increase `min_box_width`, `min_box_height`, `min_box_area`
3. Raise `overlap_threshold` to `0.6`

### If intrusions trigger too late

1. Lower `overlap_threshold` to `0.4`
2. Reduce `frame_stride` to `1`

### If objects are not detected

1. Lower `object_confidence_threshold` to `0.35`
2. Increase `object_proximity_margin_ratio` to `0.4`
3. Hold objects clearly near your body

---

## Troubleshooting

### Webcam does not open

- Close other apps using the camera (Zoom, Teams, etc.)
- Check Windows camera privacy settings
- Try changing `camera_index` to `1` in `config.json`
- On Windows, the app uses `cv2.CAP_DSHOW` for reliable access

### `ModuleNotFoundError: No module named 'ultralytics'`

- Activate the virtual environment: `.venv\Scripts\activate`
- Reinstall: `pip install -r requirements.txt`

### Model download fails

- Check internet connection
- Run the app again — Ultralytics retries automatically

### Zone is in the wrong position

- Edit `zone_left`, `zone_top`, `zone_right`, `zone_bottom` in `config.json`
- Coordinates are in pixels relative to capture resolution

### Same person triggers multiple intrusions

- Normally prevented per Track ID
- If tracker loses ID (occlusion/blur), it may assign a new ID
- Reduce `frame_stride` to improve tracking continuity

### Evidence folder not created

- Evidence folder is created on the **first intrusion event**
- Ensure `enable_evidence_capture` is `true`
- Walk into the restricted zone to trigger an intrusion

### Evidence images are black

- Camera may not have initialized — restart the app
- Check that capture resolution matches your webcam capability

---

## Future Roadmap

The architecture supports these planned features without major refactoring:

| Feature | Extension Point |
|---------|----------------|
| Telegram alerts | Hook after `EvidenceCaptureService._persist_capture()` |
| Email alerts | Same evidence event callback |
| Face recognition | Extend `DetectionView` + database schema |
| Vehicle detection | New object class in `objects/catalog.py` |
| License plate recognition | New renderer + association module |
| Multi-camera monitoring | One `SecurityMonitorApp` instance per camera |
| Weapon detection | Enable `FUTURE_OBJECT_SPECS` in catalog |
| Web dashboard | Read from SQLite `events` table via API |

### Reserved future object classes (not yet active)

- Knife, Gun, Crowbar, Hammer
- Helmet, Face Mask

These are registered in `security_cam/objects/catalog.py` with `enabled=False`.

---

## Quick Reference Card

| Action | Command / Key |
|--------|---------------|
| Start app | `python main.py` or `run.bat` |
| Quit | Press `q` |
| Edit settings | `config.json` |
| View evidence | `evidence/YYYY-MM-DD/` |
| View event log | `evidence/evidence.log` |
| Query database | `evidence/events.db` |

---

*AI Security Camera — camai*  
*Built with Python, OpenCV, and Ultralytics YOLO*
