# Face Recognition Setup & Testing

## Install

`face_recognition` depends on `dlib`. On Windows you may need:

```bash
pip install cmake
pip install dlib
pip install face_recognition
```

Or install everything from requirements:

```bash
pip install -r requirements.txt
```

---

## Enroll Employees

```bash
python enroll.py
```

Example session:

```text
Enter Name: Aditya
Enter Department: Engineering
Enter Employee ID (leave blank for auto): E001
Blacklist this person? (y/N): n

Look at the camera. Press SPACE to capture a face sample.
Press q when finished.
```

Capture **3 samples** per person for best accuracy.

Repeat for Rahul, Security Guard, etc.

### Blacklist someone

During enrollment, answer `y` to **Blacklist this person?**

Blacklisted persons trigger **CRITICAL** alerts if they enter the restricted zone.

---

## Face Database Structure

```text
face_db/
└── faces.db
```

### Tables

**employees**

| Column | Example |
|--------|---------|
| employee_id | E001 |
| name | Aditya |
| department | Engineering |
| access_level | EMPLOYEE or BLACKLISTED |

**face_embeddings**

| Column | Description |
|--------|-------------|
| employee_id | Links to employee |
| embedding_json | 128-d face vector |

---

## Run Monitoring

```bash
python main.py
```

---

## Expected Behavior

| Person Type | In Restricted Zone | Alert | Evidence | Telegram |
|-------------|-------------------|-------|----------|----------|
| Known Employee | Yes | No | No | No |
| Unknown | Yes | Yes | Yes | Yes |
| Blacklisted | Yes | Critical | Yes | Yes (critical) |

### UI Labels

Known employee:

```text
ID:26 | 94%
Aditya | 97%
```

Unknown:

```text
ID:26 | 88%
UNKNOWN | 82%
```

---

## Verify Database

**Access logs (employees):**

```bash
sqlite3 evidence/events.db "SELECT * FROM access_logs ORDER BY log_id DESC LIMIT 10;"
```

**Intrusion events (unknown/blacklisted):**

```bash
sqlite3 evidence/events.db "SELECT track_id, person_name, recognition_confidence, event_type FROM events ORDER BY event_id DESC LIMIT 10;"
```

---

## Performance Tuning

| Setting | Default | Effect |
|---------|---------|--------|
| `face_recognition_interval` | 4 | Run face recognition every N processed frames |
| `face_match_threshold` | 0.55 | Lower = stricter matching |
| `frame_stride` | 2 | YOLO inference skip |

Recognition results are **cached per Track ID** for 8 seconds.

---

## Troubleshooting

### `face_recognition is not installed`

```bash
pip install face_recognition
```

### No face detected during enrollment

- Face the camera directly
- Improve lighting
- Move closer to the webcam

### Employee shown as UNKNOWN

- Re-enroll with more samples
- Lower `face_match_threshold` to `0.60` in `config.json`
- Ensure face is visible in the upper body region

### False matches

- Raise `face_match_threshold` to `0.50`
- Capture more diverse enrollment samples
