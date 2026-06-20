# Aegis AI Surveillance System

Aegis is an advanced, real-time AI security camera and surveillance system. It features high-speed person and object tracking, robust multi-angle facial recognition, automated threat assessment, and voice synthesis alerts. It integrates Google's Gemini Vision API for intelligent scene analysis of intrusions.

## Features

- **Zero-Latency Camera Capture**: Uses a dedicated background thread to eliminate video buffer lag.
- **YOLOv8 Object Detection**: Tracks people, vehicles, backpacks, etc., across frames.
- **Multi-Angle Face Recognition**: Biometric enrollment captures 10 variations (lighting, angles, glasses) per person for highly reliable `STABLE` matching.
- **Temporal Averaging Identity Cache**: Requires 3-out-of-4 consecutive confirmations to lock a person's identity and prevent flickering.
- **Gemini Intelligence Layer**: Automatically dispatches frames to Google Gemini for scene understanding if an unauthorized person enters a restricted zone.
- **Background Database Logging**: Asynchronously logs all authorized accesses to an SQLite database (`security_logs.db`).
- **Interactive Diagnostic HUD**: On-screen display showing End-to-End latency, Inference Time, and Recognition status.
- **Voice Assistant Integration**: Speaks out warnings and instructions naturally using Microsoft SAPI5.

---

## 🛠️ Installation

### 1. Requirements

- Python 3.10 or 3.11 recommended.
- A functional webcam.
- (Optional but Recommended) NVIDIA GPU for CUDA acceleration of YOLO and Face Recognition.

### 2. Clone the Repository

```bash
git clone https://github.com/rahulprajapati23/aegis-ai-surveillance.git
cd aegis-ai-surveillance
```

### 3. Install Dependencies

Create a virtual environment and install the required packages.

```bash
python -m venv .venv

# On Windows
.venv\Scripts\activate
# On Linux/Mac
source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Setup API Keys

Create a `.env` file in the root directory and add your Google Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

---

## 🚀 How to Run

There are two main scripts you will use:

### Step 1: Enroll Authorized Personnel

Before running the main surveillance camera, you should enroll authorized employees into the database. This script uses voice guidance to capture 10 distinct facial angles.

```bash
python enroll.py
```
Follow the voice prompts. The system will ask you to face front, turn right, turn left, change lighting, and put on glasses to build a robust biometric profile.

### Step 2: Start the Surveillance System

Once your faces are enrolled, start the main security app:

```bash
python main.py
```

### Controls while running `main.py`:
- `Q` or `ESC` - Quit the application
- The application runs entirely automatically. When an unauthorized person enters the restricted zone, the system will flag them, analyze the scene via Gemini, and speak an alert. 
- Authorized personnel (recognized via Face ID) are granted a green bypass and do not trigger alarms.

---

## 📂 Project Structure

- `main.py` - Entry point for the surveillance camera.
- `enroll.py` - Entry point for the biometric enrollment terminal.
- `security_cam/app.py` - Core multi-threaded pipeline logic.
- `security_cam/identity/` - Face recognition, embeddings generation, and SQLite database handling.
- `security_cam/intelligence/` - Google Gemini integration and event dispatching.
- `security_cam/camera.py` - Zero-latency Threaded Camera class.
- `security_cam/voice/` - Background Text-to-Speech (TTS) worker.
