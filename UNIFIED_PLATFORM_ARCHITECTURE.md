# Unified AI Video Intelligence Platform
## Architecture Design Document

---

## 📋 Executive Summary

This document defines the architecture for a **Unified AI Video Intelligence Platform** that processes long-form videos (up to 8 hours) through multiple independent AI analysis pipelines:

1. **Arabic Toxic Speech Detection** (Existing - Unchanged)
2. **Smoking Detection** (New - Computer Vision)

Both pipelines share infrastructure but operate independently, allowing parallel processing of the same video.

---

## 🏗️ High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    AI VIDEO INTELLIGENCE PLATFORM                                │
│                         (Unified Django Project)                                 │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────────┐    │
│  │                        PRESENTATION LAYER                                │    │
│  │  ┌───────────────────┐  ┌───────────────────┐  ┌───────────────────┐    │    │
│  │  │   Unified Home    │  │  Toxic Speech     │  │    Smoking        │    │    │
│  │  │    Dashboard      │  │   Dashboard       │  │   Dashboard       │    │    │
│  │  │  (Video Upload)   │  │  (Results View)   │  │  (Results View)   │    │    │
│  │  └───────────────────┘  └───────────────────┘  └───────────────────┘    │    │
│  └─────────────────────────────────────────────────────────────────────────┘    │
│                                      │                                           │
│                                      ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────┐    │
│  │                         CORE SERVICES LAYER                              │    │
│  │  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────────┐  │    │
│  │  │  Video Ingestion │  │   Job Manager   │  │    Results Manager     │  │    │
│  │  │    Service       │  │   (Celery)      │  │   (Unified Storage)    │  │    │
│  │  └─────────────────┘  └─────────────────┘  └─────────────────────────┘  │    │
│  └─────────────────────────────────────────────────────────────────────────┘    │
│                                      │                                           │
│                    ┌─────────────────┴─────────────────┐                        │
│                    ▼                                   ▼                        │
│  ┌──────────────────────────────┐  ┌──────────────────────────────────────┐    │
│  │   SCENARIO 1: TOXIC SPEECH   │  │    SCENARIO 2: SMOKING DETECTION     │    │
│  │        (EXISTING)            │  │           (NEW)                      │    │
│  │  ┌────────────────────────┐  │  │  ┌────────────────────────────────┐  │    │
│  │  │ app/audio_extractor.py │  │  │  │ smoking/video_sampler.py       │  │    │
│  │  │ app/transcriber.py     │  │  │  │ smoking/frame_extractor.py     │  │    │
│  │  │ app/offensive_detector │  │  │  │ smoking/smoking_detector.py    │  │    │
│  │  │ app/fuzzy_matcher.py   │  │  │  │ smoking/pipeline.py            │  │    │
│  │  │ app/pipeline.py        │  │  │  └────────────────────────────────┘  │    │
│  │  └────────────────────────┘  │  │                                      │    │
│  │                              │  │  Models:                             │    │
│  │  Models:                     │  │  - YOLO/CNN Smoking Detector         │    │
│  │  - Whisper ASR               │  │  - Person Detection (YOLO)           │    │
│  │  - CAMeL-Lab BERT            │  │  - Cigarette/Smoke Classification    │    │
│  │  - RapidFuzz                 │  │                                      │    │
│  └──────────────────────────────┘  └──────────────────────────────────────┘    │
│                    │                                   │                        │
│                    └─────────────────┬─────────────────┘                        │
│                                      ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────┐    │
│  │                         DATA LAYER                                       │    │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐  │    │
│  │  │   Videos    │  │    Jobs     │  │   Toxic     │  │    Smoking      │  │    │
│  │  │  (uploads/) │  │  (SQLite/   │  │  Results    │  │    Results      │  │    │
│  │  │             │  │  PostgreSQL)│  │  (JSON)     │  │    (JSON)       │  │    │
│  │  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────────┘  │    │
│  └─────────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
Toxic speech detection/                    # Renamed: ai_video_platform/
├── ai_platform/                           # NEW: Core platform app
│   ├── __init__.py
│   ├── models.py                          # Video, Job, AuditLog models
│   ├── services.py                        # Video ingestion, job dispatch
│   ├── tasks.py                           # Celery task dispatcher
│   └── utils.py                           # Shared utilities
│
├── app/                                   # EXISTING: Toxic detection (UNCHANGED)
│   ├── __init__.py
│   ├── audio_extractor.py                 # ✓ Unchanged
│   ├── transcriber.py                     # ✓ Unchanged
│   ├── offensive_detector.py              # ✓ Unchanged
│   ├── fuzzy_matcher.py                   # ✓ Unchanged
│   ├── vad_processor.py                   # ✓ Unchanged
│   └── pipeline.py                        # ✓ Unchanged
│
├── smoking/                               # NEW: Smoking detection module
│   ├── __init__.py
│   ├── models/                            # Pre-trained model weights
│   │   └── smoking_detector.pt
│   ├── video_sampler.py                   # Frame sampling for long videos
│   ├── frame_extractor.py                 # FFmpeg frame extraction
│   ├── person_detector.py                 # YOLO person detection
│   ├── smoking_detector.py                # Smoking classification model
│   ├── pipeline.py                        # Smoking detection pipeline
│   └── tasks.py                           # Celery tasks for smoking
│
├── web/                                   # MODIFIED: Django web app
│   ├── __init__.py
│   ├── settings.py                        # Updated for Celery + new apps
│   ├── urls.py                            # Updated routes
│   ├── views.py                           # Updated for unified platform
│   ├── templates/
│   │   ├── base.html                      # NEW: Shared base template
│   │   ├── index.html                     # MODIFIED: Unified upload page
│   │   ├── toxic_dashboard.html           # MODIFIED: Toxic results
│   │   └── smoking_dashboard.html         # NEW: Smoking results
│   └── static/
│       ├── css/
│       │   └── platform.css               # Shared styling
│       └── js/
│           └── platform.js                # Shared JavaScript
│
├── api/                                   # EXISTING: FastAPI (extended)
│   ├── __init__.py
│   └── main.py                            # Extended for smoking endpoint
│
├── outputs/                               # Results storage
│   ├── toxic/                             # Toxic detection results
│   └── smoking/                           # Smoking detection results
│
├── uploads/                               # Shared video uploads
├── manage.py
├── celery_app.py                          # NEW: Celery configuration
├── requirements.txt                       # Updated dependencies
└── README.md
```

---

## 🔄 Data Flow Architecture

### Video Processing Flow

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           VIDEO UPLOAD & PROCESSING FLOW                         │
└─────────────────────────────────────────────────────────────────────────────────┘

     USER UPLOADS VIDEO (up to 8 hours)
                │
                ▼
┌───────────────────────────────────┐
│     VIDEO INGESTION SERVICE       │
│  ─────────────────────────────── │
│  • Validate video format          │
│  • Generate unique video_id       │
│  • Store in uploads/              │
│  • Create VideoRecord in DB       │
│  • Extract metadata (duration,    │
│    resolution, codec)             │
└───────────────┬───────────────────┘
                │
                ▼
┌───────────────────────────────────┐
│       JOB DISPATCHER              │
│  ─────────────────────────────── │
│  • Create Job records for BOTH    │
│    pipelines                      │
│  • Dispatch to Celery workers     │
│  • Track job status               │
└───────────────┬───────────────────┘
                │
       ┌────────┴────────┐
       ▼                 ▼
┌─────────────────┐ ┌─────────────────┐
│  TOXIC SPEECH   │ │    SMOKING      │
│    PIPELINE     │ │   PIPELINE      │
│  (Celery Task)  │ │  (Celery Task)  │
│                 │ │                 │
│ 1. Extract      │ │ 1. Sample       │
│    Audio        │ │    Frames       │
│ 2. Transcribe   │ │ 2. Detect       │
│    (Whisper)    │ │    Persons      │
│ 3. Detect       │ │ 3. Classify     │
│    Offensive    │ │    Smoking      │
│ 4. Save Results │ │ 4. Save Results │
└────────┬────────┘ └────────┬────────┘
         │                   │
         ▼                   ▼
┌─────────────────┐ ┌─────────────────┐
│  outputs/toxic/ │ │outputs/smoking/ │
│  {video}_toxic  │ │ {video}_smoking │
│  _results.json  │ │ _results.json   │
└────────┬────────┘ └────────┬────────┘
         │                   │
         └─────────┬─────────┘
                   ▼
┌───────────────────────────────────┐
│        RESULTS AGGREGATOR         │
│  ─────────────────────────────── │
│  • Update Job status: COMPLETED   │
│  • Link results to VideoRecord    │
│  • Notify UI (WebSocket/Polling)  │
└───────────────────────────────────┘
                │
       ┌────────┴────────┐
       ▼                 ▼
┌─────────────────┐ ┌─────────────────┐
│ TOXIC DASHBOARD │ │SMOKING DASHBOARD│
│ View toxic      │ │ View smoking    │
│ detections with │ │ detections with │
│ timestamps      │ │ timestamps      │
└─────────────────┘ └─────────────────┘
```

---

## 🤖 Smoking Detection Pipeline Design

### Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                      SMOKING DETECTION PIPELINE                                  │
│                        (smoking/pipeline.py)                                     │
└─────────────────────────────────────────────────────────────────────────────────┘

INPUT: Video file (up to 8 hours)
                │
                ▼
┌───────────────────────────────────────────────────────────────┐
│ STEP 1: INTELLIGENT FRAME SAMPLING                            │
│ ─────────────────────────────────────────────────────────────│
│ For 8-hour videos, processing every frame is impractical.    │
│                                                               │
│ Strategy: Adaptive sampling                                   │
│   • Sample 1 frame per second (3600 frames/hour)              │
│   • For 8 hours = ~28,800 frames                              │
│   • Process in batches of 32 frames                           │
│                                                               │
│ Output: List of (timestamp, frame_path) tuples                │
└───────────────────────────────────────────────────────────────┘
                │
                ▼
┌───────────────────────────────────────────────────────────────┐
│ STEP 2: PERSON DETECTION (Pre-filter)                         │
│ ─────────────────────────────────────────────────────────────│
│ Model: YOLOv8-nano (fast, lightweight)                        │
│                                                               │
│ Purpose: Only process frames containing people                │
│   • Reduces computation by ~60-80%                            │
│   • Extracts person bounding boxes                            │
│                                                               │
│ Output: Frames with detected persons + bounding boxes         │
└───────────────────────────────────────────────────────────────┘
                │
                ▼
┌───────────────────────────────────────────────────────────────┐
│ STEP 3: SMOKING CLASSIFICATION                                │
│ ─────────────────────────────────────────────────────────────│
│ Model: Based on AarnoStormborn/Smoking-Detection              │
│        (CNN classifier or YOLO fine-tuned)                    │
│                                                               │
│ Input: Cropped person regions from Step 2                     │
│                                                               │
│ Classification:                                               │
│   • SMOKING (confidence 0-1)                                  │
│   • NOT_SMOKING (confidence 0-1)                              │
│                                                               │
│ Features detected:                                            │
│   • Cigarette in hand                                         │
│   • Cigarette near mouth                                      │
│   • Smoke presence                                            │
│   • Smoking pose/gesture                                      │
│                                                               │
│ Output: Per-person smoking classification with confidence     │
└───────────────────────────────────────────────────────────────┘
                │
                ▼
┌───────────────────────────────────────────────────────────────┐
│ STEP 4: TEMPORAL AGGREGATION                                  │
│ ─────────────────────────────────────────────────────────────│
│ Purpose: Group consecutive smoking detections into events     │
│                                                               │
│ Logic:                                                        │
│   • If smoking detected in consecutive frames (within 5s),    │
│     group as single "smoking event"                           │
│   • Calculate event duration                                  │
│   • Compute average confidence for event                      │
│                                                               │
│ Output: Smoking events with start/end timestamps              │
└───────────────────────────────────────────────────────────────┘
                │
                ▼
┌───────────────────────────────────────────────────────────────┐
│ STEP 5: RESULTS GENERATION                                    │
│ ─────────────────────────────────────────────────────────────│
│ JSON Output Structure:                                        │
│ {                                                             │
│   "video": "filename.mp4",                                    │
│   "processed_at": "2024-12-31T10:30:00",                      │
│   "pipeline": "smoking_detection",                            │
│   "version": "1.0",                                           │
│   "total_frames_analyzed": 28800,                             │
│   "frames_with_persons": 15000,                               │
│   "smoking_events_count": 5,                                  │
│   "total_smoking_duration_seconds": 180,                      │
│   "events": [                                                 │
│     {                                                         │
│       "event_id": 1,                                          │
│       "start": "00:15:30",                                    │
│       "end": "00:16:45",                                      │
│       "start_seconds": 930,                                   │
│       "end_seconds": 1005,                                    │
│       "duration_seconds": 75,                                 │
│       "confidence": 0.89,                                     │
│       "severity": "high",                                     │
│       "thumbnail": "event_1_thumb.jpg",                       │
│       "persons_detected": 1                                   │
│     }                                                         │
│   ]                                                           │
│ }                                                             │
└───────────────────────────────────────────────────────────────┘
```

### Smoking Detection Model Integration

Based on [AarnoStormborn/Smoking-Detection](https://github.com/AarnoStormborn/Smoking-Detection):

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    SMOKING DETECTION MODEL ARCHITECTURE                          │
└─────────────────────────────────────────────────────────────────────────────────┘

Option A: YOLO-based Detection (Recommended for production)
─────────────────────────────────────────────────────────────
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Input Frame   │ ──▶ │   YOLOv8-nano   │ ──▶ │ Detected Objects│
│   (640x640)     │     │  (Person Det.)  │     │ - Person boxes  │
└─────────────────┘     └─────────────────┘     └────────┬────────┘
                                                         │
                                                         ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Smoking       │ ◀── │ Smoking YOLO    │ ◀── │ Cropped Person  │
│   Detections    │     │ (Fine-tuned)    │     │   Regions       │
│ - cigarette     │     │ Classes:        │     │                 │
│ - smoke         │     │ - cigarette     │     │                 │
│ - smoking_pose  │     │ - smoke         │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘

Option B: CNN Classification (Simpler, from original repo)
─────────────────────────────────────────────────────────────
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Input Frame   │ ──▶ │   YOLOv8        │ ──▶ │ Person Crops    │
│                 │     │  (Person Det.)  │     │                 │
└─────────────────┘     └─────────────────┘     └────────┬────────┘
                                                         │
                                                         ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Classification│ ◀── │ ResNet/VGG CNN  │ ◀── │ Resized Crop    │
│   - SMOKING     │     │ (Binary Class.) │     │  (224x224)      │
│   - NOT_SMOKING │     │ Pre-trained on  │     │                 │
│   + Confidence  │     │ smoking dataset │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

---

## 🗄️ Database Schema

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           DATABASE SCHEMA                                        │
└─────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│              VIDEO                       │
├─────────────────────────────────────────┤
│ id              UUID (PK)               │
│ filename        VARCHAR(255)            │
│ original_name   VARCHAR(255)            │
│ file_path       VARCHAR(500)            │
│ file_size       BIGINT                  │
│ duration        FLOAT (seconds)         │
│ resolution      VARCHAR(20)             │
│ uploaded_at     TIMESTAMP               │
│ status          ENUM(pending,processing,│
│                      completed,failed)  │
└─────────────────────────────────────────┘
                    │
                    │ 1:N
                    ▼
┌─────────────────────────────────────────┐
│           ANALYSIS_JOB                   │
├─────────────────────────────────────────┤
│ id              UUID (PK)               │
│ video_id        UUID (FK)               │
│ pipeline_type   ENUM(toxic, smoking)    │
│ status          ENUM(queued,processing, │
│                      completed,failed)  │
│ progress        INT (0-100)             │
│ started_at      TIMESTAMP               │
│ completed_at    TIMESTAMP               │
│ error_message   TEXT                    │
│ result_path     VARCHAR(500)            │
│ created_at      TIMESTAMP               │
└─────────────────────────────────────────┘
                    │
                    │ 1:N
                    ▼
┌─────────────────────────────────────────┐
│           DETECTION_RESULT               │
├─────────────────────────────────────────┤
│ id              UUID (PK)               │
│ job_id          UUID (FK)               │
│ pipeline_type   ENUM(toxic, smoking)    │
│ start_time      FLOAT (seconds)         │
│ end_time        FLOAT (seconds)         │
│ label           VARCHAR(50)             │
│ confidence      FLOAT                   │
│ severity        ENUM(low,medium,high)   │
│ metadata        JSON                    │
│ created_at      TIMESTAMP               │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│            AUDIT_LOG                     │
├─────────────────────────────────────────┤
│ id              UUID (PK)               │
│ video_id        UUID (FK, nullable)     │
│ job_id          UUID (FK, nullable)     │
│ action          VARCHAR(100)            │
│ details         JSON                    │
│ ip_address      VARCHAR(45)             │
│ user_agent      VARCHAR(500)            │
│ created_at      TIMESTAMP               │
└─────────────────────────────────────────┘
```

---

## 🎨 Dashboard Design

### Unified Navigation Structure

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                     AI VIDEO INTELLIGENCE PLATFORM                               │
├─────────────────────────────────────────────────────────────────────────────────┤
│  [🏠 Home]  [📊 Toxic Speech]  [🚬 Smoking Detection]  [📁 All Videos]  [⚙️]    │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### Home Dashboard (Unified Upload)

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                     AI VIDEO INTELLIGENCE PLATFORM                               │
│                   Analyze videos with multiple AI models                         │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│   ┌─────────────────────────────────────────────────────────────────────────┐   │
│   │                                                                          │   │
│   │                    📹 DRAG & DROP VIDEO HERE                             │   │
│   │                                                                          │   │
│   │                  or click to browse (MP4, AVI, MOV)                      │   │
│   │                      Max size: 10GB | Max duration: 8h                   │   │
│   │                                                                          │   │
│   └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                  │
│   ┌─────────────────────────────────────────────────────────────────────────┐   │
│   │  SELECT ANALYSIS PIPELINES:                                              │   │
│   │                                                                          │   │
│   │  [✓] 🗣️ Arabic Toxic Speech Detection                                   │   │
│   │      Detects offensive language in Arabic audio                          │   │
│   │                                                                          │   │
│   │  [✓] 🚬 Smoking Detection                                                │   │
│   │      Detects smoking behavior in video frames                            │   │
│   │                                                                          │   │
│   └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                  │
│                        [🚀 START ANALYSIS]                                       │
│                                                                                  │
├─────────────────────────────────────────────────────────────────────────────────┤
│  RECENT ANALYSES                                                                 │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │ video_001.mp4 │ ██████████ 100% │ Toxic: 3 │ Smoking: 2 │ ✓ Completed   │   │
│  │ video_002.mp4 │ ██████░░░░  60% │ Processing...                         │   │
│  │ video_003.mp4 │ ██░░░░░░░░  20% │ Processing...                         │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### Toxic Speech Dashboard (Preserved Design)

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│  🗣️ ARABIC TOXIC SPEECH DETECTION                        [📥 Export] [🔄 Refresh]│
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│  VIDEO: sample_video.mp4                    PROCESSED: 2024-12-31 10:30:00      │
│  DURATION: 02:45:30                         STATUS: ✓ Completed                  │
│                                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  SUMMARY                                                                  │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │   │
│  │  │    Total     │  │  Offensive   │  │    High      │  │   Medium     │  │   │
│  │  │   Segments   │  │   Segments   │  │  Severity    │  │  Severity    │  │   │
│  │  │     156      │  │      12      │  │      3       │  │      9       │  │   │
│  │  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘  │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  DETECTIONS TIMELINE                                                      │   │
│  │  ═══════════════════════════════════════════════════════════════════════ │   │
│  │  0:00    0:30    1:00    1:30    2:00    2:30                            │   │
│  │  ─────────█────────█──█────────────────────█────                         │   │
│  │          ▲        ▲  ▲                    ▲                               │   │
│  │          │        │  │                    │                               │   │
│  │  ════════════════════════════════════════════════════════════════════════│   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  DETECTION DETAILS                                                        │   │
│  │  ───────────────────────────────────────────────────────────────────────│   │
│  │  #1 │ 00:15.20 - 00:17.80 │ يا حمار │ HIGH │ 96% │ [حمار]               │   │
│  │  #2 │ 00:45.10 - 00:47.30 │ غبي     │ MED  │ 85% │ [غبي]                │   │
│  │  #3 │ 01:02.50 - 01:05.20 │ كلب     │ HIGH │ 92% │ [كلب]                │   │
│  │  ...                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### Smoking Detection Dashboard (New - Same Design Language)

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│  🚬 SMOKING DETECTION                                    [📥 Export] [🔄 Refresh]│
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│  VIDEO: sample_video.mp4                    PROCESSED: 2024-12-31 10:30:00      │
│  DURATION: 02:45:30                         STATUS: ✓ Completed                  │
│                                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  SUMMARY                                                                  │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │   │
│  │  │   Frames     │  │   Smoking    │  │   Total      │  │   Avg        │  │   │
│  │  │   Analyzed   │  │    Events    │  │  Duration    │  │ Confidence   │  │   │
│  │  │   28,800     │  │      5       │  │   3m 45s     │  │    87%       │  │   │
│  │  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘  │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  DETECTIONS TIMELINE                                                      │   │
│  │  ═══════════════════════════════════════════════════════════════════════ │   │
│  │  0:00    0:30    1:00    1:30    2:00    2:30                            │   │
│  │  ────────███─────────────███████────────────███──                        │   │
│  │          ▲               ▲                  ▲                             │   │
│  │          │               │                  │                             │   │
│  │  ════════════════════════════════════════════════════════════════════════│   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  DETECTION DETAILS                                                        │   │
│  │  ───────────────────────────────────────────────────────────────────────│   │
│  │  #1 │ 00:15:30 - 00:16:45 │ 75s  │ HIGH │ 89% │ 🖼️ [View Frame]         │   │
│  │  #2 │ 00:45:10 - 00:48:30 │ 200s │ HIGH │ 94% │ 🖼️ [View Frame]         │   │
│  │  #3 │ 01:22:00 - 01:23:15 │ 75s  │ MED  │ 78% │ 🖼️ [View Frame]         │   │
│  │  ...                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## ⚙️ Technical Specifications

### Performance Requirements for 8-Hour Videos

| Metric | Toxic Speech | Smoking Detection |
|--------|--------------|-------------------|
| **Processing Time** | ~60-90 min | ~120-180 min |
| **Memory Usage** | ~4-6 GB | ~6-8 GB |
| **GPU VRAM** | ~5 GB (Whisper) | ~4 GB (YOLO) |
| **Storage (temp)** | ~2 GB audio | ~10 GB frames |
| **Output Size** | ~1-5 MB JSON | ~1-10 MB JSON |

### Scalability Design

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        SCALABILITY ARCHITECTURE                                  │
└─────────────────────────────────────────────────────────────────────────────────┘

                    ┌─────────────────────────────┐
                    │      DJANGO WEB APP         │
                    │    (Stateless, scalable)    │
                    └─────────────┬───────────────┘
                                  │
                    ┌─────────────▼───────────────┐
                    │        REDIS BROKER         │
                    │    (Message queue)          │
                    └─────────────┬───────────────┘
                                  │
          ┌───────────────────────┼───────────────────────┐
          │                       │                       │
          ▼                       ▼                       ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│ CELERY WORKER 1 │     │ CELERY WORKER 2 │     │ CELERY WORKER N │
│ (Toxic Pipeline)│     │(Smoking Pipeline)│     │   (Any task)    │
│     GPU 1       │     │     GPU 2       │     │     GPU N       │
└─────────────────┘     └─────────────────┘     └─────────────────┘
          │                       │                       │
          └───────────────────────┼───────────────────────┘
                                  │
                    ┌─────────────▼───────────────┐
                    │    SHARED FILE STORAGE      │
                    │  (uploads/, outputs/)       │
                    │  NFS / S3 / Azure Blob      │
                    └─────────────────────────────┘
```

---

## 📋 Implementation Plan

### Phase 1: Core Infrastructure (Week 1)
- [ ] Set up Celery with Redis broker
- [ ] Create `ai_platform` app with shared models
- [ ] Implement video ingestion service
- [ ] Create job dispatcher and tracking

### Phase 2: Smoking Detection Pipeline (Week 2-3)
- [ ] Implement frame sampling for long videos
- [ ] Integrate YOLOv8 for person detection
- [ ] Adapt/integrate AarnoStormborn smoking model
- [ ] Implement temporal aggregation
- [ ] Create smoking results JSON format

### Phase 3: Unified UI (Week 4)
- [ ] Create shared base template
- [ ] Redesign home page for unified upload
- [ ] Create smoking detection dashboard
- [ ] Update toxic dashboard (minimal changes)
- [ ] Implement real-time progress tracking

### Phase 4: Integration & Testing (Week 5)
- [ ] End-to-end testing with 8-hour videos
- [ ] Performance optimization
- [ ] Error handling and retry logic
- [ ] Audit logging implementation

### Phase 5: Production Readiness (Week 6)
- [ ] Docker containerization
- [ ] Documentation
- [ ] Monitoring and alerting
- [ ] Load testing

---

## 📦 Dependencies (requirements.txt additions)

```txt
# Existing dependencies preserved...

# Celery for background tasks
celery>=5.3.0
redis>=5.0.0

# Computer Vision for Smoking Detection
ultralytics>=8.0.0           # YOLOv8
opencv-python>=4.8.0
Pillow>=10.0.0

# Database
psycopg2-binary>=2.9.0       # PostgreSQL (optional)

# Progress tracking
channels>=4.0.0              # WebSocket support
channels-redis>=4.1.0
```

---

## 🔐 Security & Audit

### Audit Trail
- All video uploads logged with IP, timestamp, user-agent
- All job status changes logged
- All result access logged
- Retention policy: 90 days

### Data Security
- Videos encrypted at rest (optional)
- Results accessible only via authenticated API
- Temporary files auto-deleted after processing

---

*Document Version: 1.0*
*Created: January 4, 2026*
*Author: AI Systems Architect*

