# CLAUDE.md - AI Video Intelligence Platform

> This file provides Claude (Opus) with full context about the project so it can assist effectively.

## Project Overview

This is an **AI Video Intelligence Platform** that analyzes videos for two types of violations:

1. **Arabic Toxic Speech Detection** - Detects offensive/toxic language in Arabic audio using speech-to-text + hybrid NLP classification
2. **Smoking Detection** - Detects smoking behavior in video frames using computer vision (YOLO)

Both pipelines can run independently or in parallel on the same video. The platform is themed with **ZATCA dark UI** (Saudi authority branding) and supports full Arabic RTL layout.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Web Framework | Django 4.2+ |
| REST API | FastAPI 0.108+ / Uvicorn 0.25+ |
| Task Queue | Celery 5.3+ with Redis broker |
| Database | SQLite (dev) / PostgreSQL (prod) |
| Speech-to-Text | OpenAI Whisper (base/medium/large) |
| Offensive NLP | CAMeL-Lab BERT Arabic (transformers) |
| Object Detection | YOLOv8-nano (person), YOLOv11-medium (smoking) |
| Fuzzy Matching | RapidFuzz 3.5+ |
| VAD | Silero VAD 4.0+ |
| Video/Audio | FFmpeg, OpenCV, Pillow |
| Frontend | HTML5/CSS3/JS with AJAX polling, RTL support |

---

## Directory Structure

```
Project Root/
├── app/                        # Toxic Speech Detection Pipeline
│   ├── pipeline.py             # Orchestrator - runs the full toxic pipeline
│   ├── audio_extractor.py      # FFmpeg audio extraction (16kHz mono WAV)
│   ├── transcriber.py          # Whisper transcription (Arabic, anti-hallucination)
│   ├── offensive_detector.py   # Hybrid detection: ML + exact + fuzzy + phonetic
│   ├── fuzzy_matcher.py        # 200+ Gulf/Saudi offensive word lexicon
│   └── vad_processor.py        # Silero Voice Activity Detection
│
├── smoking/                    # Smoking Detection Pipeline
│   ├── pipeline.py             # Orchestrator - frame sampling + detection + aggregation
│   ├── frame_extractor.py      # FFmpeg frame extraction at configurable FPS
│   └── smoking_detector.py     # YOLOv8 person filter + YOLOv11 smoking classifier
│
├── ai_platform/                # Platform Core (Django app)
│   ├── models.py               # Video, AnalysisJob, DetectionResult (UUID PKs)
│   ├── services.py             # VideoIngestionService, job dispatch
│   └── tasks.py                # Celery task definitions
│
├── web/                        # Django Web Interface
│   ├── views.py                # Upload, dashboards, API endpoints
│   ├── urls.py                 # URL routing
│   ├── settings.py             # Django config (WHISPER_MODEL, thresholds, etc.)
│   └── templates/
│       ├── index.html          # Upload page (ZATCA dark theme)
│       ├── toxic_dashboard.html
│       ├── smoking_dashboard.html
│       └── base.html
│
├── api/                        # FastAPI REST API (alternative to Django)
│   └── main.py                 # /analyze/video, /status/{id}, /analyze/text, /health
│
├── models/                     # Pre-trained ML model weights
│   ├── best.pt                 # YOLOv11 smoking detector (85.62% precision)
│   ├── yolov8n.pt              # YOLOv8 nano person detector
│   └── vosk-model-ar-mgb2-0.4/ # Backup Arabic ASR (unused)
│
├── outputs/                    # Results storage
│   ├── toxic/                  # Toxic detection JSON results + extracted audio
│   └── smoking/                # Smoking JSON results + thumbnails/
│
├── uploads/                    # Temporary video uploads (cleaned up)
├── celery_app.py               # Celery configuration & task routing
├── manage.py                   # Django management CLI
├── run_detection.py            # CLI interface for toxic detection
├── requirements.txt            # Original dependencies
└── requirements_unified.txt    # Unified platform dependencies
```

---

## Pipeline Details

### Toxic Speech Detection Pipeline (`app/`)

**Flow:** Video → Audio Extraction → Whisper Transcription → Hybrid Offensive Detection → JSON Results

1. **Audio Extraction** (`audio_extractor.py`): FFmpeg extracts audio as 16kHz mono WAV with highpass/lowpass filters, dynamic normalization, and silence removal. Supports MP4, AVI, MOV, MKV, WebM.

2. **Transcription** (`transcriber.py`): OpenAI Whisper with forced Arabic language. Uses temperature 0.0 for deterministic output. Includes anti-hallucination detection that filters repeated/stuck segments. Initial prompt contains Saudi/Gulf dialect context.

3. **Offensive Detection** (`offensive_detector.py`): A **hybrid** approach using 4 methods (any match = OFFENSIVE):
   - **ML Model**: CAMeL-Lab BERT Arabic (threshold 0.6)
   - **Exact Match**: Direct keyword lookup
   - **Fuzzy Match**: RapidFuzz with 85%+ threshold
   - **Phonetic Match**: Sound-alike compensation for transcription errors
   - Confidence: `max(scores) + bonuses` for multiple matches
   - Severity: HIGH (>=0.85), MEDIUM (>=0.65), LOW

4. **Fuzzy Matcher** (`fuzzy_matcher.py`): Contains 200+ Gulf/Saudi Arabic offensive word variants across categories (animals, insults, profanity, commands, curses). Applies Arabic text normalization (diacritics, Alef/Taa/Yaa standardization) and n-gram extraction.

### Smoking Detection Pipeline (`smoking/`)

**Flow:** Video → Frame Extraction → Person Detection → Smoking Classification → Temporal Aggregation → JSON Results

1. **Frame Extraction** (`frame_extractor.py`): FFmpeg samples frames at configurable FPS (default 1 fps). Processes in batches of 32.

2. **Person Detection** (`smoking_detector.py`): YOLOv8-nano pre-filters frames - only frames with detected persons proceed to classification. Reduces computation by 60-80%.

3. **Smoking Classification**: YOLOv11-Medium model (Enos-123/smoking-detection, 85.62% precision, 76.92% recall, 82.90% mAP@0.5). Detects cigarette in hand, near mouth, smoke presence, smoking pose.

4. **Temporal Aggregation**: Groups consecutive detections into events (5s gap threshold). Computes average confidence per event.

---

## Database Models (`ai_platform/models.py`)

- **Video**: UUID PK, filename, file_path, file_size, duration, resolution, fps, codec, status, process_toxic/process_smoking flags
- **AnalysisJob**: UUID PK, FK to Video, pipeline_type (toxic/smoking), status (queued/processing/completed/failed/cancelled), progress (0-100%), result_path, celery_task_id
- **DetectionResult**: UUID PK, FK to AnalysisJob, start_time/end_time (float seconds), label, confidence, severity, content_text (toxic transcript), thumbnail_path (smoking frame), metadata (JSON)

---

## Web Routes (`web/urls.py`)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Upload page |
| GET | `/toxic/<video_id>/` | Toxic results dashboard |
| GET | `/smoking/<video_id>/` | Smoking results dashboard |
| POST | `/api/analyze/` | Upload & start analysis |
| GET | `/api/status/<task_id>/` | Poll processing status |
| GET | `/api/results/toxic/<task_id>/` | Get toxic detection results |
| GET | `/api/results/smoking/<task_id>/` | Get smoking detection results |

---

## FastAPI Endpoints (`api/main.py`)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | API info |
| POST | `/analyze/video` | Upload video for analysis |
| GET | `/status/{task_id}` | Check task status |
| POST | `/analyze/text` | Analyze text directly |
| GET | `/health` | Health check |

---

## Celery Configuration (`celery_app.py`)

- **Broker/Backend**: Redis at `localhost:6379/0`
- **Queues**: `toxic`, `smoking`, `maintenance`
- **Worker Concurrency**: 2 (GPU memory limited)
- **Task Time Limits**: 10h soft / 12h hard
- **Result Expiry**: 7 days
- **Periodic Task**: Daily cleanup (files older than 7 days)

Task routing:
- `ai_platform.tasks.process_toxic_pipeline` → `toxic` queue
- `ai_platform.tasks.process_smoking_pipeline` → `smoking` queue
- `ai_platform.tasks.cleanup_old_files` → `maintenance` queue

---

## Environment Variables

```bash
WHISPER_MODEL=large                     # tiny/base/small/medium/large
TOXIC_CONFIDENCE_THRESHOLD=0.5
TOXIC_FUZZY_THRESHOLD=0.85
SMOKING_SAMPLE_RATE=1.0                 # Frames per second
SMOKING_CONFIDENCE_THRESHOLD=0.5
SMOKING_PERSON_MODEL=yolov8n.pt
SMOKING_CLASSIFIER_MODEL=models/best.pt
CELERY_BROKER_URL=redis://localhost:6379/0
CELERY_RESULT_BACKEND=redis://localhost:6379/0
DB_ENGINE=django.db.backends.postgresql  # Production
DB_NAME=ai_platform
DB_USER=postgres
DB_PASSWORD=secret
DB_HOST=localhost
DB_PORT=5432
```

---

## Running the Project

### Development (Simple)
```bash
pip install -r requirements_unified.txt
python manage.py migrate
python manage.py runserver
# Django serves on http://localhost:8000
```

### Production (Celery + Redis)
```bash
# Terminal 1: Redis
docker run -d -p 6379:6379 redis:alpine

# Terminal 2: Toxic worker
celery -A celery_app worker -Q toxic -l INFO

# Terminal 3: Smoking worker
celery -A celery_app worker -Q smoking -l INFO

# Terminal 4: Django
python manage.py runserver

# Optional: Periodic tasks
celery -A celery_app beat -l INFO
```

### CLI (Toxic only)
```bash
python run_detection.py video.mp4 --model medium --threshold 0.5 --output-dir outputs --all-segments
```

### FastAPI (Alternative)
```bash
uvicorn api.main:app --reload --port 8000
```

---

## Output Format (Toxic Detection)

```json
{
  "video": "filename.mp4",
  "processed_at": "2024-12-31T10:30:00",
  "total_segments": 15,
  "offensive_count": 3,
  "results": [
    {
      "start": "00:01.20",
      "end": "00:03.80",
      "text": "transcribed text",
      "label": "OFFENSIVE",
      "confidence": 0.96,
      "severity": "high",
      "matched_words": ["word"],
      "detection_methods": ["exact_match"]
    }
  ]
}
```

---

## Performance Benchmarks

| Stage | Time per minute of video |
|-------|-------------------------|
| Audio Extraction | 2-3s |
| Whisper (base) | 4-6s |
| Whisper (large) | 60-90s |
| Offensive Detection | 0.5-1s |

For an **8-hour video**:
- Toxic pipeline (base model): ~56-80 min, 4-6GB RAM
- Toxic pipeline (large model): ~4-8 hours, 10+ GB RAM
- Smoking pipeline (1fps): ~2-3 hours, 6-8GB RAM
- Both parallel: ~3-4 hours, 12-16GB RAM

Accuracy:
- Toxic Detection: ~88% overall (85% precision, 82% recall)
- Whisper Arabic WER: 4-12% depending on model size
- Smoking Detection: 82.90% mAP@0.5

---

## Key Design Decisions

1. **Hybrid offensive detection** - ML alone misses dialectal slang; keyword/fuzzy/phonetic matching catches what BERT misses. Any method triggering = OFFENSIVE (high recall priority).
2. **Anti-hallucination in Whisper** - Whisper sometimes loops on silence. The transcriber detects repeated segments and filters them out.
3. **Person pre-filter for smoking** - Running YOLO smoking detection on every frame is wasteful. YOLOv8-nano first checks if a person exists, reducing computation 60-80%.
4. **Temporal aggregation** - Individual frame detections are noisy. Grouping consecutive smoking detections into events (5s gap) produces cleaner results.
5. **Arabic text normalization** - Gulf Arabic has many spelling variants. Normalizing Alef/Taa/Yaa forms and removing diacritics before matching improves recall.
6. **ZATCA theming** - The UI follows Saudi ZATCA authority branding (dark theme, cyan/teal/green palette) for institutional use.

---

## Supported Video Formats

MP4, AVI, MOV, MKV, WebM (max 500MB upload via web)

## Dependencies

Heavy: PyTorch, Transformers (HuggingFace), OpenAI Whisper, Ultralytics (YOLO), OpenCV, Django, Celery, Redis
Light: RapidFuzz, Silero VAD, CamelTools, ffmpeg-python, Pillow, FastAPI, Uvicorn
