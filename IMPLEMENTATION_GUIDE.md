# AI Video Intelligence Platform - Implementation Guide

## Quick Start

### 1. Install New Dependencies

```bash
# Activate virtual environment
.\venv\Scripts\activate  # Windows

# Install new dependencies
pip install ultralytics opencv-python celery redis
```

### 2. Switch to Unified Platform

The unified platform files are created alongside your existing files to avoid breaking changes:

| Existing File | Unified Version |
|--------------|-----------------|
| `web/settings.py` | `web/settings_unified.py` |
| `web/views.py` | `web/views_unified.py` |
| `web/urls.py` | `web/urls_unified.py` |
| `requirements.txt` | `requirements_unified.txt` |
| `web/templates/index.html` | `web/templates/index_unified.html` |

**To activate the unified platform:**

```python
# In web/settings.py, add at the end:
from .settings_unified import *

# In web/urls.py, replace content with:
from .urls_unified import urlpatterns
```

Or simply rename the `_unified` files to replace the originals.

### 3. Initialize Database

```bash
# Create migrations for new models
python manage.py makemigrations ai_platform

# Apply migrations
python manage.py migrate
```

### 4. Start Services

**Option A: Simple Mode (Threading)**
```bash
# Just run Django - uses background threads
python manage.py runserver
```

**Option B: Production Mode (Celery)**
```bash
# Terminal 1: Start Redis
docker run -d -p 6379:6379 redis:alpine

# Terminal 2: Start Celery worker for toxic detection
celery -A celery_app worker -Q toxic -l INFO

# Terminal 3: Start Celery worker for smoking detection
celery -A celery_app worker -Q smoking -l INFO

# Terminal 4: Start Django
python manage.py runserver
```

---

## Project Structure After Integration

```
ai_video_platform/
├── ai_platform/                    # NEW: Core platform
│   ├── __init__.py
│   ├── models.py                   # Video, Job, DetectionResult, AuditLog
│   ├── services.py                 # VideoIngestion, JobDispatch, Results
│   └── tasks.py                    # Celery tasks
│
├── app/                            # EXISTING: Toxic detection (UNCHANGED)
│   ├── audio_extractor.py
│   ├── transcriber.py
│   ├── offensive_detector.py
│   ├── fuzzy_matcher.py
│   └── pipeline.py
│
├── smoking/                        # NEW: Smoking detection
│   ├── __init__.py
│   ├── frame_extractor.py          # FFmpeg frame extraction
│   ├── smoking_detector.py         # YOLO + smoking classifier
│   └── pipeline.py                 # Main orchestrator
│
├── web/
│   ├── settings_unified.py         # NEW: Platform settings
│   ├── views_unified.py            # NEW: Unified views
│   ├── urls_unified.py             # NEW: Unified routes
│   └── templates/
│       ├── base.html               # NEW: Shared template
│       ├── index_unified.html      # NEW: Unified home
│       └── smoking_dashboard.html  # NEW: Smoking results
│
├── celery_app.py                   # NEW: Celery configuration
├── requirements_unified.txt        # NEW: All dependencies
└── UNIFIED_PLATFORM_ARCHITECTURE.md
```

---

## New Files Created

| File | Purpose |
|------|---------|
| `ai_platform/models.py` | Database models for videos, jobs, results |
| `ai_platform/services.py` | Video ingestion, job dispatch, results |
| `ai_platform/tasks.py` | Celery background tasks |
| `smoking/frame_extractor.py` | Extract frames from video |
| `smoking/smoking_detector.py` | YOLO-based smoking detection |
| `smoking/pipeline.py` | End-to-end smoking pipeline |
| `celery_app.py` | Celery configuration |
| `web/templates/base.html` | Shared base template |
| `web/templates/smoking_dashboard.html` | Smoking results UI |

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Home page with upload |
| `/toxic/` | GET | Toxic detection dashboard |
| `/toxic/<video_id>/` | GET | Toxic results for video |
| `/smoking/` | GET | Smoking detection dashboard |
| `/smoking/<video_id>/` | GET | Smoking results for video |
| `/videos/` | GET | All processed videos |
| `/api/analyze/` | POST | Upload and analyze video |
| `/api/status/<task_id>/` | GET | Get analysis status |
| `/api/results/toxic/<task_id>/` | GET | Get toxic results |
| `/api/results/smoking/<task_id>/` | GET | Get smoking results |

---

## Smoking Model Setup

The smoking detection uses [AarnoStormborn/Smoking-Detection](https://github.com/AarnoStormborn/Smoking-Detection) as the base.

### Option 1: Use Pre-trained YOLO (Default)
The pipeline uses YOLOv8-nano for person detection. For basic smoking detection, this works with heuristics.

### Option 2: Train Custom Smoking Classifier
1. Clone the smoking detection repo
2. Train on smoking dataset
3. Export model to `smoking/models/smoking_detector.pt`
4. Set `SMOKING_CLASSIFIER_MODEL` in settings

```bash
# Clone base repo
git clone https://github.com/AarnoStormborn/Smoking-Detection

# Train model (follow repo instructions)
# Export to: smoking/models/smoking_detector.pt
```

### Option 3: Use Fine-tuned YOLO
Fine-tune YOLOv8 on smoking dataset with custom classes:
- `cigarette`
- `smoke`
- `smoking_person`

---

## Configuration

### Environment Variables

```bash
# Toxic Speech Detection
WHISPER_MODEL=base                    # tiny/base/small/medium/large
TOXIC_CONFIDENCE_THRESHOLD=0.5
TOXIC_FUZZY_THRESHOLD=0.85

# Smoking Detection
SMOKING_SAMPLE_RATE=1.0               # Frames per second
SMOKING_CONFIDENCE_THRESHOLD=0.5
SMOKING_PERSON_MODEL=yolov8n.pt
SMOKING_CLASSIFIER_MODEL=             # Path to custom model

# Celery (Production)
CELERY_BROKER_URL=redis://localhost:6379/0
CELERY_RESULT_BACKEND=redis://localhost:6379/0

# Database (Production)
DB_ENGINE=django.db.backends.postgresql
DB_NAME=ai_platform
DB_USER=postgres
DB_PASSWORD=secret
DB_HOST=localhost
DB_PORT=5432
```

---

## Processing Flow

```
1. User uploads video
         ↓
2. Video saved to uploads/
         ↓
3. Two jobs created (toxic, smoking)
         ↓
    ┌────┴────┐
    ↓         ↓
4a. Toxic    4b. Smoking
    Pipeline      Pipeline
    ↓             ↓
5a. Extract  5b. Extract
    Audio        Frames
    ↓             ↓
6a. Whisper  6b. YOLO
    ASR          Detection
    ↓             ↓
7a. NLP      7b. Smoking
    Detection     Classification
    ↓             ↓
8a. Results  8b. Results
    JSON         JSON
    ↓             ↓
    └────┬────┘
         ↓
9. Results displayed in dashboards
```

---

## Performance Estimates

### For 8-Hour Video

| Pipeline | Processing Time | Memory |
|----------|-----------------|--------|
| Toxic (Whisper base) | ~60-90 min | 4-6 GB |
| Toxic (Whisper large) | ~4-6 hours | 10+ GB |
| Smoking (1 fps) | ~120-180 min | 6-8 GB |
| **Total (parallel)** | **~3-4 hours** | **12-16 GB** |

### Optimization Tips
1. Use GPU (CUDA) for both pipelines
2. Run pipelines in parallel (separate Celery workers)
3. Reduce Whisper model size for speed (trade-off accuracy)
4. Increase smoking sample interval for very long videos

---

## Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
```bash
# Reduce batch sizes or use CPU
export CUDA_VISIBLE_DEVICES=""  # Force CPU
```

**2. FFmpeg Not Found**
```bash
# Install FFmpeg
# Windows: choco install ffmpeg
# Linux: apt install ffmpeg
# Mac: brew install ffmpeg
```

**3. Redis Connection Error**
```bash
# Start Redis
docker run -d -p 6379:6379 redis:alpine
# Or install locally
```

**4. Model Download Fails**
```bash
# Pre-download models
python -c "import whisper; whisper.load_model('base')"
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

---

## Next Steps

1. ✅ Core architecture created
2. ✅ Smoking detection pipeline implemented
3. ✅ Unified UI templates created
4. ⏳ Train/integrate smoking classifier model
5. ⏳ Test with 8-hour video
6. ⏳ Deploy to production

---

*Created: January 4, 2026*
*Version: 2.0*

