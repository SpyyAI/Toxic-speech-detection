# Arabic Toxic Speech Detection System

End-to-end system for detecting Arabic insults/offensive speech from video files.

## Features

- 🎬 Video upload and audio extraction
- 🎤 Arabic speech-to-text using OpenAI Whisper
- 🔍 Offensive language detection using CAMeL-Lab BERT models
- ⏱️ Timestamp-level detection
- 📊 Confidence scores and severity levels
- 🌐 Django web interface with ZATCA dark theme
- 🚀 FastAPI endpoint for programmatic access

## Project Structure

```
├── app/                      # Core ML pipeline
│   ├── __init__.py
│   ├── audio_extractor.py    # FFmpeg audio extraction
│   ├── transcriber.py        # Whisper transcription
│   ├── offensive_detector.py # CAMeL-Lab BERT detection
│   └── pipeline.py           # Main orchestrator
├── web/                      # Django web app
│   ├── __init__.py
│   ├── settings.py
│   ├── urls.py
│   ├── views.py
│   ├── wsgi.py
│   └── templates/
│       └── index.html        # ZATCA themed UI
├── api/                      # FastAPI endpoint
│   ├── __init__.py
│   └── main.py
├── outputs/                  # JSON results
├── uploads/                  # Temporary uploads
├── manage.py                 # Django management
├── run_detection.py          # CLI interface
└── requirements.txt
```

## Installation

### Prerequisites

- Python 3.9+
- FFmpeg installed and in PATH
- CUDA (optional, for GPU acceleration)

### Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# First run will download ML models (~3GB)
```

## Usage

### 1. Command Line Interface

```bash
python run_detection.py video.mp4 --model medium --threshold 0.5
```

Options:
- `--model`: Whisper model size (tiny/base/small/medium/large)
- `--threshold`: Confidence threshold (0.0-1.0)
- `--output-dir`: Output directory for JSON results
- `--all-segments`: Include non-offensive segments

### 2. Django Web Interface

```bash
python manage.py runserver
```

Open http://localhost:8000 in browser.

### 3. FastAPI Endpoint

```bash
# Start API server
python -m api.main

# Or with uvicorn
uvicorn api.main:app --reload
```

API Endpoints:
- `POST /analyze/video` - Upload video for analysis
- `GET /status/{task_id}` - Get analysis status
- `POST /analyze/text` - Analyze single text
- `GET /health` - Health check

## Output Format

```json
{
  "video": "sample.mp4",
  "processed_at": "2024-01-15T10:30:00",
  "total_segments": 12,
  "offensive_count": 2,
  "results": [
    {
      "start": "00:01.20",
      "end": "00:03.80",
      "text": "يا حمار",
      "label": "OFFENSIVE",
      "confidence": 0.96,
      "severity": "high",
      "toxic_words": ["حمار"]
    }
  ]
}
```

## Models Used

- **Whisper**: OpenAI's speech-to-text model
- **CAMeL-Lab/bert-base-arabic-camelbert-mix-offensive**: Arabic offensive language detection
- **CAMeL-Lab/bert-base-arabic-camelbert-da**: Dialect-aware Arabic processing

## Configuration

Environment variables:
- `WHISPER_MODEL`: Whisper model size (default: medium)
- `CONFIDENCE_THRESHOLD`: Detection threshold (default: 0.5)

## License

MIT License








