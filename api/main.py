"""
FastAPI Endpoint for Arabic Toxic Speech Detection
Alternative to Django web app for API-only usage
"""

import os
import uuid
import shutil
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

# Initialize FastAPI app
app = FastAPI(
    title="Arabic Toxic Speech Detection API",
    description="Detect offensive/hate speech in Arabic from video files",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Config
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Task storage
TASKS = {}

# Lazy load pipeline
_pipeline = None


def get_pipeline():
    """Lazy load ML pipeline."""
    global _pipeline
    if _pipeline is None:
        from app.pipeline import ToxicSpeechPipeline
        _pipeline = ToxicSpeechPipeline(
            whisper_model=os.environ.get("WHISPER_MODEL", "medium"),
            confidence_threshold=float(os.environ.get("CONFIDENCE_THRESHOLD", "0.5")),
            output_dir=str(OUTPUT_DIR)
        )
    return _pipeline


# Response Models
class TaskResponse(BaseModel):
    task_id: str
    status: str
    message: str


class StatusResponse(BaseModel):
    task_id: str
    status: str
    progress: int
    message: str
    results: Optional[dict] = None


class TextAnalysisRequest(BaseModel):
    text: str


class TextAnalysisResponse(BaseModel):
    text: str
    label: str
    confidence: float
    severity: Optional[str]
    toxic_words: list


# Endpoints
@app.get("/")
async def root():
    """API root endpoint."""
    return {
        "message": "Arabic Toxic Speech Detection API",
        "version": "1.0.0",
        "endpoints": {
            "POST /analyze/video": "Upload video for analysis",
            "GET /status/{task_id}": "Get analysis status",
            "POST /analyze/text": "Analyze single text"
        }
    }


@app.post("/analyze/video", response_model=TaskResponse)
async def analyze_video(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...)
):
    """
    Upload video file for toxic speech analysis.
    Returns task_id to poll for results.
    """
    # Validate file type
    allowed_extensions = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    ext = Path(video.filename).suffix.lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(allowed_extensions)}"
        )
    
    # Generate task ID and save file
    task_id = str(uuid.uuid4())[:8]
    video_path = UPLOAD_DIR / f"{task_id}_{video.filename}"
    
    with open(video_path, "wb") as f:
        shutil.copyfileobj(video.file, f)
    
    # Initialize task
    TASKS[task_id] = {
        "status": "processing",
        "progress": 0,
        "message": "Starting analysis...",
        "results": None,
        "video_path": str(video_path)
    }
    
    # Run analysis in background
    background_tasks.add_task(run_analysis, task_id, str(video_path))
    
    return TaskResponse(
        task_id=task_id,
        status="processing",
        message="Analysis started"
    )


async def run_analysis(task_id: str, video_path: str):
    """Run video analysis in background."""
    try:
        TASKS[task_id]["progress"] = 10
        TASKS[task_id]["message"] = "Loading models..."
        
        pipeline = get_pipeline()
        
        TASKS[task_id]["progress"] = 20
        TASKS[task_id]["message"] = "Processing video..."
        
        results = pipeline.process_video(
            video_path,
            save_json=True,
            include_all_segments=True,
            cleanup_audio=True
        )
        
        TASKS[task_id]["status"] = "completed"
        TASKS[task_id]["progress"] = 100
        TASKS[task_id]["message"] = "Analysis complete"
        TASKS[task_id]["results"] = results
        
        # Cleanup
        try:
            Path(video_path).unlink()
        except:
            pass
            
    except Exception as e:
        TASKS[task_id]["status"] = "error"
        TASKS[task_id]["message"] = str(e)
        TASKS[task_id]["progress"] = 0


@app.get("/status/{task_id}", response_model=StatusResponse)
async def get_status(task_id: str):
    """Get analysis status and results."""
    if task_id not in TASKS:
        raise HTTPException(status_code=404, detail="Task not found")
    
    task = TASKS[task_id]
    return StatusResponse(
        task_id=task_id,
        status=task["status"],
        progress=task["progress"],
        message=task["message"],
        results=task["results"]
    )


@app.post("/analyze/text", response_model=TextAnalysisResponse)
async def analyze_text(request: TextAnalysisRequest):
    """
    Analyze single Arabic text for offensive content.
    Direct analysis without video processing.
    """
    from app.offensive_detector import ArabicOffensiveDetector
    
    detector = ArabicOffensiveDetector()
    result = detector.detect_offensive(request.text)
    
    return TextAnalysisResponse(
        text=request.text,
        label=result["label"],
        confidence=result["confidence"],
        severity=result["severity"],
        toxic_words=result["toxic_words"]
    )


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


def start_api(host: str = "0.0.0.0", port: int = 8000):
    """Start FastAPI server."""
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_api()








