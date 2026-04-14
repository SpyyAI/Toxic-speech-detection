"""
Views for AI Video Intelligence Platform
Unified views supporting multiple analysis pipelines
"""

import json
import uuid
import threading
from pathlib import Path
from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings

# Global task storage (for non-Celery mode)
TASKS = {}

# Lazy load pipelines
_toxic_pipeline = None
_smoking_pipeline = None


def get_toxic_pipeline():
    """Lazy load the toxic speech detection pipeline."""
    global _toxic_pipeline
    if _toxic_pipeline is None:
        from app.pipeline import ToxicSpeechPipeline
        _toxic_pipeline = ToxicSpeechPipeline(
            whisper_model=getattr(settings, 'WHISPER_MODEL', 'base'),
            fuzzy_threshold=getattr(settings, 'TOXIC_FUZZY_THRESHOLD', 0.85),
            output_dir=str(settings.OUTPUT_DIR / 'toxic')
        )
    return _toxic_pipeline


def get_smoking_pipeline():
    """Lazy load the smoking detection pipeline."""
    global _smoking_pipeline
    if _smoking_pipeline is None:
        from smoking.pipeline import SmokingDetectionPipeline
        _smoking_pipeline = SmokingDetectionPipeline(
            output_dir=str(settings.OUTPUT_DIR / 'smoking'),
            sample_rate=getattr(settings, 'SMOKING_SAMPLE_RATE', 1.0),
            confidence_threshold=getattr(settings, 'SMOKING_CONFIDENCE_THRESHOLD', 0.5),
            person_model=getattr(settings, 'SMOKING_PERSON_MODEL', 'yolov8n.pt'),
            smoking_model=getattr(settings, 'SMOKING_CLASSIFIER_MODEL', None),
            temp_dir=str(settings.TEMP_DIR)
        )
    return _smoking_pipeline


# ============================================
# MAIN PAGES
# ============================================

def index(request):
    """Render unified home page with video upload."""
    context = {
        'platform_name': getattr(settings, 'PLATFORM_NAME', 'AI Video Intelligence Platform'),
        'pipelines': getattr(settings, 'ENABLED_PIPELINES', {}),
        'recent_tasks': _get_recent_tasks(),
    }
    return render(request, 'index.html', context)


def toxic_dashboard(request, video_id=None):
    """Render toxic speech detection dashboard."""
    context = {
        'platform_name': getattr(settings, 'PLATFORM_NAME', 'AI Video Intelligence Platform'),
        'pipeline_name': 'Arabic Toxic Speech Detection',
        'pipeline_icon': '🗣️',
        'video_id': video_id,
    }
    
    if video_id and video_id in TASKS:
        task = TASKS[video_id]
        context['task'] = task
        if task.get('toxic_results'):
            context['results'] = task['toxic_results']
    
    return render(request, 'toxic_dashboard.html', context)


def smoking_dashboard(request, video_id=None):
    """Render smoking detection dashboard."""
    context = {
        'platform_name': getattr(settings, 'PLATFORM_NAME', 'AI Video Intelligence Platform'),
        'pipeline_name': 'Smoking Detection',
        'pipeline_icon': '🚬',
        'video_id': video_id,
    }
    
    if video_id and video_id in TASKS:
        task = TASKS[video_id]
        context['task'] = task
        if task.get('smoking_results'):
            context['results'] = task['smoking_results']
    
    return render(request, 'smoking_dashboard.html', context)


def all_videos(request):
    """List all processed videos."""
    videos = []
    for task_id, task in TASKS.items():
        videos.append({
            'id': task_id,
            'name': task.get('video_name', 'Unknown'),
            'status': task.get('status', 'unknown'),
            'toxic_count': task.get('toxic_results', {}).get('offensive_count', 0) if task.get('toxic_results') else None,
            'smoking_count': task.get('smoking_results', {}).get('smoking_events_count', 0) if task.get('smoking_results') else None,
            'uploaded_at': task.get('uploaded_at', ''),
        })
    
    context = {
        'platform_name': getattr(settings, 'PLATFORM_NAME', 'AI Video Intelligence Platform'),
        'videos': sorted(videos, key=lambda x: x.get('uploaded_at', ''), reverse=True),
    }
    return render(request, 'all_videos.html', context)


# ============================================
# API ENDPOINTS
# ============================================

@csrf_exempt
def analyze_video(request):
    """
    Unified API endpoint to analyze video with selected pipelines.
    POST: Upload video file and start analysis
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    
    if 'video' not in request.FILES:
        return JsonResponse({'error': 'No video file provided'}, status=400)
    
    video_file = request.FILES['video']
    
    # Get selected pipelines
    run_toxic = request.POST.get('toxic', 'true').lower() == 'true'
    run_smoking = request.POST.get('smoking', 'true').lower() == 'true'
    
    if not run_toxic and not run_smoking:
        return JsonResponse({'error': 'At least one pipeline must be selected'}, status=400)
    
    # Validate file type
    allowed_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    ext = Path(video_file.name).suffix.lower()
    if ext not in allowed_extensions:
        return JsonResponse({
            'error': f'Invalid file type. Allowed: {", ".join(allowed_extensions)}'
        }, status=400)
    
    # Save uploaded file
    upload_dir = Path(settings.MEDIA_ROOT)
    upload_dir.mkdir(parents=True, exist_ok=True)
    
    task_id = str(uuid.uuid4())[:8]
    video_path = upload_dir / f"{task_id}_{video_file.name}"
    
    with open(video_path, 'wb') as f:
        for chunk in video_file.chunks():
            f.write(chunk)
    
    # Initialize task
    from datetime import datetime
    TASKS[task_id] = {
        'status': 'processing',
        'video_name': video_file.name,
        'video_path': str(video_path),
        'uploaded_at': datetime.now().isoformat(),
        'pipelines': {
            'toxic': {'enabled': run_toxic, 'status': 'queued' if run_toxic else 'disabled', 'progress': 0},
            'smoking': {'enabled': run_smoking, 'status': 'queued' if run_smoking else 'disabled', 'progress': 0},
        },
        'toxic_results': None,
        'smoking_results': None,
    }
    
    # Run analysis in background threads
    if run_toxic:
        thread = threading.Thread(
            target=_run_toxic_analysis,
            args=(task_id, str(video_path))
        )
        thread.start()
    
    if run_smoking:
        thread = threading.Thread(
            target=_run_smoking_analysis,
            args=(task_id, str(video_path))
        )
        thread.start()
    
    return JsonResponse({
        'task_id': task_id,
        'status': 'processing',
        'message': 'Analysis started',
        'pipelines': {
            'toxic': run_toxic,
            'smoking': run_smoking,
        }
    })


def _run_toxic_analysis(task_id: str, video_path: str):
    """Run toxic speech analysis in background."""
    try:
        TASKS[task_id]['pipelines']['toxic']['status'] = 'processing'
        TASKS[task_id]['pipelines']['toxic']['progress'] = 10
        
        pipeline = get_toxic_pipeline()
        
        TASKS[task_id]['pipelines']['toxic']['progress'] = 30
        
        results = pipeline.process_video(
            video_path,
            save_json=True,
            include_all_segments=False,
            cleanup_audio=True
        )
        
        TASKS[task_id]['pipelines']['toxic']['status'] = 'completed'
        TASKS[task_id]['pipelines']['toxic']['progress'] = 100
        TASKS[task_id]['toxic_results'] = results
        
        _check_all_completed(task_id, video_path)
        
    except Exception as e:
        TASKS[task_id]['pipelines']['toxic']['status'] = 'error'
        TASKS[task_id]['pipelines']['toxic']['error'] = str(e)


def _run_smoking_analysis(task_id: str, video_path: str):
    """Run smoking detection analysis in background."""
    try:
        TASKS[task_id]['pipelines']['smoking']['status'] = 'processing'
        TASKS[task_id]['pipelines']['smoking']['progress'] = 10
        
        pipeline = get_smoking_pipeline()
        
        def progress_callback(progress, message):
            TASKS[task_id]['pipelines']['smoking']['progress'] = progress
            TASKS[task_id]['pipelines']['smoking']['message'] = message
        
        results = pipeline.process_video(
            video_path,
            video_id=task_id,
            progress_callback=progress_callback
        )
        
        TASKS[task_id]['pipelines']['smoking']['status'] = 'completed'
        TASKS[task_id]['pipelines']['smoking']['progress'] = 100
        TASKS[task_id]['smoking_results'] = results
        
        _check_all_completed(task_id, video_path)
        
    except Exception as e:
        TASKS[task_id]['pipelines']['smoking']['status'] = 'error'
        TASKS[task_id]['pipelines']['smoking']['error'] = str(e)


def _check_all_completed(task_id: str, video_path: str):
    """Check if all enabled pipelines are done and cleanup."""
    task = TASKS.get(task_id)
    if not task:
        return
    
    all_done = True
    has_error = False
    
    for pipeline, info in task['pipelines'].items():
        if info['enabled']:
            if info['status'] not in ('completed', 'error', 'disabled'):
                all_done = False
            if info['status'] == 'error':
                has_error = True
    
    if all_done:
        task['status'] = 'completed' if not has_error else 'partial_error'
        
        # Cleanup uploaded video
        try:
            Path(video_path).unlink()
        except:
            pass


def get_status(request, task_id: str):
    """Get analysis status for all pipelines."""
    if task_id not in TASKS:
        return JsonResponse({'error': 'Task not found'}, status=404)
    
    task = TASKS[task_id]
    
    return JsonResponse({
        'task_id': task_id,
        'status': task['status'],
        'video_name': task.get('video_name', ''),
        'pipelines': task['pipelines'],
        'toxic_results': task.get('toxic_results'),
        'smoking_results': task.get('smoking_results'),
    })


def get_toxic_results(request, task_id: str):
    """Get toxic detection results only."""
    if task_id not in TASKS:
        return JsonResponse({'error': 'Task not found'}, status=404)
    
    task = TASKS[task_id]
    
    return JsonResponse({
        'task_id': task_id,
        'pipeline': 'toxic',
        'status': task['pipelines']['toxic']['status'],
        'progress': task['pipelines']['toxic']['progress'],
        'results': task.get('toxic_results'),
    })


def get_smoking_results(request, task_id: str):
    """Get smoking detection results only."""
    if task_id not in TASKS:
        return JsonResponse({'error': 'Task not found'}, status=404)
    
    task = TASKS[task_id]
    
    return JsonResponse({
        'task_id': task_id,
        'pipeline': 'smoking',
        'status': task['pipelines']['smoking']['status'],
        'progress': task['pipelines']['smoking']['progress'],
        'results': task.get('smoking_results'),
    })


# ============================================
# HELPER FUNCTIONS
# ============================================

def _get_recent_tasks(limit: int = 5):
    """Get recent tasks for display."""
    tasks = []
    for task_id, task in TASKS.items():
        tasks.append({
            'id': task_id,
            'name': task.get('video_name', 'Unknown'),
            'status': task.get('status', 'unknown'),
            'pipelines': task.get('pipelines', {}),
            'uploaded_at': task.get('uploaded_at', ''),
        })
    
    # Sort by upload time, most recent first
    tasks.sort(key=lambda x: x.get('uploaded_at', ''), reverse=True)
    return tasks[:limit]

