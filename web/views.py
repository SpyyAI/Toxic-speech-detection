"""
Views for AI Video Intelligence Platform
Unified platform: Toxic Speech + Smoking Detection
"""

import json
import uuid
import glob
import threading
from pathlib import Path
from datetime import datetime
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings

# Global task storage (in production, use Redis/Celery)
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
            fuzzy_threshold=0.85,
            output_dir=str(settings.OUTPUT_DIR / 'toxic') if hasattr(settings.OUTPUT_DIR, '__truediv__') else str(Path(settings.OUTPUT_DIR) / 'toxic')
        )
    return _toxic_pipeline


def get_smoking_pipeline():
    """Lazy load the smoking detection pipeline."""
    global _smoking_pipeline
    if _smoking_pipeline is None:
        try:
            from smoking.pipeline import SmokingDetectionPipeline
            output_dir = settings.OUTPUT_DIR / 'smoking' if hasattr(settings.OUTPUT_DIR, '__truediv__') else Path(settings.OUTPUT_DIR) / 'smoking'
            output_dir.mkdir(parents=True, exist_ok=True)
            _smoking_pipeline = SmokingDetectionPipeline(
                output_dir=str(output_dir),
                sample_rate=getattr(settings, 'SMOKING_SAMPLE_RATE', 1.0),
                confidence_threshold=getattr(settings, 'SMOKING_CONFIDENCE_THRESHOLD', 0.5)
            )
        except ImportError as e:
            print(f"[Warning] Smoking detection not available: {e}")
            _smoking_pipeline = None
    return _smoking_pipeline


# Backward compatibility alias
def get_pipeline():
    return get_toxic_pipeline()


def index(request):
    """Render main page - unified upload interface."""
    context = {
        'platform_name': 'AI Video Intelligence Platform',
        'show_smoking': True,  # Enable smoking detection option
    }
    return render(request, 'index.html', context)


def toxic_dashboard(request, video_id=None):
    """Render toxic speech detection dashboard."""
    context = {
        'platform_name': 'AI Video Intelligence Platform',
        'pipeline_name': 'كاشف الشتائم العربية',
        'video_id': video_id,
        'task': TASKS.get(video_id) if video_id else None,
    }
    
    if video_id:
        # Try to get results from memory first
        if video_id in TASKS:
            task = TASKS[video_id]
            if task.get('results'):
                context['results'] = task['results']
            elif task.get('toxic_results'):
                context['results'] = task['toxic_results']
        
        # If not in memory, try to load from saved JSON file
        if 'results' not in context:
            output_dir = Path(settings.OUTPUT_DIR) / 'toxic'
            pattern = str(output_dir / f"{video_id}*_results_*.json")
            files = glob.glob(pattern)
            if files:
                latest_file = max(files)
                try:
                    with open(latest_file, 'r', encoding='utf-8') as f:
                        context['results'] = json.load(f)
                except Exception as e:
                    print(f"[Dashboard] Error loading toxic results: {e}")
    
    return render(request, 'toxic_dashboard.html', context)


def smoking_dashboard(request, video_id=None):
    """Render smoking detection dashboard."""
    context = {
        'platform_name': 'AI Video Intelligence Platform',
        'pipeline_name': 'كشف التدخين',
        'video_id': video_id,
        'task': TASKS.get(video_id) if video_id else None,
        'still_processing': False,
    }
    
    if video_id:
        # Check if task exists and is still processing
        if video_id in TASKS:
            task = TASKS[video_id]
            pipeline_info = task.get('pipelines', {}).get('smoking', {})
            
            # Check if still processing
            if pipeline_info.get('status') == 'processing' or task.get('status') == 'processing':
                context['still_processing'] = True
                context['progress'] = pipeline_info.get('progress', 0)
                context['message'] = pipeline_info.get('message', 'جاري التحليل...')
            
            # Try to get results from memory
            if task.get('smoking_results'):
                context['results'] = task['smoking_results']
        
        # If not in memory, try to load from saved JSON file
        if 'results' not in context and not context['still_processing']:
            output_dir = Path(settings.OUTPUT_DIR) / 'smoking'
            pattern = str(output_dir / f"{video_id}_smoking_results_*.json")
            files = glob.glob(pattern)
            if files:
                # Get the most recent file
                latest_file = max(files)
                try:
                    with open(latest_file, 'r', encoding='utf-8') as f:
                        context['results'] = json.load(f)
                except Exception as e:
                    print(f"[Dashboard] Error loading smoking results: {e}")
        
        # If still no results and not processing, might be invalid ID
        if 'results' not in context and not context['still_processing']:
            context['no_video'] = True
    
    return render(request, 'smoking_dashboard.html', context)


@csrf_exempt
def analyze_video(request):
    """
    API endpoint to analyze video with selected pipelines.
    POST: Upload video file and start analysis (toxic + smoking)
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    
    if 'video' not in request.FILES:
        return JsonResponse({'error': 'No video file provided'}, status=400)
    
    video_file = request.FILES['video']
    
    # Get selected pipelines (default: both enabled)
    run_toxic = request.POST.get('toxic', 'true').lower() == 'true'
    run_smoking = request.POST.get('smoking', 'false').lower() == 'true'
    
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
    
    # Initialize task with both pipeline statuses
    TASKS[task_id] = {
        'status': 'processing',
        'progress': 0,
        'message': 'Starting analysis...',
        'video_name': video_file.name,
        'video_path': str(video_path),
        'uploaded_at': datetime.now().isoformat(),
        'pipelines': {
            'toxic': {'enabled': run_toxic, 'status': 'queued' if run_toxic else 'disabled', 'progress': 0},
            'smoking': {'enabled': run_smoking, 'status': 'queued' if run_smoking else 'disabled', 'progress': 0},
        },
        'results': None,  # For backward compatibility
        'toxic_results': None,
        'smoking_results': None,
    }
    
    # IMPORTANT: When both pipelines run together, we need to avoid file conflicts
    # FFmpeg can't read the same file from two processes simultaneously on Windows
    
    if run_toxic and run_smoking:
        # Run SEQUENTIALLY: Toxic first (audio extraction), then Smoking (frame extraction)
        # This prevents file locking issues
        thread = threading.Thread(
            target=_run_both_pipelines_sequential,
            args=(task_id, str(video_path))
        )
        thread.start()
    else:
        # Run single pipeline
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
        TASKS[task_id]['message'] = 'Loading toxic detection models...'
        
        pipeline = get_toxic_pipeline()
        
        TASKS[task_id]['pipelines']['toxic']['progress'] = 20
        TASKS[task_id]['message'] = 'Extracting audio...'
        
        # Process video - الشتائم فقط
        results = pipeline.process_video(
            video_path,
            save_json=True,
            include_all_segments=False,
            cleanup_audio=True
        )
        
        TASKS[task_id]['pipelines']['toxic']['status'] = 'completed'
        TASKS[task_id]['pipelines']['toxic']['progress'] = 100
        TASKS[task_id]['toxic_results'] = results
        TASKS[task_id]['results'] = results  # Backward compatibility
        
        _check_all_completed(task_id, video_path)
        
    except Exception as e:
        TASKS[task_id]['pipelines']['toxic']['status'] = 'error'
        TASKS[task_id]['pipelines']['toxic']['error'] = str(e)
        _check_all_completed(task_id, video_path)


def _run_smoking_analysis(task_id: str, video_path: str):
    """Run smoking detection analysis in background."""
    try:
        TASKS[task_id]['pipelines']['smoking']['status'] = 'processing'
        TASKS[task_id]['pipelines']['smoking']['progress'] = 10
        
        pipeline = get_smoking_pipeline()
        
        if pipeline is None:
            TASKS[task_id]['pipelines']['smoking']['status'] = 'error'
            TASKS[task_id]['pipelines']['smoking']['error'] = 'Smoking detection not available'
            _check_all_completed(task_id, video_path)
            return
        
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
        _check_all_completed(task_id, video_path)


def _run_both_pipelines_sequential(task_id: str, video_path: str):
    """
    Run both pipelines SEQUENTIALLY to avoid file locking issues.
    Toxic first (audio extraction), then Smoking (frame extraction).
    """
    print(f"[Pipeline] Running BOTH pipelines sequentially for {task_id}")
    
    # Step 1: Run Toxic Analysis FIRST (extracts audio)
    print(f"[Pipeline] Step 1/2: Toxic Speech Detection...")
    _run_toxic_analysis_sync(task_id, video_path)
    
    # Step 2: Run Smoking Analysis SECOND (extracts frames)
    print(f"[Pipeline] Step 2/2: Smoking Detection...")
    _run_smoking_analysis_sync(task_id, video_path)
    
    print(f"[Pipeline] Both pipelines completed for {task_id}")


def _run_toxic_analysis_sync(task_id: str, video_path: str):
    """Run toxic analysis synchronously (for sequential mode)."""
    try:
        TASKS[task_id]['pipelines']['toxic']['status'] = 'processing'
        TASKS[task_id]['pipelines']['toxic']['progress'] = 10
        TASKS[task_id]['message'] = 'Loading toxic detection models...'
        
        pipeline = get_toxic_pipeline()
        
        TASKS[task_id]['pipelines']['toxic']['progress'] = 20
        TASKS[task_id]['message'] = 'Extracting audio & transcribing...'
        
        results = pipeline.process_video(
            video_path,
            save_json=True,
            include_all_segments=False,
            cleanup_audio=True
        )
        
        TASKS[task_id]['pipelines']['toxic']['status'] = 'completed'
        TASKS[task_id]['pipelines']['toxic']['progress'] = 100
        TASKS[task_id]['toxic_results'] = results
        TASKS[task_id]['results'] = results
        
        print(f"[Toxic] ✓ Completed: {results.get('offensive_count', 0)} offensive segments")
        
    except Exception as e:
        print(f"[Toxic] ✗ Error: {e}")
        TASKS[task_id]['pipelines']['toxic']['status'] = 'error'
        TASKS[task_id]['pipelines']['toxic']['error'] = str(e)


def _run_smoking_analysis_sync(task_id: str, video_path: str):
    """Run smoking analysis synchronously (for sequential mode)."""
    try:
        TASKS[task_id]['pipelines']['smoking']['status'] = 'processing'
        TASKS[task_id]['pipelines']['smoking']['progress'] = 10
        TASKS[task_id]['message'] = 'Detecting smoking...'
        
        pipeline = get_smoking_pipeline()
        
        if pipeline is None:
            TASKS[task_id]['pipelines']['smoking']['status'] = 'error'
            TASKS[task_id]['pipelines']['smoking']['error'] = 'Smoking detection not available'
            _check_all_completed(task_id, video_path)
            return
        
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
        
        print(f"[Smoking] ✓ Completed: {results.get('smoking_events_count', 0)} events")
        
        # Now check if all done and cleanup
        _check_all_completed(task_id, video_path)
        
    except Exception as e:
        print(f"[Smoking] ✗ Error: {e}")
        TASKS[task_id]['pipelines']['smoking']['status'] = 'error'
        TASKS[task_id]['pipelines']['smoking']['error'] = str(e)
        _check_all_completed(task_id, video_path)


# Backward compatibility
def _run_analysis(task_id: str, video_path: str):
    """Legacy function - redirects to toxic analysis."""
    _run_toxic_analysis(task_id, video_path)


def _check_all_completed(task_id: str, video_path: str):
    """Check if all enabled pipelines are done."""
    task = TASKS.get(task_id)
    if not task:
        return
    
    all_done = True
    has_error = False
    total_progress = 0
    active_count = 0
    
    for pipeline, info in task.get('pipelines', {}).items():
        if info.get('enabled'):
            active_count += 1
            total_progress += info.get('progress', 0)
            if info.get('status') not in ('completed', 'error', 'disabled'):
                all_done = False
            if info.get('status') == 'error':
                has_error = True
    
    # Update overall progress
    if active_count > 0:
        task['progress'] = total_progress // active_count
    
    if all_done:
        task['status'] = 'completed' if not has_error else 'partial_error'
        task['message'] = 'Analysis complete' if not has_error else 'Analysis completed with errors'
        
        # Cleanup uploaded video
        try:
            Path(video_path).unlink()
        except:
            pass


def get_status(request, task_id: str):
    """Get analysis status and results for all pipelines."""
    if task_id not in TASKS:
        return JsonResponse({'error': 'Task not found'}, status=404)
    
    task = TASKS[task_id]
    
    # Calculate overall progress
    progress = task.get('progress', 0)
    if task.get('pipelines'):
        total = 0
        count = 0
        for p, info in task['pipelines'].items():
            if info.get('enabled'):
                total += info.get('progress', 0)
                count += 1
        if count > 0:
            progress = total // count
    
    return JsonResponse({
        'task_id': task_id,
        'status': task['status'],
        'progress': progress,
        'message': task.get('message', ''),
        'pipelines': task.get('pipelines', {}),
        'results': task.get('results'),  # Backward compatibility (toxic results)
        'toxic_results': task.get('toxic_results'),
        'smoking_results': task.get('smoking_results'),
    })


def get_toxic_results(request, task_id: str):
    """Get toxic detection results only."""
    if task_id not in TASKS:
        return JsonResponse({'error': 'Task not found'}, status=404)
    
    task = TASKS[task_id]
    pipeline_info = task.get('pipelines', {}).get('toxic', {})
    
    return JsonResponse({
        'task_id': task_id,
        'pipeline': 'toxic',
        'status': pipeline_info.get('status', 'unknown'),
        'progress': pipeline_info.get('progress', 0),
        'results': task.get('toxic_results') or task.get('results'),
    })


def get_smoking_results(request, task_id: str):
    """Get smoking detection results only."""
    if task_id not in TASKS:
        return JsonResponse({'error': 'Task not found'}, status=404)
    
    task = TASKS[task_id]
    pipeline_info = task.get('pipelines', {}).get('smoking', {})
    
    return JsonResponse({
        'task_id': task_id,
        'pipeline': 'smoking',
        'status': pipeline_info.get('status', 'unknown'),
        'progress': pipeline_info.get('progress', 0),
        'results': task.get('smoking_results'),
    })



