"""
AI Video Intelligence Platform - Celery Tasks
Background task definitions for both pipelines
"""

import os
import json
from pathlib import Path
from datetime import datetime
from celery import shared_task

from django.conf import settings


@shared_task(bind=True, max_retries=3, default_retry_delay=60)
def process_toxic_pipeline(self, video_id: str, job_id: str):
    """
    Celery task for Arabic toxic speech detection pipeline.
    
    This task wraps the EXISTING toxic detection pipeline without modification.
    """
    from .models import Video, AnalysisJob, AuditLog
    from app.pipeline import ToxicSpeechPipeline
    
    try:
        # Get job and video
        job = AnalysisJob.objects.get(id=job_id)
        video = Video.objects.get(id=video_id)
        
        # Mark as started
        job.start()
        AuditLog.log('job_started', video=video, job=job, details={'pipeline': 'toxic'})
        
        job.update_progress(10, "Initializing toxic detection pipeline...")
        
        # Initialize the EXISTING pipeline (unchanged)
        output_dir = Path(settings.BASE_DIR) / 'outputs' / 'toxic'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        pipeline = ToxicSpeechPipeline(
            whisper_model=os.environ.get('WHISPER_MODEL', 'base'),
            output_dir=str(output_dir)
        )
        
        job.update_progress(20, "Extracting audio...")
        
        # Process video using EXISTING pipeline
        results = pipeline.process_video(
            video.file_path,
            save_json=True,
            include_all_segments=True,
            cleanup_audio=True
        )
        
        job.update_progress(90, "Saving results...")
        
        # Save results path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_filename = f"{video_id}_toxic_results_{timestamp}.json"
        result_path = output_dir / result_filename
        
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # Mark as completed
        detection_count = results.get('offensive_count', 0)
        job.complete(str(result_path), detection_count)
        
        AuditLog.log('job_completed', video=video, job=job, details={
            'pipeline': 'toxic',
            'detection_count': detection_count
        })
        
        return {
            'status': 'completed',
            'detection_count': detection_count,
            'result_path': str(result_path)
        }
        
    except Exception as e:
        # Mark as failed
        try:
            job = AnalysisJob.objects.get(id=job_id)
            job.fail(str(e))
            AuditLog.log('job_failed', job=job, details={'pipeline': 'toxic', 'error': str(e)})
        except:
            pass
        
        raise self.retry(exc=e)


@shared_task(bind=True, max_retries=3, default_retry_delay=60)
def process_smoking_pipeline(self, video_id: str, job_id: str):
    """
    Celery task for smoking detection pipeline.
    
    This task runs the NEW smoking detection pipeline.
    """
    from .models import Video, AnalysisJob, AuditLog
    from smoking.pipeline import SmokingDetectionPipeline
    
    try:
        # Get job and video
        job = AnalysisJob.objects.get(id=job_id)
        video = Video.objects.get(id=video_id)
        
        # Mark as started
        job.start()
        AuditLog.log('job_started', video=video, job=job, details={'pipeline': 'smoking'})
        
        job.update_progress(5, "Initializing smoking detection pipeline...")
        
        # Initialize smoking pipeline
        output_dir = Path(settings.BASE_DIR) / 'outputs' / 'smoking'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        pipeline = SmokingDetectionPipeline(
            output_dir=str(output_dir),
            sample_rate=1.0,  # 1 frame per second
            confidence_threshold=0.5
        )
        
        # Progress callback
        def progress_callback(progress: int, message: str):
            job.update_progress(progress, message)
        
        # Process video
        results = pipeline.process_video(
            video.file_path,
            video_id=str(video_id),
            progress_callback=progress_callback
        )
        
        job.update_progress(95, "Saving results...")
        
        # Results are already saved by pipeline
        result_path = results.get('result_path', '')
        detection_count = results.get('smoking_events_count', 0)
        
        # Mark as completed
        job.complete(result_path, detection_count)
        
        AuditLog.log('job_completed', video=video, job=job, details={
            'pipeline': 'smoking',
            'detection_count': detection_count
        })
        
        return {
            'status': 'completed',
            'detection_count': detection_count,
            'result_path': result_path
        }
        
    except Exception as e:
        # Mark as failed
        try:
            job = AnalysisJob.objects.get(id=job_id)
            job.fail(str(e))
            AuditLog.log('job_failed', job=job, details={'pipeline': 'smoking', 'error': str(e)})
        except:
            pass
        
        raise self.retry(exc=e)


@shared_task
def cleanup_old_files(days: int = 7):
    """
    Periodic task to clean up old temporary files.
    """
    import shutil
    from datetime import timedelta
    from django.utils import timezone
    from .models import Video
    
    cutoff = timezone.now() - timedelta(days=days)
    
    # Find old completed videos
    old_videos = Video.objects.filter(
        uploaded_at__lt=cutoff,
        status='completed'
    )
    
    for video in old_videos:
        try:
            # Delete video file
            if video.file_path and Path(video.file_path).exists():
                Path(video.file_path).unlink()
            
            # Delete associated result files
            for job in video.jobs.all():
                if job.result_path and Path(job.result_path).exists():
                    Path(job.result_path).unlink()
            
            # Delete database records
            video.delete()
            
        except Exception as e:
            print(f"[Cleanup] Error deleting {video.id}: {e}")
    
    return f"Cleaned up {old_videos.count()} old videos"

