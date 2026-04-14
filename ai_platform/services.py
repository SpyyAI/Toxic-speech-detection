"""
AI Video Intelligence Platform - Core Services
Video ingestion, job dispatch, and results management
"""

import os
import uuid
import json
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime

from django.conf import settings


class VideoIngestionService:
    """
    Handles video upload, validation, and metadata extraction.
    """
    
    ALLOWED_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v'}
    MAX_FILE_SIZE = 10 * 1024 * 1024 * 1024  # 10 GB
    MAX_DURATION = 8 * 60 * 60  # 8 hours in seconds
    
    def __init__(self, upload_dir: str = None):
        self.upload_dir = Path(upload_dir or getattr(settings, 'UPLOAD_DIR', 'uploads'))
        self.upload_dir.mkdir(parents=True, exist_ok=True)
    
    def validate_file(self, filename: str, file_size: int) -> Tuple[bool, str]:
        """
        Validate uploaded file before processing.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check extension
        ext = Path(filename).suffix.lower()
        if ext not in self.ALLOWED_EXTENSIONS:
            return False, f"Invalid file type: {ext}. Allowed: {', '.join(self.ALLOWED_EXTENSIONS)}"
        
        # Check file size
        if file_size > self.MAX_FILE_SIZE:
            max_gb = self.MAX_FILE_SIZE / (1024**3)
            return False, f"File too large. Maximum size: {max_gb:.1f} GB"
        
        return True, ""
    
    def save_uploaded_file(self, uploaded_file, original_name: str) -> Dict[str, Any]:
        """
        Save uploaded file and extract metadata.
        
        Args:
            uploaded_file: Django UploadedFile object
            original_name: Original filename
            
        Returns:
            Dict with video info: id, filename, file_path, file_size, metadata
        """
        # Generate unique filename
        video_id = str(uuid.uuid4())[:8]
        ext = Path(original_name).suffix.lower()
        safe_name = f"{video_id}_{self._sanitize_filename(original_name)}"
        file_path = self.upload_dir / safe_name
        
        # Save file
        with open(file_path, 'wb') as f:
            for chunk in uploaded_file.chunks():
                f.write(chunk)
        
        # Extract metadata
        metadata = self.extract_video_metadata(str(file_path))
        
        return {
            'id': video_id,
            'filename': safe_name,
            'original_name': original_name,
            'file_path': str(file_path),
            'file_size': file_path.stat().st_size,
            **metadata
        }
    
    def extract_video_metadata(self, video_path: str) -> Dict[str, Any]:
        """
        Extract video metadata using ffprobe.
        
        Returns:
            Dict with duration, resolution, fps, codec
        """
        try:
            cmd = [
                'ffprobe',
                '-v', 'quiet',
                '-print_format', 'json',
                '-show_format',
                '-show_streams',
                video_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(result.stdout)
            
            # Extract format info
            format_info = data.get('format', {})
            duration = float(format_info.get('duration', 0))
            
            # Find video stream
            video_stream = None
            for stream in data.get('streams', []):
                if stream.get('codec_type') == 'video':
                    video_stream = stream
                    break
            
            if video_stream:
                width = video_stream.get('width', 0)
                height = video_stream.get('height', 0)
                resolution = f"{width}x{height}" if width and height else ""
                
                # Calculate FPS
                fps_str = video_stream.get('r_frame_rate', '0/1')
                if '/' in fps_str:
                    num, den = fps_str.split('/')
                    fps = float(num) / float(den) if float(den) > 0 else 0
                else:
                    fps = float(fps_str)
                
                codec = video_stream.get('codec_name', '')
            else:
                resolution = ""
                fps = 0
                codec = ""
            
            return {
                'duration': duration,
                'resolution': resolution,
                'fps': fps,
                'codec': codec
            }
            
        except Exception as e:
            print(f"[VideoIngestion] Metadata extraction error: {e}")
            return {
                'duration': None,
                'resolution': '',
                'fps': None,
                'codec': ''
            }
    
    def validate_duration(self, duration: float) -> Tuple[bool, str]:
        """Check if video duration is within limits."""
        if duration and duration > self.MAX_DURATION:
            max_hours = self.MAX_DURATION / 3600
            return False, f"Video too long. Maximum duration: {max_hours:.0f} hours"
        return True, ""
    
    @staticmethod
    def _sanitize_filename(filename: str) -> str:
        """Remove unsafe characters from filename."""
        # Keep only alphanumeric, dots, underscores, hyphens
        safe_chars = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-')
        return ''.join(c if c in safe_chars else '_' for c in filename)


class JobDispatchService:
    """
    Manages job creation and dispatch to Celery workers.
    """
    
    def __init__(self):
        self.output_dir = Path(getattr(settings, 'OUTPUT_DIR', 'outputs'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def create_jobs(self, video, pipelines: List[str]) -> List[Dict[str, Any]]:
        """
        Create analysis jobs for specified pipelines.
        
        Args:
            video: Video model instance
            pipelines: List of pipeline types ['toxic', 'smoking']
            
        Returns:
            List of created job info dicts
        """
        from .models import AnalysisJob
        
        jobs = []
        for pipeline in pipelines:
            job, created = AnalysisJob.objects.get_or_create(
                video=video,
                pipeline_type=pipeline,
                defaults={'status': 'queued'}
            )
            
            if not created and job.status == 'failed':
                # Allow retry of failed jobs
                job.status = 'queued'
                job.progress = 0
                job.error_message = ''
                job.save()
            
            jobs.append({
                'id': str(job.id),
                'pipeline': pipeline,
                'status': job.status
            })
        
        return jobs
    
    def dispatch_jobs(self, video_id: str, pipelines: List[str]) -> Dict[str, str]:
        """
        Dispatch jobs to Celery workers.
        
        Args:
            video_id: UUID of the video
            pipelines: List of pipeline types to run
            
        Returns:
            Dict mapping pipeline -> celery_task_id
        """
        from .tasks import process_toxic_pipeline, process_smoking_pipeline
        from .models import AnalysisJob
        
        task_ids = {}
        
        for pipeline in pipelines:
            try:
                job = AnalysisJob.objects.get(video_id=video_id, pipeline_type=pipeline)
                
                if pipeline == 'toxic':
                    task = process_toxic_pipeline.delay(str(video_id), str(job.id))
                elif pipeline == 'smoking':
                    task = process_smoking_pipeline.delay(str(video_id), str(job.id))
                else:
                    continue
                
                job.celery_task_id = task.id
                job.save(update_fields=['celery_task_id'])
                task_ids[pipeline] = task.id
                
            except AnalysisJob.DoesNotExist:
                print(f"[JobDispatch] Job not found: {video_id}/{pipeline}")
            except Exception as e:
                print(f"[JobDispatch] Error dispatching {pipeline}: {e}")
        
        return task_ids
    
    def get_job_status(self, video_id: str) -> Dict[str, Any]:
        """
        Get status of all jobs for a video.
        
        Returns:
            Dict with overall status and per-pipeline status
        """
        from .models import Video, AnalysisJob
        
        try:
            video = Video.objects.get(id=video_id)
            jobs = AnalysisJob.objects.filter(video=video)
            
            job_statuses = {}
            for job in jobs:
                job_statuses[job.pipeline_type] = {
                    'id': str(job.id),
                    'status': job.status,
                    'progress': job.progress,
                    'message': job.status_message,
                    'detection_count': job.detection_count,
                    'error': job.error_message if job.status == 'failed' else None
                }
            
            # Calculate overall status
            statuses = [j.status for j in jobs]
            if all(s == 'completed' for s in statuses):
                overall = 'completed'
            elif any(s == 'failed' for s in statuses):
                overall = 'partial_failure'
            elif any(s == 'processing' for s in statuses):
                overall = 'processing'
            elif all(s == 'queued' for s in statuses):
                overall = 'queued'
            else:
                overall = 'unknown'
            
            return {
                'video_id': str(video_id),
                'video_name': video.original_name,
                'overall_status': overall,
                'jobs': job_statuses
            }
            
        except Video.DoesNotExist:
            return {'error': 'Video not found'}


class ResultsService:
    """
    Manages loading and formatting analysis results.
    """
    
    def __init__(self):
        self.output_dir = Path(getattr(settings, 'OUTPUT_DIR', 'outputs'))
    
    def get_toxic_results(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Load toxic detection results from JSON file."""
        from .models import AnalysisJob
        
        try:
            job = AnalysisJob.objects.get(id=job_id, pipeline_type='toxic')
            if job.result_path and Path(job.result_path).exists():
                with open(job.result_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except (AnalysisJob.DoesNotExist, json.JSONDecodeError, IOError):
            pass
        return None
    
    def get_smoking_results(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Load smoking detection results from JSON file."""
        from .models import AnalysisJob
        
        try:
            job = AnalysisJob.objects.get(id=job_id, pipeline_type='smoking')
            if job.result_path and Path(job.result_path).exists():
                with open(job.result_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except (AnalysisJob.DoesNotExist, json.JSONDecodeError, IOError):
            pass
        return None
    
    def get_video_results_summary(self, video_id: str) -> Dict[str, Any]:
        """
        Get summary of all results for a video.
        """
        from .models import Video, AnalysisJob
        
        try:
            video = Video.objects.get(id=video_id)
            jobs = AnalysisJob.objects.filter(video=video)
            
            summary = {
                'video': {
                    'id': str(video.id),
                    'name': video.original_name,
                    'duration': video.duration_formatted,
                    'uploaded_at': video.uploaded_at.isoformat()
                },
                'toxic': None,
                'smoking': None
            }
            
            for job in jobs:
                if job.status == 'completed':
                    summary[job.pipeline_type] = {
                        'job_id': str(job.id),
                        'status': job.status,
                        'detection_count': job.detection_count,
                        'processing_time': job.processing_time
                    }
                else:
                    summary[job.pipeline_type] = {
                        'job_id': str(job.id),
                        'status': job.status,
                        'progress': job.progress,
                        'error': job.error_message if job.status == 'failed' else None
                    }
            
            return summary
            
        except Video.DoesNotExist:
            return {'error': 'Video not found'}

