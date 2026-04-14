"""
AI Video Intelligence Platform - Database Models
Shared models for video management, job tracking, and audit logging
"""

import uuid
from django.db import models
from django.utils import timezone


class Video(models.Model):
    """
    Represents an uploaded video file.
    Central entity that links to all analysis jobs.
    """
    
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('processing', 'Processing'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]
    
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    filename = models.CharField(max_length=255)
    original_name = models.CharField(max_length=255)
    file_path = models.CharField(max_length=500)
    file_size = models.BigIntegerField(default=0)  # bytes
    duration = models.FloatField(null=True, blank=True)  # seconds
    resolution = models.CharField(max_length=20, blank=True)  # e.g., "1920x1080"
    fps = models.FloatField(null=True, blank=True)
    codec = models.CharField(max_length=50, blank=True)
    
    uploaded_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    
    # Processing flags
    process_toxic = models.BooleanField(default=True)
    process_smoking = models.BooleanField(default=True)
    
    class Meta:
        ordering = ['-uploaded_at']
        db_table = 'ai_platform_video'
    
    def __str__(self):
        return f"{self.original_name} ({self.id})"
    
    @property
    def duration_formatted(self):
        """Return duration in HH:MM:SS format."""
        if not self.duration:
            return "Unknown"
        hours = int(self.duration // 3600)
        minutes = int((self.duration % 3600) // 60)
        seconds = int(self.duration % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    
    @property
    def file_size_formatted(self):
        """Return file size in human-readable format."""
        size = self.file_size
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} TB"


class AnalysisJob(models.Model):
    """
    Represents a single analysis job for a specific pipeline.
    Each video can have multiple jobs (one per pipeline type).
    """
    
    PIPELINE_CHOICES = [
        ('toxic', 'Arabic Toxic Speech Detection'),
        ('smoking', 'Smoking Detection'),
    ]
    
    STATUS_CHOICES = [
        ('queued', 'Queued'),
        ('processing', 'Processing'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
        ('cancelled', 'Cancelled'),
    ]
    
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name='jobs')
    pipeline_type = models.CharField(max_length=20, choices=PIPELINE_CHOICES)
    
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='queued')
    progress = models.IntegerField(default=0)  # 0-100
    status_message = models.CharField(max_length=255, blank=True)
    
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    processing_time = models.FloatField(null=True, blank=True)  # seconds
    
    result_path = models.CharField(max_length=500, blank=True)
    error_message = models.TextField(blank=True)
    
    # Result summary (denormalized for quick access)
    detection_count = models.IntegerField(default=0)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    # Celery task tracking
    celery_task_id = models.CharField(max_length=255, blank=True)
    
    class Meta:
        ordering = ['-created_at']
        unique_together = ['video', 'pipeline_type']
        db_table = 'ai_platform_analysis_job'
    
    def __str__(self):
        return f"{self.pipeline_type} - {self.video.original_name} ({self.status})"
    
    def start(self):
        """Mark job as started."""
        self.status = 'processing'
        self.started_at = timezone.now()
        self.save(update_fields=['status', 'started_at', 'updated_at'])
    
    def complete(self, result_path: str, detection_count: int = 0):
        """Mark job as completed."""
        self.status = 'completed'
        self.completed_at = timezone.now()
        self.result_path = result_path
        self.detection_count = detection_count
        self.progress = 100
        if self.started_at:
            self.processing_time = (self.completed_at - self.started_at).total_seconds()
        self.save()
    
    def fail(self, error_message: str):
        """Mark job as failed."""
        self.status = 'failed'
        self.completed_at = timezone.now()
        self.error_message = error_message
        if self.started_at:
            self.processing_time = (self.completed_at - self.started_at).total_seconds()
        self.save()
    
    def update_progress(self, progress: int, message: str = ''):
        """Update job progress."""
        self.progress = min(max(progress, 0), 100)
        if message:
            self.status_message = message
        self.save(update_fields=['progress', 'status_message', 'updated_at'])


class DetectionResult(models.Model):
    """
    Individual detection result from any pipeline.
    Stores normalized detection data for querying and display.
    """
    
    SEVERITY_CHOICES = [
        ('low', 'Low'),
        ('medium', 'Medium'),
        ('high', 'High'),
    ]
    
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    job = models.ForeignKey(AnalysisJob, on_delete=models.CASCADE, related_name='detections')
    
    # Timing
    start_time = models.FloatField()  # seconds
    end_time = models.FloatField()  # seconds
    
    # Detection info
    label = models.CharField(max_length=50)
    confidence = models.FloatField()
    severity = models.CharField(max_length=10, choices=SEVERITY_CHOICES, null=True, blank=True)
    
    # Content (varies by pipeline)
    content_text = models.TextField(blank=True)  # For toxic: transcribed text
    thumbnail_path = models.CharField(max_length=500, blank=True)  # For smoking: frame thumbnail
    
    # Additional metadata as JSON
    metadata = models.JSONField(default=dict, blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['start_time']
        db_table = 'ai_platform_detection_result'
    
    def __str__(self):
        return f"{self.label} @ {self.start_time:.2f}s ({self.confidence:.2%})"
    
    @property
    def start_formatted(self):
        """Format start time as MM:SS."""
        minutes = int(self.start_time // 60)
        seconds = self.start_time % 60
        return f"{minutes:02d}:{seconds:05.2f}"
    
    @property
    def end_formatted(self):
        """Format end time as MM:SS."""
        minutes = int(self.end_time // 60)
        seconds = self.end_time % 60
        return f"{minutes:02d}:{seconds:05.2f}"
    
    @property
    def duration(self):
        """Duration in seconds."""
        return self.end_time - self.start_time


class AuditLog(models.Model):
    """
    Audit trail for all platform actions.
    Tracks uploads, processing, access, and errors.
    """
    
    ACTION_CHOICES = [
        ('video_upload', 'Video Upload'),
        ('job_created', 'Job Created'),
        ('job_started', 'Job Started'),
        ('job_completed', 'Job Completed'),
        ('job_failed', 'Job Failed'),
        ('result_viewed', 'Result Viewed'),
        ('result_exported', 'Result Exported'),
        ('video_deleted', 'Video Deleted'),
        ('error', 'Error'),
    ]
    
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    video = models.ForeignKey(Video, on_delete=models.SET_NULL, null=True, blank=True)
    job = models.ForeignKey(AnalysisJob, on_delete=models.SET_NULL, null=True, blank=True)
    
    action = models.CharField(max_length=50, choices=ACTION_CHOICES)
    details = models.JSONField(default=dict, blank=True)
    
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    user_agent = models.CharField(max_length=500, blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-created_at']
        db_table = 'ai_platform_audit_log'
    
    def __str__(self):
        return f"{self.action} @ {self.created_at}"
    
    @classmethod
    def log(cls, action: str, video=None, job=None, details=None, request=None):
        """Convenience method to create audit log entry."""
        log_entry = cls(
            action=action,
            video=video,
            job=job,
            details=details or {}
        )
        
        if request:
            log_entry.ip_address = cls._get_client_ip(request)
            log_entry.user_agent = request.META.get('HTTP_USER_AGENT', '')[:500]
        
        log_entry.save()
        return log_entry
    
    @staticmethod
    def _get_client_ip(request):
        """Extract client IP from request."""
        x_forwarded_for = request.META.get('HTTP_X_FORWARDED_FOR')
        if x_forwarded_for:
            return x_forwarded_for.split(',')[0].strip()
        return request.META.get('REMOTE_ADDR')

