"""
Celery Configuration for AI Video Intelligence Platform
Background task processing for both pipelines
"""

import os
from celery import Celery

# Set default Django settings module
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'web.settings')

# Create Celery app
app = Celery('ai_video_platform')

# Load config from Django settings with CELERY_ prefix
app.config_from_object('django.conf:settings', namespace='CELERY')

# Auto-discover tasks from all installed apps
app.autodiscover_tasks(['ai_platform'])

# Celery configuration
app.conf.update(
    # Broker settings (Redis)
    broker_url=os.environ.get('CELERY_BROKER_URL', 'redis://localhost:6379/0'),
    result_backend=os.environ.get('CELERY_RESULT_BACKEND', 'redis://localhost:6379/0'),
    
    # Task settings
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    
    # Task execution settings
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    
    # Concurrency settings
    worker_prefetch_multiplier=1,
    worker_concurrency=2,  # Limit concurrent tasks (GPU memory)
    
    # Task time limits
    task_soft_time_limit=3600 * 10,  # 10 hours soft limit
    task_time_limit=3600 * 12,       # 12 hours hard limit
    
    # Result settings
    result_expires=86400 * 7,  # Keep results for 7 days
    
    # Task routing
    task_routes={
        'ai_platform.tasks.process_toxic_pipeline': {'queue': 'toxic'},
        'ai_platform.tasks.process_smoking_pipeline': {'queue': 'smoking'},
        'ai_platform.tasks.cleanup_old_files': {'queue': 'maintenance'},
    },
    
    # Beat schedule for periodic tasks
    beat_schedule={
        'cleanup-old-files': {
            'task': 'ai_platform.tasks.cleanup_old_files',
            'schedule': 86400,  # Daily
            'args': (7,),  # Keep files for 7 days
        },
    },
)


@app.task(bind=True)
def debug_task(self):
    """Debug task for testing Celery."""
    print(f'Request: {self.request!r}')
    return 'pong'

