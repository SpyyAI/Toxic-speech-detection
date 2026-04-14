"""
Django settings for AI Video Intelligence Platform
Unified platform supporting multiple AI analysis pipelines
"""

from pathlib import Path
import os

# Build paths
BASE_DIR = Path(__file__).resolve().parent.parent

# Security
SECRET_KEY = os.environ.get('DJANGO_SECRET_KEY', 'django-insecure-ai-platform-dev-key-change-in-production')
DEBUG = os.environ.get('DEBUG', 'True').lower() == 'true'
ALLOWED_HOSTS = os.environ.get('ALLOWED_HOSTS', '*').split(',')

# Application definition
INSTALLED_APPS = [
    'django.contrib.contenttypes',
    'django.contrib.staticfiles',
    'corsheaders',
    'web',
    'ai_platform',  # NEW: Core platform app
]

MIDDLEWARE = [
    'corsheaders.middleware.CorsMiddleware',
    'django.middleware.security.SecurityMiddleware',
    'django.middleware.common.CommonMiddleware',
]

ROOT_URLCONF = 'web.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'web' / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
            ],
        },
    },
]

WSGI_APPLICATION = 'web.wsgi.application'

# Database - SQLite for development, PostgreSQL for production
DATABASES = {
    'default': {
        'ENGINE': os.environ.get('DB_ENGINE', 'django.db.backends.sqlite3'),
        'NAME': os.environ.get('DB_NAME', BASE_DIR / 'db.sqlite3'),
        'USER': os.environ.get('DB_USER', ''),
        'PASSWORD': os.environ.get('DB_PASSWORD', ''),
        'HOST': os.environ.get('DB_HOST', ''),
        'PORT': os.environ.get('DB_PORT', ''),
    }
}

# Static files
STATIC_URL = '/static/'
STATICFILES_DIRS = [BASE_DIR / 'web' / 'static']

# Media files (uploads)
MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'uploads'

# CORS
CORS_ALLOW_ALL_ORIGINS = DEBUG
CORS_ALLOWED_ORIGINS = os.environ.get('CORS_ORIGINS', '').split(',') if not DEBUG else []

# File upload settings
FILE_UPLOAD_MAX_MEMORY_SIZE = 500 * 1024 * 1024  # 500MB
DATA_UPLOAD_MAX_MEMORY_SIZE = 500 * 1024 * 1024  # 500MB

# Platform directories
OUTPUT_DIR = BASE_DIR / 'outputs'
UPLOAD_DIR = BASE_DIR / 'uploads'
TEMP_DIR = BASE_DIR / 'temp'

# Create directories
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)

# ============================================
# TOXIC SPEECH DETECTION CONFIG
# ============================================
WHISPER_MODEL = os.environ.get('WHISPER_MODEL', 'base')
TOXIC_CONFIDENCE_THRESHOLD = float(os.environ.get('TOXIC_CONFIDENCE_THRESHOLD', '0.5'))
TOXIC_FUZZY_THRESHOLD = float(os.environ.get('TOXIC_FUZZY_THRESHOLD', '0.85'))

# ============================================
# SMOKING DETECTION CONFIG
# ============================================
SMOKING_SAMPLE_RATE = float(os.environ.get('SMOKING_SAMPLE_RATE', '1.0'))  # FPS
SMOKING_CONFIDENCE_THRESHOLD = float(os.environ.get('SMOKING_CONFIDENCE_THRESHOLD', '0.5'))
SMOKING_PERSON_MODEL = os.environ.get('SMOKING_PERSON_MODEL', 'yolov8n.pt')
SMOKING_CLASSIFIER_MODEL = os.environ.get('SMOKING_CLASSIFIER_MODEL', '')

# ============================================
# CELERY CONFIG (for background processing)
# ============================================
CELERY_BROKER_URL = os.environ.get('CELERY_BROKER_URL', 'redis://localhost:6379/0')
CELERY_RESULT_BACKEND = os.environ.get('CELERY_RESULT_BACKEND', 'redis://localhost:6379/0')
CELERY_ACCEPT_CONTENT = ['json']
CELERY_TASK_SERIALIZER = 'json'
CELERY_RESULT_SERIALIZER = 'json'
CELERY_TIMEZONE = 'UTC'

# ============================================
# PLATFORM CONFIG
# ============================================
PLATFORM_NAME = "AI Video Intelligence Platform"
PLATFORM_VERSION = "2.0"
MAX_VIDEO_DURATION = 8 * 60 * 60  # 8 hours in seconds
MAX_VIDEO_SIZE = 10 * 1024 * 1024 * 1024  # 10 GB

# Available pipelines
ENABLED_PIPELINES = {
    'toxic': {
        'name': 'Arabic Toxic Speech Detection',
        'description': 'Detects offensive language in Arabic audio',
        'icon': '🗣️',
        'enabled': True,
    },
    'smoking': {
        'name': 'Smoking Detection',
        'description': 'Detects smoking behavior in video frames',
        'icon': '🚬',
        'enabled': True,
    },
}

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# Logging
LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'verbose': {
            'format': '{levelname} {asctime} {module} {message}',
            'style': '{',
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'verbose',
        },
        'file': {
            'class': 'logging.FileHandler',
            'filename': BASE_DIR / 'logs' / 'platform.log',
            'formatter': 'verbose',
        },
    },
    'root': {
        'handlers': ['console'],
        'level': 'INFO',
    },
    'loggers': {
        'ai_platform': {
            'handlers': ['console', 'file'] if not DEBUG else ['console'],
            'level': 'DEBUG' if DEBUG else 'INFO',
            'propagate': False,
        },
    },
}

# Create logs directory
(BASE_DIR / 'logs').mkdir(parents=True, exist_ok=True)

