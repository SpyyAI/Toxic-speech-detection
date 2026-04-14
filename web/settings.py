"""
Django settings for ZATCA Toxic Speech Detection Web App
"""

from pathlib import Path
import os

# Build paths
BASE_DIR = Path(__file__).resolve().parent.parent

# Security
SECRET_KEY = 'django-insecure-zatca-toxic-speech-detection-dev-key-change-in-production'
DEBUG = True
ALLOWED_HOSTS = ['*']

# Application definition
INSTALLED_APPS = [
    'django.contrib.contenttypes',
    'django.contrib.staticfiles',
    'corsheaders',
    'web',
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

# Database (not needed for this app)
DATABASES = {}

# Static files
STATIC_URL = '/static/'
STATICFILES_DIRS = [BASE_DIR / 'web' / 'static']

# Media files (uploads)
MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'uploads'

# CORS
CORS_ALLOW_ALL_ORIGINS = True

# File upload settings
FILE_UPLOAD_MAX_MEMORY_SIZE = 500 * 1024 * 1024  # 500MB
DATA_UPLOAD_MAX_MEMORY_SIZE = 500 * 1024 * 1024  # 500MB

# Output directory
OUTPUT_DIR = BASE_DIR / 'outputs'

# Default Whisper model - MUST be 'large' for accurate Arabic!
# tiny/base/small/medium = NOT ACCURATE for Arabic
# large = REQUIRED for Arabic accuracy
WHISPER_MODEL = os.environ.get('WHISPER_MODEL', 'large')

# Confidence threshold
CONFIDENCE_THRESHOLD = float(os.environ.get('CONFIDENCE_THRESHOLD', '0.5'))

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'



