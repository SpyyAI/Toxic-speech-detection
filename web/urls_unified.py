"""
URL Configuration for AI Video Intelligence Platform
"""

from django.urls import path
from . import views_unified as views

urlpatterns = [
    # Main pages
    path('', views.index, name='index'),
    path('toxic/', views.toxic_dashboard, name='toxic_dashboard'),
    path('toxic/<str:video_id>/', views.toxic_dashboard, name='toxic_dashboard_video'),
    path('smoking/', views.smoking_dashboard, name='smoking_dashboard'),
    path('smoking/<str:video_id>/', views.smoking_dashboard, name='smoking_dashboard_video'),
    path('videos/', views.all_videos, name='all_videos'),
    
    # API endpoints
    path('api/analyze/', views.analyze_video, name='analyze_video'),
    path('api/status/<str:task_id>/', views.get_status, name='get_status'),
    path('api/results/toxic/<str:task_id>/', views.get_toxic_results, name='get_toxic_results'),
    path('api/results/smoking/<str:task_id>/', views.get_smoking_results, name='get_smoking_results'),
]

