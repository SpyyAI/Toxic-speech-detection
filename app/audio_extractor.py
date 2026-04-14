"""
Audio Extractor Module
Extracts audio from video files using ffmpeg
"""

import subprocess
import os
from pathlib import Path


def extract_audio(video_path: str, output_path: str = None) -> str:
    """
    Extract audio from video file using ffmpeg.
    
    Args:
        video_path: Path to input video file (.mp4)
        output_path: Optional output path for audio file
        
    Returns:
        Path to extracted audio file (.wav)
    """
    video_path = Path(video_path)
    
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    # Default output path: same name with .wav extension
    if output_path is None:
        output_path = video_path.with_suffix('.wav')
    else:
        output_path = Path(output_path)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # ffmpeg command to extract audio
    # Enhanced filters for re-encoded audio (from iMovie, etc.)
    audio_filters = ','.join([
        'aresample=async=1',           # Fix audio sync issues
        'highpass=f=80',               # Remove very low frequencies
        'lowpass=f=8000',              # Keep speech frequencies
        'dynaudnorm=p=0.9:s=5',        # Normalize audio dynamically
        'volume=1.5',                  # Boost volume
        'silenceremove=start_periods=1:start_silence=0.1:start_threshold=-50dB'  # Remove leading silence
    ])
    
    cmd = [
        'ffmpeg',
        '-i', str(video_path),
        '-vn',
        '-acodec', 'pcm_s16le',
        '-ar', '16000',
        '-ac', '1',
        '-af', audio_filters,
        '-y',
        str(output_path)
    ]
    
    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg error: {e.stderr}")
    except FileNotFoundError:
        raise RuntimeError("ffmpeg not found. Please install ffmpeg.")
    
    return str(output_path)


def get_video_duration(video_path: str) -> float:
    """
    Get duration of video file in seconds.
    
    Args:
        video_path: Path to video file
        
    Returns:
        Duration in seconds
    """
    cmd = [
        'ffprobe',
        '-v', 'error',
        '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        str(video_path)
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        return float(result.stdout.strip())
    except (subprocess.CalledProcessError, ValueError) as e:
        raise RuntimeError(f"Could not get video duration: {e}")




