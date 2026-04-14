"""
Frame Extraction Module for Smoking Detection
Efficiently extracts frames from long videos (up to 8 hours)
"""

import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Generator, Optional, Callable
import shutil


class FrameExtractor:
    """
    Extracts frames from video files using FFmpeg.
    Optimized for long videos with configurable sampling.
    """
    
    def __init__(self, temp_dir: str = None):
        """
        Initialize frame extractor.
        
        Args:
            temp_dir: Directory for temporary frame storage
        """
        self.temp_dir = Path(temp_dir) if temp_dir else Path(tempfile.gettempdir()) / 'smoking_frames'
        self.temp_dir.mkdir(parents=True, exist_ok=True)
    
    def get_video_info(self, video_path: str) -> Dict:
        """
        Get video metadata using ffprobe.
        
        Returns:
            Dict with duration, fps, width, height, total_frames
        """
        cmd = [
            'ffprobe',
            '-v', 'quiet',
            '-print_format', 'json',
            '-show_format',
            '-show_streams',
            video_path
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            import json
            data = json.loads(result.stdout)
            
            format_info = data.get('format', {})
            duration = float(format_info.get('duration', 0))
            
            # Find video stream
            for stream in data.get('streams', []):
                if stream.get('codec_type') == 'video':
                    width = stream.get('width', 0)
                    height = stream.get('height', 0)
                    
                    # Parse FPS
                    fps_str = stream.get('r_frame_rate', '30/1')
                    if '/' in fps_str:
                        num, den = fps_str.split('/')
                        fps = float(num) / float(den) if float(den) > 0 else 30
                    else:
                        fps = float(fps_str)
                    
                    return {
                        'duration': duration,
                        'fps': fps,
                        'width': width,
                        'height': height,
                        'total_frames': int(duration * fps)
                    }
            
            return {'duration': duration, 'fps': 30, 'width': 0, 'height': 0, 'total_frames': int(duration * 30)}
            
        except Exception as e:
            print(f"[FrameExtractor] Error getting video info: {e}")
            return {'duration': 0, 'fps': 30, 'width': 0, 'height': 0, 'total_frames': 0}
    
    def extract_frames_at_rate(
        self,
        video_path: str,
        output_dir: str,
        fps: float = 1.0,
        max_frames: int = None,
        start_time: float = 0,
        duration: float = None,
        progress_callback: Callable[[int, int], None] = None
    ) -> List[Dict]:
        """
        Extract frames at specified rate.
        
        Args:
            video_path: Path to video file
            output_dir: Directory to save frames
            fps: Frames per second to extract (default: 1 fps)
            max_frames: Maximum number of frames to extract
            start_time: Start time in seconds
            duration: Duration to process in seconds
            progress_callback: Callback(current_frame, total_frames)
            
        Returns:
            List of dicts with frame_path, timestamp
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Get video info
        video_info = self.get_video_info(video_path)
        video_duration = duration or video_info['duration']
        
        # Calculate expected frames
        expected_frames = int(video_duration * fps)
        if max_frames:
            expected_frames = min(expected_frames, max_frames)
        
        # Build FFmpeg command
        cmd = [
            'ffmpeg',
            '-y',
            '-i', video_path,
        ]
        
        if start_time > 0:
            cmd.extend(['-ss', str(start_time)])
        
        if duration:
            cmd.extend(['-t', str(duration)])
        
        cmd.extend([
            '-vf', f'fps={fps}',
            '-frame_pts', '1',
            '-q:v', '2',  # High quality JPEG
            str(output_path / 'frame_%06d.jpg')
        ])
        
        if max_frames:
            cmd.extend(['-frames:v', str(max_frames)])
        
        print(f"[FrameExtractor] Extracting frames at {fps} fps...")
        
        try:
            # Run FFmpeg
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            _, stderr = process.communicate()
            
            if process.returncode != 0:
                print(f"[FrameExtractor] FFmpeg error: {stderr}")
            
        except Exception as e:
            print(f"[FrameExtractor] Error: {e}")
            return []
        
        # Collect extracted frames
        frames = []
        frame_files = sorted(output_path.glob('frame_*.jpg'))
        
        for i, frame_path in enumerate(frame_files):
            timestamp = (start_time + i) / fps if fps > 0 else start_time + i
            frames.append({
                'frame_path': str(frame_path),
                'frame_index': i,
                'timestamp': timestamp
            })
            
            if progress_callback and i % 100 == 0:
                progress_callback(i, len(frame_files))
        
        print(f"[FrameExtractor] ✓ Extracted {len(frames)} frames")
        return frames
    
    def extract_frames_batch(
        self,
        video_path: str,
        timestamps: List[float],
        output_dir: str
    ) -> List[Dict]:
        """
        Extract frames at specific timestamps.
        
        Args:
            video_path: Path to video file
            timestamps: List of timestamps in seconds
            output_dir: Directory to save frames
            
        Returns:
            List of dicts with frame_path, timestamp
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        frames = []
        
        for i, ts in enumerate(timestamps):
            frame_file = output_path / f'frame_{i:06d}_{ts:.2f}.jpg'
            
            cmd = [
                'ffmpeg',
                '-y',
                '-ss', str(ts),
                '-i', video_path,
                '-frames:v', '1',
                '-q:v', '2',
                str(frame_file)
            ]
            
            try:
                subprocess.run(cmd, capture_output=True, check=True)
                
                if frame_file.exists():
                    frames.append({
                        'frame_path': str(frame_file),
                        'frame_index': i,
                        'timestamp': ts
                    })
            except Exception as e:
                print(f"[FrameExtractor] Error at {ts}s: {e}")
        
        return frames
    
    def extract_frames_generator(
        self,
        video_path: str,
        fps: float = 1.0,
        batch_size: int = 100
    ) -> Generator[List[Dict], None, None]:
        """
        Generator that yields batches of frames.
        Memory-efficient for very long videos.
        
        Args:
            video_path: Path to video file
            fps: Frames per second to extract
            batch_size: Number of frames per batch
            
        Yields:
            List of frame dicts per batch
        """
        video_info = self.get_video_info(video_path)
        duration = video_info['duration']
        
        current_time = 0
        batch_num = 0
        
        while current_time < duration:
            # Create batch directory
            batch_dir = self.temp_dir / f'batch_{batch_num:04d}'
            batch_dir.mkdir(parents=True, exist_ok=True)
            
            # Calculate batch duration
            batch_duration = batch_size / fps
            
            # Extract batch
            frames = self.extract_frames_at_rate(
                video_path,
                str(batch_dir),
                fps=fps,
                max_frames=batch_size,
                start_time=current_time,
                duration=min(batch_duration, duration - current_time)
            )
            
            if frames:
                # Adjust timestamps
                for frame in frames:
                    frame['timestamp'] = current_time + frame['frame_index'] / fps
                
                yield frames
            
            # Clean up batch
            shutil.rmtree(batch_dir, ignore_errors=True)
            
            current_time += batch_duration
            batch_num += 1
    
    def cleanup(self):
        """Remove all temporary files."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            self.temp_dir.mkdir(parents=True, exist_ok=True)

