"""
Voice Activity Detection (VAD) Processor
Uses Silero VAD to split audio into speech segments
"""

import torch
import torchaudio
from typing import List, Dict, Tuple
import os


class VADProcessor:
    """
    Voice Activity Detection using Silero VAD.
    Splits audio into short speech segments for better Whisper accuracy.
    """
    
    def __init__(self, 
                 min_speech_duration: float = 0.5,
                 max_speech_duration: float = 3.0,
                 min_silence_duration: float = 0.3,
                 threshold: float = 0.5):
        """
        Initialize Silero VAD.
        
        Args:
            min_speech_duration: Minimum speech segment length (seconds)
            max_speech_duration: Maximum speech segment length (seconds)
            min_silence_duration: Minimum silence to split segments
            threshold: VAD sensitivity threshold
        """
        self.min_speech_duration = min_speech_duration
        self.max_speech_duration = max_speech_duration
        self.min_silence_duration = min_silence_duration
        self.threshold = threshold
        
        print("[VAD] Loading Silero VAD model...")
        self.model, self.utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        
        (self.get_speech_timestamps,
         self.save_audio,
         self.read_audio,
         self.VADIterator,
         self.collect_chunks) = self.utils
        
        print("[VAD] ✓ Silero VAD loaded")
    
    def get_speech_segments(self, audio_path: str) -> List[Dict]:
        """
        Detect speech segments in audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            List of segments with start/end times
        """
        print(f"[VAD] Analyzing: {audio_path}")
        
        # Load audio at 16kHz (required by Silero)
        wav = self.read_audio(audio_path, sampling_rate=16000)
        
        # Get speech timestamps
        speech_timestamps = self.get_speech_timestamps(
            wav, 
            self.model,
            threshold=self.threshold,
            min_speech_duration_ms=int(self.min_speech_duration * 1000),
            max_speech_duration_s=self.max_speech_duration,
            min_silence_duration_ms=int(self.min_silence_duration * 1000),
            sampling_rate=16000
        )
        
        # Convert to seconds
        segments = []
        for ts in speech_timestamps:
            start_sec = ts['start'] / 16000
            end_sec = ts['end'] / 16000
            duration = end_sec - start_sec
            
            segments.append({
                'start': start_sec,
                'end': end_sec,
                'duration': duration
            })
        
        print(f"[VAD] ✓ Found {len(segments)} speech segments")
        return segments
    
    def extract_segment_audio(self, 
                              audio_path: str, 
                              segment: Dict, 
                              output_dir: str) -> str:
        """
        Extract a single audio segment to a file.
        
        Args:
            audio_path: Source audio file
            segment: Segment dict with start/end
            output_dir: Output directory
            
        Returns:
            Path to extracted segment audio
        """
        import subprocess
        
        os.makedirs(output_dir, exist_ok=True)
        
        start = segment['start']
        duration = segment['end'] - segment['start']
        output_path = os.path.join(
            output_dir, 
            f"segment_{start:.2f}_{segment['end']:.2f}.wav"
        )
        
        cmd = [
            'ffmpeg', '-y',
            '-i', audio_path,
            '-ss', str(start),
            '-t', str(duration),
            '-acodec', 'pcm_s16le',
            '-ar', '16000',
            '-ac', '1',
            output_path
        ]
        
        subprocess.run(cmd, capture_output=True)
        return output_path





