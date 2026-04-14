"""
Arabic Speech Transcription Module
Whisper transcription for Arabic with anti-hallucination protection
"""

import whisper
import torch
from typing import List, Dict, Any
from collections import Counter


class ArabicTranscriber:
    """
    Arabic speech transcriber using Whisper.
    Includes hallucination detection and prevention.
    """
    
    def __init__(self, model_size: str = "base"):
        """
        Initialize Whisper model.
        
        Args:
            model_size: Whisper model size (base, small, medium, large)
        """
        self.model_size = model_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"[Transcriber] Loading Whisper {model_size} on {self.device}...")
        self.model = whisper.load_model(model_size, device=self.device)
        print(f"[Transcriber] ✓ Ready")
    
    def _detect_hallucination(self, segments: List[Dict]) -> bool:
        """
        Detect if Whisper is hallucinating (repeating same text).
        Returns True if hallucination detected.
        """
        if len(segments) < 5:
            return False
        
        # Count repeated texts
        texts = [s['text'].strip() for s in segments]
        counter = Counter(texts)
        most_common = counter.most_common(1)
        
        if most_common:
            text, count = most_common[0]
            # If same text appears more than 50% of the time, it's hallucination
            if count > len(segments) * 0.5:
                print(f"[Transcriber] ⚠️ Hallucination detected: '{text[:50]}...' repeated {count}/{len(segments)} times")
                return True
        
        return False
    
    def _filter_hallucinated_segments(self, segments: List[Dict]) -> List[Dict]:
        """
        Remove hallucinated (repeated) segments, keep unique ones.
        """
        if len(segments) < 3:
            return segments
        
        # Find the most repeated text (likely hallucination)
        texts = [s['text'].strip() for s in segments]
        counter = Counter(texts)
        most_common = counter.most_common(1)
        
        if not most_common:
            return segments
        
        hallucinated_text, count = most_common[0]
        
        # If more than 40% repetition, filter it out
        if count > len(segments) * 0.4:
            filtered = [s for s in segments if s['text'].strip() != hallucinated_text]
            print(f"[Transcriber] Filtered {count} hallucinated segments, kept {len(filtered)}")
            return filtered
        
        return segments
    
    def transcribe(self, audio_path: str) -> Dict[str, Any]:
        """
        Transcribe audio file with hallucination protection.
        """
        print(f"[Transcriber] Processing: {audio_path}")
        
        # First attempt with standard settings
        result = self.model.transcribe(
            audio_path,
            language="ar",
            task="transcribe",
            temperature=0.0,
            condition_on_previous_text=False,
            fp16=False,
            verbose=False,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
            logprob_threshold=-1.0,
            initial_prompt="هذا تسجيل صوتي باللهجة السعودية الخليجية. قد يحتوي على شتائم مثل: يا كلب، يا حمار، غبي، حقير، تافه، وقح، خنزير، حيوان.",
        )
        
        segments = []
        for seg in result.get('segments', []):
            text = seg.get('text', '').strip()
            if text:
                segments.append({
                    'start': seg['start'],
                    'end': seg['end'],
                    'text': text
                })
        
        # Check for hallucination
        if self._detect_hallucination(segments):
            print(f"[Transcriber] Retrying with different settings...")
            
            # Retry with temperature variation to break the loop
            result = self.model.transcribe(
                audio_path,
                language="ar",
                task="transcribe",
                temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),  # Temperature fallback
                condition_on_previous_text=False,
                fp16=False,
                verbose=False,
                no_speech_threshold=0.5,
                compression_ratio_threshold=1.8,  # Stricter
                logprob_threshold=-0.5,  # Stricter
                initial_prompt="تسجيل صوتي عربي. شتائم: كلب، حمار، غبي، حقير، خنزير.",
            )
            
            segments = []
            for seg in result.get('segments', []):
                text = seg.get('text', '').strip()
                if text:
                    segments.append({
                        'start': seg['start'],
                        'end': seg['end'],
                        'text': text
                    })
            
            # If still hallucinating, filter out repeated segments
            if self._detect_hallucination(segments):
                segments = self._filter_hallucinated_segments(segments)
        
        full_text = ' '.join(s['text'] for s in segments)
        print(f"[Transcriber] ✓ {len(segments)} segments | Text: {full_text[:80]}...")
        
        return {
            'text': full_text,
            'segments': segments,
            'language': 'ar'
        }
    
    def get_segments(self, audio_path: str, language: str = "ar") -> List[Dict[str, Any]]:
        """Get transcript segments with timestamps."""
        result = self.transcribe(audio_path)
        return result.get('segments', [])


def format_timestamp(seconds: float) -> str:
    """Format seconds to MM:SS.ms format."""
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes:02d}:{secs:05.2f}"
