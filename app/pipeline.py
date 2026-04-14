"""
Arabic Toxic Speech Detection Pipeline
Simple pipeline: Video → Audio → Whisper → Detection → Results
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime

from .audio_extractor import extract_audio
from .transcriber import ArabicTranscriber, format_timestamp
from .offensive_detector import HybridOffensiveDetector


class ToxicSpeechPipeline:
    """
    End-to-end pipeline for Arabic toxic speech detection.
    Fast mode with base Whisper model.
    """
    
    def __init__(
        self,
        whisper_model: str = "base",
        fuzzy_threshold: float = 0.70,
        output_dir: str = "outputs",
        **kwargs  # تجاهل أي معاملات إضافية
    ):
        """
        Initialize pipeline components.
        
        Args:
            whisper_model: Whisper model size (base for speed)
            fuzzy_threshold: Similarity threshold for fuzzy matching
            output_dir: Directory for output files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.whisper_model = whisper_model
        self.fuzzy_threshold = fuzzy_threshold
        
        print("=" * 50)
        print("[Pipeline] Starting Arabic Toxic Speech Detection")
        print("=" * 50)
        
        # Initialize transcriber (simple mode)
        self.transcriber = ArabicTranscriber(model_size=whisper_model)
        
        # Initialize detector
        self.detector = HybridOffensiveDetector(
            use_ml_model=False,  # Fuzzy only for speed
            fuzzy_threshold=fuzzy_threshold
        )
        
        print("[Pipeline] ✓ Ready")
        print("=" * 50)
    
    def process_video(
        self,
        video_path: str,
        save_json: bool = True,
        include_all_segments: bool = True,
        cleanup_audio: bool = True
    ) -> Dict[str, Any]:
        """
        Process video file.
        
        Pipeline:
        1. Extract audio from video
        2. Transcribe with Whisper
        3. Detect offensive content
        4. Return results
        """
        video_path = Path(video_path)
        video_name = video_path.name
        
        print(f"\n[Processing] {video_name}")
        
        # === Step 1: Extract Audio ===
        print("[1/3] Extracting audio...")
        audio_path = self.output_dir / f"{video_path.stem}_audio.wav"
        extract_audio(str(video_path), str(audio_path))
        
        # === Step 2: Transcribe ===
        print("[2/3] Transcribing Arabic...")
        segments = self.transcriber.get_segments(str(audio_path))
        print(f"  → {len(segments)} segments found")
        
        # Print what was transcribed
        for seg in segments:
            print(f"  [{seg['start']:.1f}s] {seg['text']}")
        
        # === Step 3: Detect Offensive ===
        print("[3/3] Detecting offensive content...")
        analyzed = self.detector.analyze_segments(segments)
        
        offensive_count = sum(1 for s in analyzed if s['is_offensive'])
        print(f"  → {offensive_count} offensive segments")
        
        # Filter results
        results = self.detector.filter_offensive(
            analyzed, 
            include_all=include_all_segments
        )
        
        output = self._format_output(
            video_name, 
            results, 
            len(segments), 
            offensive_count
        )
        
        # Save JSON
        if save_json:
            json_path = self._save_json(video_path.stem, output)
            print(f"[Output] {json_path}")
        
        # Cleanup
        if cleanup_audio and audio_path.exists():
            os.remove(audio_path)
        
        print(f"[Done] {offensive_count}/{len(segments)} offensive\n")
        
        return output
    
    def _format_output(
        self, 
        video_name: str, 
        results: List[Dict],
        total_segments: int,
        offensive_count: int
    ) -> Dict[str, Any]:
        """Format results to structured JSON output."""
        formatted_results = []
        
        for r in results:
            formatted_results.append({
                "start": format_timestamp(r["start"]),
                "end": format_timestamp(r["end"]),
                "start_seconds": round(r["start"], 2),
                "end_seconds": round(r["end"], 2),
                "text": r.get("text", ""),
                "raw_text": r.get("text", ""),
                "normalized_text": r.get("normalized_text", ""),
                "matched_words": r.get("matched_words", []),
                "toxic_words": r.get("matched_words", []),
                "label": r["label"],
                "confidence": r["confidence"],
                "severity": r.get("severity"),
                "detection_methods": r.get("detection_methods", []),
                "ml_score": r.get("ml_score", 0),
                "fuzzy_score": r.get("fuzzy_score", 0)
            })
        
        return {
            "video": video_name,
            "processed_at": datetime.now().isoformat(),
            "pipeline_version": "2.1-fast",
            "total_segments": total_segments,
            "offensive_count": offensive_count,
            "detection_config": {
                "whisper_model": self.whisper_model,
                "fuzzy_threshold": self.fuzzy_threshold
            },
            "results": formatted_results
        }
    
    def _save_json(self, video_stem: str, output: dict) -> str:
        """Save output to JSON file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = self.output_dir / f"{video_stem}_results_{timestamp}.json"
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        
        return str(json_path)


def run_pipeline(
    video_path: str,
    whisper_model: str = "base",
    output_dir: str = "outputs",
    include_all: bool = True
) -> Dict[str, Any]:
    """
    Convenience function to run the full pipeline.
    """
    pipeline = ToxicSpeechPipeline(
        whisper_model=whisper_model,
        output_dir=output_dir
    )
    
    return pipeline.process_video(
        video_path,
        include_all_segments=include_all
    )
