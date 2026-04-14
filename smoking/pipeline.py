"""
Smoking Detection Pipeline
Full pipeline for detecting smoking in long videos (up to 8 hours)
"""

import os
import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Callable


class SmokingDetectionPipeline:
    """
    End-to-end pipeline for smoking detection in videos.
    
    Pipeline Steps:
    1. Frame extraction (intelligent sampling)
    2. Person detection
    3. Smoking classification
    4. Temporal aggregation (group consecutive detections)
    5. Results generation
    """
    
    def __init__(
        self,
        output_dir: str = "outputs/smoking",
        sample_rate: float = 1.0,
        confidence_threshold: float = 0.5,
        person_model: str = 'yolov8n.pt',
        smoking_model: str = None,
        event_gap_threshold: float = 5.0,
        temp_dir: str = None
    ):
        """
        Initialize smoking detection pipeline.
        
        Args:
            output_dir: Directory for results
            sample_rate: Frames per second to analyze
            confidence_threshold: Minimum confidence for detection
            person_model: YOLO model for person detection
            smoking_model: Model for smoking classification
            event_gap_threshold: Max seconds between detections to group as event
            temp_dir: Directory for temporary files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.sample_rate = sample_rate
        self.confidence_threshold = confidence_threshold
        self.event_gap_threshold = event_gap_threshold
        
        # Lazy initialization
        self._frame_extractor = None
        self._detector = None
        
        self.person_model = person_model
        self.smoking_model = smoking_model
        self.temp_dir = temp_dir
        
        print("=" * 50)
        print("[Pipeline] Smoking Detection Pipeline")
        print(f"[Pipeline] Sample rate: {sample_rate} fps")
        print(f"[Pipeline] Confidence threshold: {confidence_threshold}")
        print("=" * 50)
    
    @property
    def frame_extractor(self):
        """Lazy load frame extractor."""
        if self._frame_extractor is None:
            from .frame_extractor import FrameExtractor
            self._frame_extractor = FrameExtractor(temp_dir=self.temp_dir)
        return self._frame_extractor
    
    @property
    def detector(self):
        """Lazy load smoking detector."""
        if self._detector is None:
            from .smoking_detector import SmokingDetector
            self._detector = SmokingDetector(
                person_model=self.person_model,
                smoking_model=self.smoking_model,
                confidence_threshold=self.confidence_threshold
            )
        return self._detector
    
    def process_video(
        self,
        video_path: str,
        video_id: str = None,
        save_json: bool = True,
        save_thumbnails: bool = True,
        progress_callback: Callable[[int, str], None] = None
    ) -> Dict[str, Any]:
        """
        Process video file for smoking detection.
        
        Args:
            video_path: Path to video file
            video_id: Unique identifier for results
            save_json: Save results to JSON file
            save_thumbnails: Save frame thumbnails for detections
            progress_callback: Callback(progress_percent, message)
            
        Returns:
            Dict with detection results
        """
        video_path = Path(video_path)
        video_name = video_path.name
        video_id = video_id or video_path.stem
        
        print(f"\n[Processing] {video_name}")
        
        # Create temp directory for this video
        temp_frames_dir = Path(self.temp_dir or 'temp') / f'smoking_{video_id}'
        temp_frames_dir.mkdir(parents=True, exist_ok=True)
        
        # Create thumbnails directory
        thumbnails_dir = self.output_dir / 'thumbnails' / video_id
        if save_thumbnails:
            thumbnails_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # === Step 1: Get Video Info ===
            if progress_callback:
                progress_callback(10, "Analyzing video...")
            
            video_info = self.frame_extractor.get_video_info(str(video_path))
            duration = video_info['duration']
            
            print(f"[1/4] Video duration: {duration:.1f}s ({duration/3600:.2f} hours)")
            
            # Calculate expected frames
            expected_frames = int(duration * self.sample_rate)
            print(f"[1/4] Expected frames: {expected_frames}")
            
            # === Step 2: Extract Frames ===
            if progress_callback:
                progress_callback(15, "Extracting frames...")
            
            print(f"[2/4] Extracting frames at {self.sample_rate} fps...")
            
            def frame_progress(current, total):
                if progress_callback and total > 0:
                    pct = 15 + int((current / total) * 30)
                    progress_callback(pct, f"Extracting frames: {current}/{total}")
            
            frames = self.frame_extractor.extract_frames_at_rate(
                str(video_path),
                str(temp_frames_dir),
                fps=self.sample_rate,
                progress_callback=frame_progress
            )
            
            print(f"[2/4] ✓ Extracted {len(frames)} frames")
            
            # === Step 3: Detect Smoking ===
            if progress_callback:
                progress_callback(50, "Detecting smoking...")
            
            print(f"[3/4] Running smoking detection...")
            
            import cv2
            
            all_detections = []
            smoking_frames = []
            detection_method = "unknown"
            
            for i, frame_info in enumerate(frames):
                frame = self._load_frame(frame_info['frame_path'])
                result = self.detector.detect_smoking_in_frame(frame, draw_boxes=True)
                result['timestamp'] = frame_info['timestamp']
                result['frame_index'] = i
                
                # Track detection method from first result
                if i == 0:
                    detection_method = result.get('detection_method', 'unknown')
                    print(f"[3/4] Using detection method: {detection_method}")
                
                all_detections.append(result)
                
                if result['smoking_detected']:
                    # Save annotated frame for thumbnail
                    annotated_path = None
                    if result.get('annotated_frame') is not None and save_thumbnails:
                        annotated_filename = f"annotated_frame_{i:06d}.jpg"
                        annotated_path = str(temp_frames_dir / annotated_filename)
                        cv2.imwrite(annotated_path, result['annotated_frame'])
                    
                    smoking_frames.append({
                        'timestamp': frame_info['timestamp'],
                        'frame_path': frame_info['frame_path'],
                        'annotated_frame_path': annotated_path,
                        'confidence': result['max_confidence'],
                        'persons_count': result['persons_count'],
                        'detections': result['detections']
                    })
                
                # Update progress
                if progress_callback and i % 50 == 0:
                    pct = 50 + int((i / len(frames)) * 35)
                    progress_callback(pct, f"Analyzing frame {i}/{len(frames)}")
            
            print(f"[3/4] ✓ Found {len(smoking_frames)} frames with smoking")
            
            # === Step 4: Aggregate into Events ===
            if progress_callback:
                progress_callback(85, "Aggregating events...")
            
            print(f"[4/4] Aggregating smoking events...")
            
            events = self._aggregate_events(smoking_frames)
            
            print(f"[4/4] ✓ {len(events)} smoking events detected")
            
            # === Save Thumbnails ===
            if save_thumbnails and events:
                for event in events:
                    self._save_event_thumbnail(
                        event,
                        thumbnails_dir,
                        video_id
                    )
            
            # === Format Output ===
            output = self._format_output(
                video_name,
                video_info,
                len(frames),
                len([d for d in all_detections if d.get('persons_count', 0) > 0]),
                events,
                detection_method=detection_method
            )
            
            # Save JSON
            result_path = ""
            if save_json:
                result_path = self._save_json(video_id, output)
                output['result_path'] = result_path
                print(f"[Output] {result_path}")
            
            if progress_callback:
                progress_callback(100, "Complete")
            
            print(f"[Done] {len(events)} smoking events detected\n")
            
            return output
            
        finally:
            # Cleanup temp frames
            if temp_frames_dir.exists():
                shutil.rmtree(temp_frames_dir, ignore_errors=True)
    
    def _load_frame(self, frame_path: str):
        """Load frame from file."""
        import cv2
        return cv2.imread(frame_path)
    
    def _aggregate_events(self, smoking_frames: List[Dict]) -> List[Dict]:
        """
        Aggregate consecutive smoking detections into events.
        
        Groups frames that are within event_gap_threshold seconds of each other.
        """
        if not smoking_frames:
            return []
        
        # Sort by timestamp
        sorted_frames = sorted(smoking_frames, key=lambda x: x['timestamp'])
        
        events = []
        current_event = None
        
        for frame in sorted_frames:
            # Build frame data with all needed fields
            frame_data = {
                'timestamp': frame['timestamp'],
                'frame_path': frame['frame_path'],
                'annotated_frame_path': frame.get('annotated_frame_path'),
                'confidence': frame['confidence'],
                'persons_count': frame.get('persons_count', 0),
                'detections': frame.get('detections', [])
            }
            
            if current_event is None:
                # Start new event
                current_event = {
                    'start_timestamp': frame['timestamp'],
                    'end_timestamp': frame['timestamp'],
                    'frames': [frame_data],
                    'max_confidence': frame['confidence'],
                    'total_confidence': frame['confidence']
                }
            elif frame['timestamp'] - current_event['end_timestamp'] <= self.event_gap_threshold:
                # Extend current event
                current_event['end_timestamp'] = frame['timestamp']
                current_event['frames'].append(frame_data)
                current_event['max_confidence'] = max(
                    current_event['max_confidence'],
                    frame['confidence']
                )
                current_event['total_confidence'] += frame['confidence']
            else:
                # Save current event and start new one
                events.append(self._finalize_event(current_event, len(events) + 1))
                current_event = {
                    'start_timestamp': frame['timestamp'],
                    'end_timestamp': frame['timestamp'],
                    'frames': [frame_data],
                    'max_confidence': frame['confidence'],
                    'total_confidence': frame['confidence']
                }
        
        # Don't forget last event
        if current_event:
            events.append(self._finalize_event(current_event, len(events) + 1))
        
        return events
    
    def _finalize_event(self, event: Dict, event_id: int) -> Dict:
        """Finalize event with computed fields."""
        frames = event['frames']
        duration = event['end_timestamp'] - event['start_timestamp']
        
        # Ensure minimum duration (at least 1 frame duration)
        if duration < 1:
            duration = 1.0 / self.sample_rate
            event['end_timestamp'] = event['start_timestamp'] + duration
        
        avg_confidence = event['total_confidence'] / len(frames) if frames else 0
        
        # SMOKING DETECTED = ALWAYS HIGH SEVERITY
        # Smoking is a serious violation - if detected, it's high risk
        # The confidence just indicates how sure the model is, not the severity
        severity = 'high'  # Always high for smoking detection
        
        # Get best frame for thumbnail (prefer annotated frame)
        best_frame = max(frames, key=lambda x: x['confidence'])
        
        # Use annotated frame path if available, otherwise original
        thumbnail_path = best_frame.get('annotated_frame_path') or best_frame['frame_path']
        
        return {
            'event_id': event_id,
            'start': self._format_timestamp(event['start_timestamp']),
            'end': self._format_timestamp(event['end_timestamp']),
            'start_seconds': round(event['start_timestamp'], 2),
            'end_seconds': round(event['end_timestamp'], 2),
            'duration_seconds': round(duration, 2),
            'confidence': round(avg_confidence, 4),
            'max_confidence': round(event['max_confidence'], 4),
            'severity': severity,
            'frame_count': len(frames),
            'thumbnail_timestamp': best_frame['timestamp'],
            'thumbnail_frame_path': thumbnail_path,
            'original_frame_path': best_frame['frame_path'],
            'persons_detected': best_frame.get('persons_count', 0),
            'detections': best_frame.get('detections', [])
        }
    
    def _save_event_thumbnail(self, event: Dict, thumbnails_dir: Path, video_id: str):
        """Save thumbnail for event."""
        import cv2
        
        try:
            frame = cv2.imread(event['thumbnail_frame_path'])
            if frame is not None:
                thumb_filename = f"event_{event['event_id']:03d}_{video_id}.jpg"
                thumb_path = thumbnails_dir / thumb_filename
                cv2.imwrite(str(thumb_path), frame)
                event['thumbnail'] = str(thumb_path)
        except Exception as e:
            print(f"[Pipeline] Error saving thumbnail: {e}")
    
    def _format_output(
        self,
        video_name: str,
        video_info: Dict,
        total_frames: int,
        frames_with_persons: int,
        events: List[Dict],
        detection_method: str = "unknown"
    ) -> Dict[str, Any]:
        """Format results to structured JSON output."""
        
        # Calculate total smoking duration
        total_smoking_duration = sum(e['duration_seconds'] for e in events)
        
        # Determine model name
        if detection_method == "yolov8_trained":
            model_name = "yolov8n_smoking_detection (HuggingFace)"
        else:
            model_name = self.smoking_model or "heuristic"
        
        return {
            "video": video_name,
            "processed_at": datetime.now().isoformat(),
            "pipeline": "smoking_detection",
            "pipeline_version": "2.0",
            "video_duration_seconds": video_info.get('duration', 0),
            "video_resolution": f"{video_info.get('width', 0)}x{video_info.get('height', 0)}",
            "sample_rate_fps": self.sample_rate,
            "total_frames_analyzed": total_frames,
            "frames_with_persons": frames_with_persons,
            "smoking_events_count": len(events),
            "total_smoking_duration_seconds": round(total_smoking_duration, 2),
            "detection_config": {
                "confidence_threshold": self.confidence_threshold,
                "event_gap_threshold": self.event_gap_threshold,
                "person_model": self.person_model,
                "smoking_model": model_name,
                "detection_method": detection_method
            },
            "events": events
        }
    
    def _save_json(self, video_id: str, output: dict) -> str:
        """Save output to JSON file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = self.output_dir / f"{video_id}_smoking_results_{timestamp}.json"
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        
        return str(json_path)
    
    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        """Format seconds to HH:MM:SS format."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def run_smoking_pipeline(
    video_path: str,
    output_dir: str = "outputs/smoking",
    sample_rate: float = 1.0,
    confidence_threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Convenience function to run the smoking detection pipeline.
    """
    pipeline = SmokingDetectionPipeline(
        output_dir=output_dir,
        sample_rate=sample_rate,
        confidence_threshold=confidence_threshold
    )
    
    return pipeline.process_video(video_path)

