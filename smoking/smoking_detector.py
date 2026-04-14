"""
Smoking Detection Model
Uses YOLOv8 model trained specifically for smoking detection

Models:
1. MeetCool/yolov8n-smoking-detection (Hugging Face)
2. Fallback: Person detection + heuristics
"""

import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np
import urllib.request
import shutil

# Lazy imports for heavy libraries
_torch = None
_cv2 = None
_ultralytics = None

# Model configuration
# Using Enos-123/smoking-detection YOLOv11-Medium model
# Precision: 85.62%, Recall: 76.92%, mAP@0.5: 82.90%
SMOKING_MODEL_NAME = "best.pt"
SMOKING_MODEL_DIR = "models"


def _import_torch():
    global _torch
    if _torch is None:
        import torch
        _torch = torch
    return _torch


def _import_cv2():
    global _cv2
    if _cv2 is None:
        import cv2
        _cv2 = cv2
    return _cv2


def _import_ultralytics():
    global _ultralytics
    if _ultralytics is None:
        from ultralytics import YOLO
        _ultralytics = YOLO
    return _ultralytics


def get_smoking_model_path(model_dir: str = None) -> str:
    """
    Get the path to the smoking detection model.
    
    Looks for best.pt in the models directory.
    Model: Enos-123/smoking-detection (YOLOv11-Medium)
    
    Returns:
        Path to the model file if exists, None otherwise
    """
    if model_dir is None:
        model_dir = SMOKING_MODEL_DIR
    
    model_path = Path(model_dir) / SMOKING_MODEL_NAME
    
    # Also check relative to project root
    if not model_path.exists():
        # Try from project root
        project_root = Path(__file__).parent.parent
        model_path = project_root / model_dir / SMOKING_MODEL_NAME
    
    if model_path.exists():
        print(f"[SmokingDetector] ✓ Found smoking model: {model_path}")
        return str(model_path)
    
    print(f"[SmokingDetector] ✗ Smoking model not found at: {model_path}")
    print(f"[SmokingDetector] Please download best.pt from:")
    print(f"[SmokingDetector]   https://huggingface.co/Enos-123/smoking-detection")
    print(f"[SmokingDetector]   and place it in: {model_dir}/")
    return None


class SmokingDetector:
    """
    Smoking detection using YOLOv8 model trained specifically for smoking detection.
    
    Uses: MeetCool/yolov8n-smoking-detection from Hugging Face
    - Detects: 'smoking' and 'notsmoking' classes
    - mAP: ~85% on smoking detection
    """
    
    # Class labels for the trained smoking detection model
    SMOKING_CLASSES = {
        0: 'smoking',      # Person smoking
        1: 'notsmoking'    # Person not smoking
    }
    
    def __init__(
        self,
        person_model: str = 'yolov8n.pt',
        smoking_model: str = None,
        confidence_threshold: float = 0.3,
        device: str = None
    ):
        """
        Initialize smoking detector with trained smoking detection model.
        
        Uses Enos-123/smoking-detection YOLOv11-Medium model.
        Place best.pt in models/ folder.
        
        Args:
            person_model: Path to person detection model (YOLOv8) - fallback
            smoking_model: Path to smoking detection model
            confidence_threshold: Minimum confidence for detection
            device: 'cuda' or 'cpu' (auto-detect if None)
        """
        torch = _import_torch()
        YOLO = _import_ultralytics()
        
        self.confidence_threshold = confidence_threshold
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        print("=" * 60)
        print("[SmokingDetector] 🚬 Initializing Smoking Detection System")
        print(f"[SmokingDetector] Device: {self.device}")
        print("=" * 60)
        
        # Try to load the trained smoking detection model
        self.smoking_detector = None
        self.use_trained_model = False
        
        if smoking_model and Path(smoking_model).exists():
            smoking_model_path = smoking_model
        else:
            smoking_model_path = get_smoking_model_path()
        
        if smoking_model_path and Path(smoking_model_path).exists():
            try:
                print(f"[SmokingDetector] Loading trained smoking model: {smoking_model_path}")
                self.smoking_detector = YOLO(smoking_model_path)
                self.use_trained_model = True
                print("[SmokingDetector] ✓ Trained smoking detection model loaded!")
            except Exception as e:
                print(f"[SmokingDetector] ✗ Failed to load smoking model: {e}")
                self.use_trained_model = False
        
        # Fallback: Load person detection model for heuristic approach
        if not self.use_trained_model:
            print(f"[SmokingDetector] Loading fallback person detector: {person_model}")
            self.person_detector = YOLO(person_model)
            print("[SmokingDetector] ⚠️ Using heuristic detection (less accurate)")
        else:
            self.person_detector = None
        
        print("[SmokingDetector] ✓ Ready")
        print("=" * 60)
    
    def _load_smoking_classifier(self, model_path: str):
        """Load the smoking classification model."""
        torch = _import_torch()
        
        try:
            # Try loading as YOLO model first
            YOLO = _import_ultralytics()
            self.smoking_classifier = YOLO(model_path)
            self.classifier_type = 'yolo'
            print("[SmokingDetector] Loaded YOLO smoking classifier")
        except Exception:
            try:
                # Try loading as PyTorch model
                self.smoking_classifier = torch.load(model_path, map_location=self.device)
                self.smoking_classifier.eval()
                self.classifier_type = 'pytorch'
                print("[SmokingDetector] Loaded PyTorch smoking classifier")
            except Exception as e:
                print(f"[SmokingDetector] Could not load classifier: {e}")
                self.smoking_classifier = None
    
    def detect_persons(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect persons in frame using YOLO.
        
        Args:
            frame: BGR image as numpy array
            
        Returns:
            List of person detections with bounding boxes
        """
        results = self.person_detector(frame, verbose=False)
        
        persons = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                
                # Class 0 is 'person' in COCO
                if cls == 0 and conf >= self.confidence_threshold:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    persons.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': conf
                    })
        
        return persons
    
    def classify_smoking(self, frame: np.ndarray, person_bbox: List[int]) -> Dict:
        """
        Classify if a detected person is smoking.
        
        Args:
            frame: Full BGR image
            person_bbox: [x1, y1, x2, y2] bounding box
            
        Returns:
            Dict with is_smoking, confidence, details
        """
        cv2 = _import_cv2()
        
        x1, y1, x2, y2 = person_bbox
        
        # Expand bbox slightly for context
        h, w = frame.shape[:2]
        pad = 20
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)
        
        # Crop person region
        person_crop = frame[y1:y2, x1:x2]
        
        if person_crop.size == 0:
            return {'is_smoking': False, 'confidence': 0, 'method': 'invalid_crop'}
        
        # Use classifier if available
        if self.smoking_classifier is not None:
            return self._classify_with_model(person_crop)
        
        # Fallback: Use YOLOv8 to detect cigarette/smoking objects
        return self._classify_with_object_detection(person_crop)
    
    def _classify_with_model(self, person_crop: np.ndarray) -> Dict:
        """Classify using trained smoking model."""
        torch = _import_torch()
        cv2 = _import_cv2()
        
        if self.classifier_type == 'yolo':
            # YOLO-based classification
            results = self.smoking_classifier(person_crop, verbose=False)
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    
                    # Assuming smoking class is detected
                    if conf >= self.confidence_threshold:
                        return {
                            'is_smoking': True,
                            'confidence': conf,
                            'method': 'yolo_classifier'
                        }
            
            return {'is_smoking': False, 'confidence': 0, 'method': 'yolo_classifier'}
        
        elif self.classifier_type == 'pytorch':
            # CNN-based classification
            # Resize to expected input size
            img = cv2.resize(person_crop, (224, 224))
            img = img.astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
            img = torch.from_numpy(img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.smoking_classifier(img)
                prob = torch.softmax(output, dim=1)
                smoking_prob = prob[0][1].item()  # Assuming class 1 is smoking
            
            return {
                'is_smoking': smoking_prob >= self.confidence_threshold,
                'confidence': smoking_prob,
                'method': 'cnn_classifier'
            }
        
        return {'is_smoking': False, 'confidence': 0, 'method': 'unknown'}
    
    def _classify_with_object_detection(self, person_crop: np.ndarray) -> Dict:
        """
        Heuristic smoking detection using object detection.
        
        Looks for typical smoking indicators:
        - Small objects near face/mouth area (potential cigarette)
        - Hand positions near face
        - Skin color detection for hands
        """
        cv2 = _import_cv2()
        
        h, w = person_crop.shape[:2]
        
        # Focus on upper body / face area (top 50% of person)
        upper_body = person_crop[:int(h * 0.5), :]
        
        # --- Method 1: Detect hand-to-face region ---
        # Convert to HSV for skin detection
        hsv = cv2.cvtColor(upper_body, cv2.COLOR_BGR2HSV)
        
        # Skin color range (works for various skin tones)
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        # Find contours (potential hands)
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # --- Method 2: Look for thin elongated objects (cigarette shape) ---
        gray = cv2.cvtColor(upper_body, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Detect lines that could be cigarettes
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30, minLineLength=15, maxLineGap=5)
        
        cigarette_candidates = []
        smoking_region = None
        
        # Find potential cigarette-like objects
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                # Cigarette-like proportions: thin and elongated
                if 15 < length < 80:
                    cigarette_candidates.append({
                        'bbox': [int(min(x1,x2)), int(min(y1,y2)), int(max(x1,x2)), int(max(y1,y2))],
                        'length': length
                    })
        
        # Check for hand regions near face (middle-upper area)
        face_region_y = int(h * 0.15)
        face_region_h = int(h * 0.35)
        hand_near_face = False
        hand_bbox = None
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if 500 < area < 15000:  # Hand-sized contours
                x, y, cw, ch = cv2.boundingRect(contour)
                # Check if in face region
                if y < face_region_h and y > face_region_y * 0.5:
                    hand_near_face = True
                    hand_bbox = [x, y, x + cw, y + ch]
                    break
        
        # Determine smoking likelihood
        is_smoking = False
        confidence = 0.0
        
        if hand_near_face and len(cigarette_candidates) > 0:
            is_smoking = True
            confidence = 0.75
            smoking_region = hand_bbox
        elif hand_near_face:
            is_smoking = True
            confidence = 0.5
            smoking_region = hand_bbox
        elif len(cigarette_candidates) > 0:
            is_smoking = True
            confidence = 0.4
            if cigarette_candidates:
                smoking_region = cigarette_candidates[0]['bbox']
        
        return {
            'is_smoking': is_smoking,
            'confidence': confidence,
            'method': 'heuristic_enhanced',
            'smoking_region': smoking_region,
            'cigarette_candidates': len(cigarette_candidates),
            'hand_near_face': hand_near_face,
            'warning': 'Using enhanced heuristic. For best accuracy, use a trained cigarette detection model.'
        }
    
    def detect_smoking_in_frame(self, frame: np.ndarray, draw_boxes: bool = False) -> Dict:
        """
        Full smoking detection pipeline for a single frame.
        
        Uses trained YOLOv8 smoking detection model if available,
        otherwise falls back to heuristic detection.
        
        Args:
            frame: BGR image as numpy array
            draw_boxes: Whether to draw bounding boxes on a copy of the frame
            
        Returns:
            Dict with detections, smoking_detected, details, and optionally annotated_frame
        """
        cv2 = _import_cv2()
        
        # Use trained smoking detection model if available
        if self.use_trained_model and self.smoking_detector is not None:
            return self._detect_with_trained_model(frame, draw_boxes)
        else:
            return self._detect_with_heuristics(frame, draw_boxes)
    
    def _detect_with_trained_model(self, frame: np.ndarray, draw_boxes: bool = False) -> Dict:
        """
        Detect smoking using the trained YOLOv8 smoking detection model.
        This model directly detects smoking vs not-smoking persons.
        """
        cv2 = _import_cv2()
        
        # Run inference with the trained smoking model
        results = self.smoking_detector(frame, verbose=False, conf=self.confidence_threshold)
        
        detections = []
        smoking_detected = False
        max_confidence = 0
        persons_count = 0
        
        # Prepare annotated frame
        annotated_frame = frame.copy() if draw_boxes else None
        
        for result in results:
            boxes = result.boxes
            
            for i, box in enumerate(boxes):
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                
                # Get class name from model
                class_name = result.names.get(cls, f'class_{cls}')
                
                # Determine if this is a smoking detection
                # The model typically has classes like 'smoking', 'notsmoking', or 'cigarette'
                is_smoking = 'smoking' in class_name.lower() and 'not' not in class_name.lower()
                
                # Also check for cigarette class
                is_cigarette = 'cigarette' in class_name.lower() or 'smoke' in class_name.lower()
                
                if is_smoking or is_cigarette:
                    smoking_detected = True
                    max_confidence = max(max_confidence, conf)
                
                persons_count += 1
                
                detection = {
                    'person_id': i,
                    'person_bbox': [x1, y1, x2, y2],
                    'person_confidence': conf,
                    'is_smoking': is_smoking or is_cigarette,
                    'smoking_confidence': conf if (is_smoking or is_cigarette) else 0,
                    'detection_method': 'yolov8_trained',
                    'class_name': class_name,
                    'class_id': cls
                }
                
                detections.append(detection)
                
                # Draw bounding boxes
                if draw_boxes and annotated_frame is not None:
                    if is_smoking or is_cigarette:
                        # RED box for smoking detected
                        color = (0, 0, 255)
                        label = f"SMOKING {conf*100:.0f}%"
                        thickness = 3
                        
                        # Draw thick red border
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)
                        
                        # Draw cigarette indicator circle at face region
                        face_x = x1 + (x2 - x1) // 2
                        face_y = y1 + int((y2 - y1) * 0.2)
                        cv2.circle(annotated_frame, (face_x, face_y), 25, (0, 255, 255), 3)  # Yellow circle
                        
                        # Add "CIGARETTE" label near the face
                        cv2.putText(annotated_frame, "CIGARETTE", (face_x - 45, face_y - 30), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                    else:
                        # GREEN box for not smoking
                        color = (0, 255, 0)
                        label = f"Person {conf*100:.0f}%"
                        thickness = 2
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)
                    
                    # Draw label background and text
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.7
                    (tw, th), _ = cv2.getTextSize(label, font, font_scale, 2)
                    cv2.rectangle(annotated_frame, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
                    cv2.putText(annotated_frame, label, (x1 + 5, y1 - 5), font, font_scale, (255, 255, 255), 2)
        
        return {
            'smoking_detected': smoking_detected,
            'persons_count': persons_count,
            'detections': detections,
            'max_confidence': max_confidence,
            'annotated_frame': annotated_frame,
            'detection_method': 'yolov8_trained'
        }
    
    def _detect_with_heuristics(self, frame: np.ndarray, draw_boxes: bool = False) -> Dict:
        """
        Fallback: Detect smoking using heuristics (person detection + analysis).
        Less accurate than trained model.
        """
        cv2 = _import_cv2()
        
        # Detect persons first
        persons = self.detect_persons(frame)
        
        if not persons:
            return {
                'smoking_detected': False,
                'persons_count': 0,
                'detections': [],
                'max_confidence': 0,
                'annotated_frame': frame.copy() if draw_boxes else None,
                'detection_method': 'heuristic'
            }
        
        detections = []
        smoking_detected = False
        max_confidence = 0
        
        annotated_frame = frame.copy() if draw_boxes else None
        
        for i, person in enumerate(persons):
            result = self.classify_smoking(frame, person['bbox'])
            
            detection = {
                'person_id': i,
                'person_bbox': person['bbox'],
                'person_confidence': person['confidence'],
                'is_smoking': result['is_smoking'],
                'smoking_confidence': result['confidence'],
                'detection_method': result.get('method', 'heuristic'),
                'smoking_region': result.get('smoking_region'),
                'cigarette_candidates': result.get('cigarette_candidates', 0),
                'hand_near_face': result.get('hand_near_face', False)
            }
            
            detections.append(detection)
            
            if result['is_smoking']:
                smoking_detected = True
                max_confidence = max(max_confidence, result['confidence'])
            
            # Draw boxes
            if draw_boxes and annotated_frame is not None:
                x1, y1, x2, y2 = person['bbox']
                
                if result['is_smoking']:
                    color = (0, 0, 255)
                    label = f"SMOKING {result['confidence']*100:.0f}%"
                    thickness = 3
                else:
                    color = (0, 255, 0)
                    label = f"Person {person['confidence']*100:.0f}%"
                    thickness = 2
                
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)
                
                font = cv2.FONT_HERSHEY_SIMPLEX
                (tw, th), _ = cv2.getTextSize(label, font, 0.6, 2)
                cv2.rectangle(annotated_frame, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
                cv2.putText(annotated_frame, label, (x1 + 5, y1 - 5), font, 0.6, (255, 255, 255), 2)
        
        return {
            'smoking_detected': smoking_detected,
            'persons_count': len(persons),
            'detections': detections,
            'max_confidence': max_confidence,
            'annotated_frame': annotated_frame,
            'detection_method': 'heuristic'
        }
    
    def process_frames_batch(
        self,
        frames: List[Dict],
        batch_size: int = 8
    ) -> List[Dict]:
        """
        Process multiple frames in batch.
        
        Args:
            frames: List of dicts with frame_path, timestamp
            batch_size: Number of frames to process together
            
        Returns:
            List of detection results with timestamps
        """
        cv2 = _import_cv2()
        
        results = []
        
        for frame_info in frames:
            frame_path = frame_info['frame_path']
            timestamp = frame_info['timestamp']
            
            # Load frame
            frame = cv2.imread(frame_path)
            if frame is None:
                continue
            
            # Detect smoking
            detection = self.detect_smoking_in_frame(frame)
            detection['timestamp'] = timestamp
            detection['frame_path'] = frame_path
            
            results.append(detection)
        
        return results

