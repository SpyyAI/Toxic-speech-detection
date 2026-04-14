"""
Hybrid Arabic Offensive Language Detector
Combines: ML Model + Keyword Matching + Fuzzy Matching
Works even when Whisper transcription is imperfect
"""

import re
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from .fuzzy_matcher import ArabicFuzzyMatcher


class HybridOffensiveDetector:
    """
    Hybrid Arabic offensive language detector.
    
    Detection Methods:
    1. CAMeL-Lab BERT - Semantic analysis
    2. Exact keyword matching - Direct insults
    3. Fuzzy matching - Imperfect transcriptions
    4. Phonetic matching - Sound-alike errors
    
    Flags as OFFENSIVE if ANY method triggers.
    """
    
    def __init__(self, 
                 use_ml_model: bool = True,
                 fuzzy_threshold: float = 0.75,
                 ml_threshold: float = 0.6):
        """
        Initialize hybrid detector.
        
        Args:
            use_ml_model: Enable CAMeL BERT model
            fuzzy_threshold: Similarity threshold for fuzzy matching
            ml_threshold: Threshold for ML model prediction
        """
        self.use_ml_model = use_ml_model
        self.ml_threshold = ml_threshold
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize fuzzy matcher
        self.fuzzy_matcher = ArabicFuzzyMatcher(similarity_threshold=fuzzy_threshold)
        
        # Initialize ML model
        self.ml_model = None
        self.ml_tokenizer = None
        if use_ml_model:
            self._load_ml_model()
        
        print(f"[Detector] ✓ Hybrid detector initialized")
        print(f"[Detector]   - Fuzzy matching: threshold={fuzzy_threshold}")
        print(f"[Detector]   - ML model: {'enabled' if self.ml_model else 'disabled'}")
    
    def _load_ml_model(self):
        """Load CAMeL-Lab Arabic BERT model."""
        try:
            model_name = "CAMeL-Lab/bert-base-arabic-camelbert-mix"
            print(f"[Detector] Loading ML model: {model_name}...")
            
            self.ml_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.ml_model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=2,
                ignore_mismatched_sizes=True
            ).to(self.device)
            self.ml_model.eval()
            
            print(f"[Detector] ✓ ML model loaded on {self.device}")
        except Exception as e:
            print(f"[Detector] ⚠ ML model failed: {e}")
            self.ml_model = None
    
    def _ml_predict(self, text: str) -> float:
        """Get offensive probability from ML model."""
        if not self.ml_model or not text:
            return 0.0
        
        try:
            inputs = self.ml_tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.ml_model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                return probs[0][1].item() if probs.shape[1] > 1 else 0.0
        except Exception as e:
            print(f"[Detector] ML error: {e}")
            return 0.0
    
    def _normalize_text(self, text: str) -> str:
        """Normalize Arabic text."""
        if not text:
            return ""
        
        # Remove diacritics
        text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
        # Normalize alef
        text = re.sub(r'[إأآا]', 'ا', text)
        # Normalize taa marbuta
        text = re.sub(r'[ةه]', 'ه', text)
        # Normalize yaa
        text = re.sub(r'[يى]', 'ي', text)
        # Clean whitespace
        text = ' '.join(text.split())
        
        return text.strip()
    
    def detect(self, text: str) -> Dict[str, Any]:
        """
        Detect offensive content using all methods.
        
        HYBRID LOGIC:
        - If ML model >= threshold → OFFENSIVE
        - OR fuzzy match found → OFFENSIVE
        - Combine all evidence for confidence score
        
        Args:
            text: Input text (may be imperfect transcription)
            
        Returns:
            Detection result with all details
        """
        if not text or not text.strip():
            return {
                'is_offensive': False,
                'label': 'NOT_OFFENSIVE',
                'confidence': 0.0,
                'severity': None,
                'raw_text': text,
                'normalized_text': '',
                'matched_words': [],
                'ml_score': 0.0,
                'fuzzy_score': 0.0,
                'detection_methods': []
            }
        
        normalized = self._normalize_text(text)
        detection_methods = []
        
        # === Method 1: ML Model ===
        ml_score = self._ml_predict(text)
        ml_offensive = ml_score >= self.ml_threshold
        if ml_offensive:
            detection_methods.append('ml_model')
        
        # === Method 2 & 3: Fuzzy + Exact + Phonetic Matching ===
        fuzzy_result = self.fuzzy_matcher.find_all_matches(text)
        fuzzy_offensive = fuzzy_result['has_offensive']
        fuzzy_score = fuzzy_result['max_similarity']
        matched_words = fuzzy_result['unique_words']
        
        if fuzzy_offensive:
            # Categorize match types
            match_types = set(m['match_type'] for m in fuzzy_result['matches'])
            if 'exact' in match_types:
                detection_methods.append('exact_match')
            if 'fuzzy' in match_types:
                detection_methods.append('fuzzy_match')
            if 'phonetic' in match_types:
                detection_methods.append('phonetic_match')
        
        # === HYBRID DECISION ===
        is_offensive = ml_offensive or fuzzy_offensive
        
        # === Calculate Combined Confidence ===
        if is_offensive:
            # Combine scores with weighting
            if fuzzy_offensive and ml_offensive:
                confidence = max(ml_score, fuzzy_score) + 0.1
            elif fuzzy_offensive:
                # Fuzzy match is more reliable for explicit insults
                confidence = 0.7 + (fuzzy_score * 0.25)
            else:
                confidence = ml_score
            
            # Boost for multiple matches
            confidence += min(len(matched_words) * 0.05, 0.15)
            confidence = min(confidence, 0.99)
            
            # Determine severity
            if confidence >= 0.85 or len(matched_words) >= 3:
                severity = 'high'
            elif confidence >= 0.65 or len(matched_words) >= 2:
                severity = 'medium'
            else:
                severity = 'low'
        else:
            confidence = max(ml_score, fuzzy_score * 0.5)
            severity = None
        
        return {
            'is_offensive': is_offensive,
            'label': 'OFFENSIVE' if is_offensive else 'NOT_OFFENSIVE',
            'confidence': round(confidence, 4),
            'severity': severity,
            'raw_text': text,
            'normalized_text': normalized,
            'matched_words': matched_words,
            'ml_score': round(ml_score, 4),
            'fuzzy_score': round(fuzzy_score, 4),
            'detection_methods': detection_methods
        }
    
    def analyze_segments(self, segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Analyze transcript segments."""
        results = []
        
        for segment in segments:
            text = segment.get('text', '')
            detection = self.detect(text)
            
            results.append({
                'start': segment.get('start', 0),
                'end': segment.get('end', 0),
                'text': text,
                'label': detection['label'],
                'confidence': detection['confidence'],
                'severity': detection['severity'],
                'matched_words': detection['matched_words'],
                'is_offensive': detection['is_offensive'],
                'ml_score': detection['ml_score'],
                'fuzzy_score': detection['fuzzy_score'],
                'detection_methods': detection['detection_methods'],
                'normalized_text': detection['normalized_text']
            })
        
        return results
    
    def filter_offensive(
        self, 
        analyzed_segments: List[Dict[str, Any]],
        include_all: bool = False
    ) -> List[Dict[str, Any]]:
        """Filter to offensive segments only."""
        if include_all:
            return analyzed_segments
        
        return [
            seg for seg in analyzed_segments 
            if seg.get('is_offensive', False)
        ]


# Backward compatibility alias
ArabicOffensiveDetector = HybridOffensiveDetector
