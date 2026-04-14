"""
Fuzzy / Phonetic Matching for Arabic Offensive Words
Handles imperfect Whisper transcriptions
"""

import re
from typing import List, Dict, Tuple, Set
from rapidfuzz import fuzz, process


class ArabicFuzzyMatcher:
    """
    Fuzzy matching for Arabic offensive words.
    Handles misspellings, phonetic variations, and dialect differences.
    """
    
    # شتائم سعودية / خليجية - قائمة محسّنة (بدون كلمات قصيرة تسبب false positives)
    GULF_OFFENSIVE_LEXICON = {
        # === الحيوانات (شتائم واضحة) ===
        "حمار": ["حمار", "حمير", "ياحمار", "الحمار"],
        "كلب": ["كلب", "كلاب", "ياكلب", "الكلب", "ابن الكلب", "ولد الكلب"],
        "خنزير": ["خنزير", "خنازير", "ياخنزير"],
        "حيوان": ["حيوان", "ياحيوان"],
        "بهيمة": ["بهيمة", "بهايم", "يابهيمة"],
        "تيس": ["تيس", "تيوس", "ياتيس", "التيس"],
        "قرد": ["قرد", "قرود", "ياقرد"],
        
        "غبي": ["غبي", "غبيه", "غبية", "ياغبي", "اغبياء"],
        "احمق": ["احمق", "حمقى", "يااحمق", "حمقاء"],
        "معتوه": ["معتوه", "معتوهه", "يامعتوه", "معاتيه"],
        "مجنون": ["مجنون", "مجانين", "يامجنون", "مجنونه"],
        "هبيل": ["هبيل", "هبيله", "ياهبيل"],
        "تافه": ["تافه", "تافهه", "تافهين", "ياتافه"],
        "سخيف": ["سخيف", "سخيفه", "ياسخيف"],
        
        # === إهانات عامة ===
        "حقير": ["حقير", "حقيره", "حقراء", "ياحقير"],
        "سافل": ["سافل", "سافله", "سفله", "ياسافل"],
        "وسخ": ["وسخ", "وسخه", "اوساخ", "ياوسخ"],
        "زبالة": ["زبالة", "زباله", "يازبالة"],
        "نجس": ["نجس", "انجاس", "يانجس"],
        "قذر": ["قذر", "قذره", "قذرين", "ياقذر"],
        "كذاب": ["كذاب", "كذابه", "كذابين", "ياكذاب"],
        "خائن": ["خائن", "خونه", "ياخائن"],
        "جبان": ["جبان", "جبانه", "جبناء", "ياجبان"],
        
        # === خليجي / سعودي ===
        "خرا": ["خرا", "خراء", "ياخرا"],
        "خايس": ["خايس", "خايسه", "ياخايس"],
        "معفن": ["معفن", "معفنه", "يامعفن"],
        "نذل": ["نذل", "نذله", "يانذل"],
        "وضيع": ["وضيع", "وضيعه", "ياوضيع"],
        
        # === لعنات ===
        "يلعن": ["يلعن", "ملعون", "ملعونه"],
        "يلعن ابوك": ["يلعن ابوك", "يلعن ابوكم"],
        "يلعن امك": ["يلعن امك", "يلعن امكم"],
        
        # === ألفاظ بذيئة ===
        "شرموط": ["شرموط", "شرموطه", "شرموطة", "شراميط"],
        "قحبة": ["قحبة", "قحبه", "قحاب", "ياقحبة"],
        "عاهرة": ["عاهرة", "عاهره", "عاهر", "ياعاهرة"],
        "منيوك": ["منيوك", "منيوكه", "يامنيوك"],
        "ديوث": ["ديوث", "دياثه", "ياديوث"],
        
        # === أوامر إهانة ===
        "اخرس": ["اخرس", "اخرسي"],
        "انقلع": ["انقلع", "انقلعي"],
        
        # === إهانات خليجية ===
        "مخبل": ["مخبل", "مخبله", "يامخبل"],
        "فاجر": ["فاجر", "فاجره"],
        "زاني": ["زاني", "زانية", "زانيه"],
    }
    
    # قائمة مسطحة للبحث السريع
    ALL_OFFENSIVE_WORDS: Set[str] = set()
    
    def __init__(self, similarity_threshold: float = 0.75):
        """
        Initialize fuzzy matcher.
        
        Args:
            similarity_threshold: Minimum similarity (0-1) for fuzzy match
        """
        self.similarity_threshold = similarity_threshold
        
        # بناء القائمة المسطحة
        for base_word, variations in self.GULF_OFFENSIVE_LEXICON.items():
            self.ALL_OFFENSIVE_WORDS.add(base_word)
            for var in variations:
                self.ALL_OFFENSIVE_WORDS.add(var)
                # إضافة نسخة بدون مسافات
                self.ALL_OFFENSIVE_WORDS.add(var.replace(" ", ""))
        
        # تطبيع جميع الكلمات
        normalized = set()
        for word in self.ALL_OFFENSIVE_WORDS:
            normalized.add(self._normalize_arabic(word))
        self.ALL_OFFENSIVE_WORDS.update(normalized)
        
        print(f"[FuzzyMatcher] ✓ Loaded {len(self.ALL_OFFENSIVE_WORDS)} offensive word variants")
    
    def _normalize_arabic(self, text: str) -> str:
        """Normalize Arabic text for matching."""
        if not text:
            return ""
        
        # إزالة التشكيل
        text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
        
        # توحيد الألف
        text = re.sub(r'[إأآا]', 'ا', text)
        
        # توحيد التاء المربوطة والهاء
        text = re.sub(r'[ةه]', 'ه', text)
        
        # توحيد الياء
        text = re.sub(r'[يى]', 'ي', text)
        
        # إزالة التطويل
        text = re.sub(r'ـ+', '', text)
        
        # إزالة علامات الترقيم (فواصل، نقاط، إلخ)
        text = re.sub(r'[،,\.\!\?\:\;\'\"؟!\-\(\)\[\]\{\}]', ' ', text)
        
        # تنظيف المسافات
        text = ' '.join(text.split())
        
        return text.strip().lower()
    
    def _extract_words(self, text: str) -> List[str]:
        """Extract words and n-grams from text."""
        if not text:
            return []
        
        normalized = self._normalize_arabic(text)
        words = normalized.split()
        
        # إضافة bigrams و trigrams
        ngrams = []
        for i in range(len(words)):
            ngrams.append(words[i])
            if i + 1 < len(words):
                ngrams.append(f"{words[i]} {words[i+1]}")
            if i + 2 < len(words):
                ngrams.append(f"{words[i]} {words[i+1]} {words[i+2]}")
        
        return ngrams
    
    def exact_match(self, text: str) -> List[Dict]:
        """Find exact matches in text."""
        matches = []
        normalized_text = self._normalize_arabic(text)
        text_words = set(normalized_text.split())
        
        # كلمات قصيرة لا يجب مطابقتها بمفردها (تحتاج سياق)
        NEEDS_CONTEXT = {'يا', 'اي', 'ايا', 'يه', 'لا', 'هد', 'شوي', 'انت', 'انا', 'مره', 'كم'}
        
        for word in self.ALL_OFFENSIVE_WORDS:
            normalized_word = self._normalize_arabic(word)
            if not normalized_word or len(normalized_word) < 3:
                continue
            
            # للكلمات القصيرة - يجب أن تكون كلمة كاملة وليست جزء من كلمة
            if len(normalized_word) <= 4:
                # تخطي الكلمات العامة التي تحتاج سياق
                if normalized_word in NEEDS_CONTEXT:
                    continue
                # يجب أن تكون كلمة كاملة
                if normalized_word in text_words:
                    matches.append({
                        'word': word,
                        'match_type': 'exact',
                        'similarity': 1.0
                    })
            else:
                # للكلمات الطويلة - البحث العادي
                if normalized_word in normalized_text:
                    matches.append({
                        'word': word,
                        'match_type': 'exact',
                        'similarity': 1.0
                    })
        
        return matches
    
    def fuzzy_match(self, text: str) -> List[Dict]:
        """Find fuzzy matches in text using rapidfuzz."""
        matches = []
        words = self._extract_words(text)
        
        if not words:
            return matches
        
        # كلمات عامة يجب تجاهلها في الـ fuzzy matching
        COMMON_WORDS = {'يا', 'انا', 'انت', 'هو', 'هي', 'من', 'في', 'على', 'الي', 'اللي', 
                       'هذا', 'هذي', 'كم', 'مره', 'مرة', 'شوي', 'هد', 'اخي', 'اخوي',
                       'ايه', 'ايوه', 'لا', 'نعم', 'خلاص', 'طيب', 'اوكي', 'تمام',
                       'جيت', 'روح', 'تعال', 'قول', 'اقول', 'يقول', 'كلام', 'تكلم',
                       'عارف', 'عارفك', 'حبيبي', 'حبيب', 'اعطيك', 'اعطيني'}
        
        # البحث في كل كلمة/جملة
        offensive_list = [w for w in self.ALL_OFFENSIVE_WORDS if len(w) >= 4]
        
        for word in words:
            # تجاهل الكلمات القصيرة والعامة
            if len(word) < 4 or word in COMMON_WORDS:
                continue
            
            # Fuzzy search مع threshold أعلى
            results = process.extract(
                word, 
                offensive_list,
                scorer=fuzz.ratio,
                limit=2
            )
            
            for match, score, idx in results:
                similarity = score / 100.0
                # يجب أن تكون المطابقة عالية جداً (85%+)
                if similarity >= 0.85 and len(match) >= 4:
                    matches.append({
                        'word': match,
                        'source_word': word,
                        'match_type': 'fuzzy',
                        'similarity': similarity
                    })
        
        return matches
    
    def phonetic_match(self, text: str) -> List[Dict]:
        """
        Find phonetic matches (similar sounding words).
        Handles common Whisper transcription errors.
        """
        matches = []
        
        # خريطة الأخطاء الصوتية الشائعة في Whisper
        # فقط للكلمات الطويلة المهمة (لتجنب false positives)
        phonetic_map = {
            # حمار قد يُكتب:
            'همار': 'حمار',
            'حمارة': 'حمار',
            'حمااار': 'حمار',
            
            # كلب قد يُكتب:
            'كالب': 'كلب',
            'جلب': 'كلب',
            
            # غبي قد يُكتب:
            'غباء': 'غبي',
            
            # خليجي
            'خراء': 'خرا',
            'خراه': 'خرا',
            
            # شرموط
            'شرموطه': 'شرموط',
            'شرموطا': 'شرموط',
            
            # قحبة
            'قحبا': 'قحبة',
        }
        
        normalized_text = self._normalize_arabic(text)
        text_words = normalized_text.split()
        
        for wrong, correct in phonetic_map.items():
            # يجب أن تكون كلمة كاملة وليست جزء من كلمة عادية
            if wrong in text_words:
                matches.append({
                    'word': correct,
                    'source_word': wrong,
                    'match_type': 'phonetic',
                    'similarity': 0.9
                })
        
        return matches
    
    def find_all_matches(self, text: str) -> Dict:
        """
        Find all offensive word matches using all methods.
        
        Args:
            text: Input text (potentially imperfect transcription)
            
        Returns:
            Dict with matches and scores
        """
        if not text:
            return {
                'has_offensive': False,
                'matches': [],
                'unique_words': [],
                'max_similarity': 0.0,
                'match_count': 0
            }
        
        all_matches = []
        
        # 1. Exact matching
        exact = self.exact_match(text)
        all_matches.extend(exact)
        
        # 2. Fuzzy matching
        fuzzy = self.fuzzy_match(text)
        all_matches.extend(fuzzy)
        
        # 3. Phonetic matching
        phonetic = self.phonetic_match(text)
        all_matches.extend(phonetic)
        
        # Remove duplicates and get unique words
        unique_words = list(set(m['word'] for m in all_matches))
        max_similarity = max((m['similarity'] for m in all_matches), default=0.0)
        
        return {
            'has_offensive': len(unique_words) > 0,
            'matches': all_matches,
            'unique_words': unique_words,
            'max_similarity': max_similarity,
            'match_count': len(unique_words)
        }


