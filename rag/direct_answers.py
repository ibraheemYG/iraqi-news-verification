"""
Direct Answer System - Answers simple factual questions without RAG/LLM.
Handles: calendar/date questions, time, greetings, basic facts.
"""
import re
from arabic_matching import contains_phrase
from datetime import datetime, timedelta
from typing import Optional, Dict

from constants import (
    logger, ARABIC_DAYS, TOMORROW_MARKERS, TODAY_MARKERS, YESTERDAY_MARKERS,
)

# Reverse mapping: Arabic day name → English
_DAY_ARABIC_TO_EN = {v: k for k, v in ARABIC_DAYS.items()}

# All Arabic day names (for detection)
_ALL_DAY_NAMES = list(ARABIC_DAYS.values())
# Also handle without "ال"
_DAY_NAMES_NO_AL = [d.replace('ال', '', 1) if d.startswith('ال') else d for d in _ALL_DAY_NAMES]
_DAY_LOOKUP = {}
for d in _ALL_DAY_NAMES:
    _DAY_LOOKUP[d] = d
    stripped = d.replace('ال', '', 1) if d.startswith('ال') else d
    _DAY_LOOKUP[stripped] = d

# Iraqi dialect day names
_IRAQI_DAY_ALIASES = {
    'احد': 'الأحد', 'الاحد': 'الأحد', 'أحد': 'الأحد',
    'اثنين': 'الاثنين', 'ثنين': 'الاثنين',
    'ثلاثاء': 'الثلاثاء', 'ثلاثه': 'الثلاثاء',
    'اربعاء': 'الأربعاء', 'أربعاء': 'الأربعاء', 'اربع': 'الأربعاء',
    'خميس': 'الخميس',
    'جمعة': 'الجمعة', 'جمعه': 'الجمعة',
    'سبت': 'السبت',
}
_DAY_LOOKUP.update(_IRAQI_DAY_ALIASES)

# Arabic month names
_ARABIC_MONTHS = {
    1: 'كانون الثاني', 2: 'شباط', 3: 'آذار', 4: 'نيسان',
    5: 'أيار', 6: 'حزيران', 7: 'تموز', 8: 'آب',
    9: 'أيلول', 10: 'تشرين الأول', 11: 'تشرين الثاني', 12: 'كانون الأول'
}


# A real calendar or clock question is short: "باجر يوم الاحد", "كم الساعة",
# "اليوم يوم شنو" -- all under five words. News claims routinely mention a day
# in passing ("استقبل رئيس مجلس الوزراء ... اليوم الخميس أعضاء كتلة ..."), and
# without a length gate they were captured here and answered as date questions
# instead of being verified: _get_target_date matched "اليوم", _extract_day_name
# matched "الخميس", and the `'يوم' in query` test passed because "اليوم"
# contains "يوم". That misrouted 38 of 896 evaluation claims, 20 of them true
# ones that could then never be verified.
MAX_DIRECT_ANSWER_WORDS = 8


def try_direct_answer(query: str, date_context: dict = None) -> Optional[Dict]:
    """
    Try to answer the query directly without RAG/LLM.
    Returns dict with verdict/status if answerable, None otherwise.
    """
    if not query or not query.strip():
        return None

    q = query.strip()

    if len(q.split()) > MAX_DIRECT_ANSWER_WORDS:
        return None
    q_normalized = _normalize_for_matching(q)
    
    # Try each handler in order
    handlers = [
        _handle_day_verification,   # "باجر يوم الاحد" → yes/no
        _handle_what_day,           # "باجر شنو" / "اليوم يوم شنو"
        _handle_what_date,          # "شنو التاريخ" / "كم التاريخ"
        _handle_what_time,          # "كم الساعة"
    ]
    
    for handler in handlers:
        result = handler(q, q_normalized, date_context)
        if result:
            logger.info(f"Direct answer: {handler.__name__}")
            return result
    
    return None


def _normalize_for_matching(text: str) -> str:
    """Normalize text for pattern matching."""
    t = text.strip()
    # Normalize alef
    t = t.replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا')
    # Normalize taa marbuta
    t = t.replace('ة', 'ه')
    # Remove question marks
    t = t.replace('؟', '').replace('?', '').strip()
    return t


def _get_target_date(query: str, date_context: dict = None) -> tuple:
    """
    Determine which date the query refers to.
    Returns (target_datetime, label_ar) or (None, None).
    """
    now = datetime.now()
    
    # Longer phrases precede their component words; never match inside names.
    if any(contains_phrase(query, m) for m in ('بعد باجر', 'بعد باچر', 'بعد غد', 'بعد غداً')):
        return now + timedelta(days=2), "بعد غد"
    if any(contains_phrase(query, m) for m in TOMORROW_MARKERS):
        return now + timedelta(days=1), "غداً"
    if any(contains_phrase(query, m) for m in TODAY_MARKERS):
        return now, "اليوم"
    if any(contains_phrase(query, m) for m in YESTERDAY_MARKERS):
        return now - timedelta(days=1), "أمس"

    return None, None


def _extract_day_name(text: str) -> Optional[str]:
    """Extract an Arabic day name from text."""
    # Try to find a day name in the text
    words = text.split()
    for word in words:
        w_clean = word.replace('ال', '', 1) if word.startswith('ال') else word
        # Check all lookups
        if word in _DAY_LOOKUP:
            return _DAY_LOOKUP[word]
        if w_clean in _DAY_LOOKUP:
            return _DAY_LOOKUP[w_clean]
    return None


def _handle_day_verification(query: str, q_norm: str, date_context: dict) -> Optional[Dict]:
    """
    Handle "باجر يوم الاحد" → verify if tomorrow is actually Sunday.
    Pattern: [time marker] + [يوم] + [day name]
    Also: "هل غداً يوم الأحد"
    """
    target_dt, time_label = _get_target_date(query, date_context)
    if not target_dt:
        return None
    
    # Find a day name in the query
    mentioned_day = _extract_day_name(q_norm)
    if not mentioned_day:
        return None
    
    # Check if "يوم" is in the query (day verification pattern)
    has_yom = contains_phrase(query, 'يوم')
    has_question = contains_phrase(query, 'هل') or '?' in query or '؟' in query
    
    # Either "باجر يوم الاحد" or "هل غداً الأحد"
    if not (has_yom or has_question):
        return None
    
    # Get actual day
    actual_day_en = target_dt.strftime('%A')
    actual_day_ar = ARABIC_DAYS.get(actual_day_en, '')
    actual_date_str = target_dt.strftime('%Y-%m-%d')
    
    if mentioned_day == actual_day_ar:
        verdict = f"✅ نعم، {time_label} هو يوم {actual_day_ar} ({actual_date_str})."
    else:
        verdict = (f"❌ لا، {time_label} ليس يوم {mentioned_day}.\n"
                   f"{time_label} هو يوم **{actual_day_ar}** ({actual_date_str}).")
    
    return {
        "verdict": verdict,
        "source": None,
        "status": "answered",
        "confidence": {"overall": 100, "level": "high", "label": "إجابة حسابية مؤكدة",
                       "factors": {}, "weights": {}},
        "cross_ref": None,
        "intent": "date_fact",
    }


def _handle_what_day(query: str, q_norm: str, date_context: dict) -> Optional[Dict]:
    """
    Handle "باجر شنو" / "اليوم يوم شنو" / "غداً أي يوم"
    """
    target_dt, time_label = _get_target_date(query, date_context)
    
    # Patterns that ask "what day"
    what_day_patterns = [
        'يوم شنو', 'شنو يوم', 'يوم ايش', 'اي يوم', 'أي يوم',
        'يوم كم', 'شنو اليوم', 'يوم شنهو',
    ]
    
    is_what_day = any(p in q_norm for p in what_day_patterns)
    
    # Also match: "باجر شنو" without "يوم"
    if not is_what_day and target_dt:
        # Check if query is just [time_marker] + question word
        q_words = set(q_norm.split())
        question_words = {'شنو', 'شكو', 'شلون', 'ايش', 'شنهو'}
        if q_words & question_words:
            # If the query has a time marker and a question word but no topic keywords
            topic_words = {'عطله', 'تعطيل', 'دوام', 'سعر', 'خبر', 'اجازه'}
            if not (q_words & topic_words):
                is_what_day = True
    
    if not is_what_day:
        return None
    
    if not target_dt:
        # Default to today
        target_dt = datetime.now()
        time_label = "اليوم"
    
    actual_day_en = target_dt.strftime('%A')
    actual_day_ar = ARABIC_DAYS.get(actual_day_en, '')
    actual_date_str = target_dt.strftime('%Y-%m-%d')
    month_ar = _ARABIC_MONTHS.get(target_dt.month, '')
    
    verdict = f"📅 {time_label} هو يوم **{actual_day_ar}**، {target_dt.day} {month_ar} {target_dt.year} ({actual_date_str})."
    
    return {
        "verdict": verdict,
        "source": None,
        "status": "answered",
        "confidence": {"overall": 100, "level": "high", "label": "إجابة حسابية مؤكدة",
                       "factors": {}, "weights": {}},
        "cross_ref": None,
        "intent": "date_fact",
    }


def _handle_what_date(query: str, q_norm: str, date_context: dict) -> Optional[Dict]:
    """
    Handle "شنو التاريخ" / "كم التاريخ" / "التاريخ كم"
    """
    date_patterns = [
        'التاريخ', 'تاريخ اليوم', 'كم التاريخ', 'شنو التاريخ',
        'تاريخ', 'كم تاريخ',
    ]
    
    is_date_q = any(p in q_norm for p in date_patterns)
    if not is_date_q:
        return None
    
    # Make sure it's asking about today's date (not asking about a news date)
    q_words = set(q_norm.split())
    non_date_words = {'خبر', 'حادث', 'تعطيل', 'قرار', 'بيان'}
    if q_words & non_date_words:
        return None
    
    now = datetime.now()
    day_ar = ARABIC_DAYS.get(now.strftime('%A'), '')
    month_ar = _ARABIC_MONTHS.get(now.month, '')
    
    verdict = f"📅 اليوم: **{day_ar}** {now.day} {month_ar} {now.year}\n({now.strftime('%Y-%m-%d')})"
    
    return {
        "verdict": verdict,
        "source": None,
        "status": "answered",
        "confidence": {"overall": 100, "level": "high", "label": "إجابة حسابية مؤكدة",
                       "factors": {}, "weights": {}},
        "cross_ref": None,
        "intent": "date_fact",
    }


def _handle_what_time(query: str, q_norm: str, date_context: dict) -> Optional[Dict]:
    """
    Handle "كم الساعة" / "الساعة كم" / "شكد الساعه"
    """
    time_patterns = [
        'الساعه', 'الساعة', 'ساعه كم', 'ساعة كم', 'كم الساعه',
        'كم الساعة', 'شكد الساعه',
    ]
    
    if not any(p in q_norm for p in time_patterns):
        return None
    
    # Iraq timezone = UTC+3
    now = datetime.utcnow() + timedelta(hours=3)
    time_str = now.strftime('%I:%M %p').replace('AM', 'صباحاً').replace('PM', 'مساءً')
    
    verdict = f"🕐 الساعة الآن: **{time_str}** (بتوقيت بغداد)"
    
    return {
        "verdict": verdict,
        "source": None,
        "status": "answered",
        "confidence": {"overall": 100, "level": "high", "label": "إجابة مباشرة",
                       "factors": {}, "weights": {}},
        "cross_ref": None,
        "intent": "time_fact",
    }
