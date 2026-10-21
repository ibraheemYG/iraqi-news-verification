"""
Intelligence Module - Advanced NLP logic for smarter verification
Contains: Intent Classification, Contradiction Detection, 
Cross-referencing, Confidence Scoring, and Source Relevance
"""
import re
from typing import List, Dict, Tuple, Optional
from constants import (
    logger, HOLIDAY_TERMS, TOMORROW_MARKERS, TODAY_MARKERS, YESTERDAY_MARKERS,
    QUESTION_WORDS, CASUAL_KEYWORDS, IRAQ_PROVINCES, TOPIC_KEYWORDS
)


# ========================================================================
# 1. INTENT CLASSIFICATION - Understands WHAT the user wants
# ========================================================================

class Intent:
    """Simplified 3-class intent taxonomy.

    Rationale (thesis-defensible):
    - The system's single job is news verification. Splitting users into
      9 fine-grained intents was over-engineering and hard to justify
      analytically. We collapse them into the only 3 routing decisions
      the pipeline actually makes downstream.
    """
    VERIFIABLE_CLAIM = "verifiable_claim"  # يدخل خط RAG (خبر/سؤال/سعر/عطلة/مقارنة)
    OUT_OF_SCOPE = "out_of_scope"          # تحية/رأي/أمر/كلام غير مفهوم → رد ثابت
    DIRECT_LOOKUP = "direct_lookup"        # تاريخ/يوم → جواب من direct_answers

    # --- Backwards-compatibility aliases (kept so old references don't break) ---
    NEWS_CLAIM = VERIFIABLE_CLAIM
    QUESTION = VERIFIABLE_CLAIM
    HOLIDAY = VERIFIABLE_CLAIM
    PRICE_QUERY = VERIFIABLE_CLAIM
    COMPARISON = VERIFIABLE_CLAIM
    CASUAL = OUT_OF_SCOPE
    OPINION = OUT_OF_SCOPE
    COMMAND = OUT_OF_SCOPE
    GIBBERISH = OUT_OF_SCOPE


# Minimal out-of-scope keyword sets (kept tiny on purpose; AraBERT carries the
# semantic load — we only need to filter obvious non-news inputs deterministically).
_OPINION_KEYWORDS = ['رأيك', 'شرأيك', 'تعتقد', 'برأيك', 'شنو رأيك', 'شلون تشوف']
_COMMAND_KEYWORDS = ['حدّث القاعدة', 'جدّد القاعدة', 'اجلب الأخبار', 'شغّل النظام']

# Negation words in Arabic/Iraqi dialect
NEGATION_WORDS = [
    'لم', 'لن', 'لا', 'ليس', 'ما', 'مو', 'ماكو', 'بدون', 'عدم',
    'غير', 'دون', 'لم يتم', 'لم يصدر', 'لا يوجد', 'لم يعلن',
    'نفى', 'ينفي', 'نفت', 'كذّب', 'يكذّب', 'أنكر', 'ينكر',
]

# Confirmation/Assertion words
ASSERTION_WORDS = [
    'أعلن', 'أكد', 'صرّح', 'قرر', 'أصدر', 'وافق', 'صادق',
    'أمر', 'وجّه', 'قال', 'كشف', 'أفاد', 'أوضح', 'بيّن',
]


def classify_intent(query: str) -> Tuple[str, float]:
    """
    Classify into one of 3 routing classes.

    Decision flow:
      1. Empty / meaningless           → OUT_OF_SCOPE
      2. Pure greeting/opinion/command → OUT_OF_SCOPE
      3. Everything else (news claim,
         question, holiday, prices...) → VERIFIABLE_CLAIM
         (DIRECT_LOOKUP is detected later by try_direct_answer)

    Returns (intent, confidence).
    """
    if not query or not query.strip():
        return Intent.OUT_OF_SCOPE, 1.0

    q = query.strip()
    words = q.split()
    word_count = len(words)

    # 1. Gibberish / single-character inputs
    if word_count <= 1 and q in ('تست', 'test', 'ت', 'ا', '.', '..', '...', 'ب'):
        return Intent.OUT_OF_SCOPE, 0.95

    # 2. Casual greetings (short and contains a greeting word)
    if word_count <= 5 and any(kw in q for kw in CASUAL_KEYWORDS):
        return Intent.OUT_OF_SCOPE, 0.9

    # 3. Pure opinion solicitation
    if any(kw in q for kw in _OPINION_KEYWORDS):
        return Intent.OUT_OF_SCOPE, 0.8

    # 4. Admin commands (use sidebar buttons instead)
    if any(kw in q for kw in _COMMAND_KEYWORDS):
        return Intent.OUT_OF_SCOPE, 0.8

    # 5. Default: treat as a verifiable claim — let the RAG pipeline decide
    #    whether evidence supports/refutes it. AraBERT will handle semantic
    #    nuances that hand-tuned keyword lists cannot.
    return Intent.VERIFIABLE_CLAIM, 0.85


# ========================================================================
# 2. CONTRADICTION DETECTION - Catches when claim opposes sources
# ========================================================================

def detect_stance(query: str, source_text: str) -> str:
    """
    Detect the stance relationship between query and source.
    Returns: 'support', 'contradict', 'neutral', 'related'
    """
    if not query or not source_text:
        return 'neutral'
    
    q_lower = query.strip()
    s_lower = source_text.strip()
    
    # Extract core claim (remove question/assertion prefixes)
    q_core = _extract_core_claim(q_lower)
    s_core = _extract_core_claim(s_lower)
    
    # Check negation patterns
    q_negated = _has_negation(q_lower)
    s_negated = _has_negation(s_lower)
    
    # Check assertion patterns
    q_asserted = _has_assertion(q_lower)
    s_asserted = _has_assertion(s_lower)
    
    # Core content overlap (are they talking about the same thing?)
    q_tokens = set(q_core.split())
    s_tokens = set(s_core.split())
    
    if len(q_tokens) < 2:
        return 'neutral'
    
    overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
    
    if overlap < 0.15:
        return 'neutral'  # Talking about different things
    
    # Same topic - check for contradiction
    # Case 1: Query negates, source asserts (or vice versa)
    if q_negated and s_asserted and not s_negated:
        return 'contradict'
    if s_negated and q_asserted and not q_negated:
        return 'contradict'
    
    # Case 2: Both share content, same polarity
    if (q_negated == s_negated) and overlap >= 0.3:
        return 'support'
    
    # Case 3: Related but unclear stance
    if overlap >= 0.2:
        return 'related'
    
    return 'neutral'


def _extract_core_claim(text: str) -> str:
    """Remove question/assertion wrappers to get core claim."""
    core = text
    # Remove question prefixes
    for w in QUESTION_WORDS + ['صحيح أن', 'هل صحيح', 'صح أن']:
        if core.startswith(w + ' '):
            core = core[len(w) + 1:]
            break
    # Remove assertion prefixes
    for w in ASSERTION_WORDS:
        if core.startswith(w + ' '):
            core = core[len(w) + 1:]
            break
    return core.strip()


def _has_negation(text: str) -> bool:
    """Detect negation in text using word-boundary matching."""
    words = set(text.split())
    # Short negation words: exact word match only (avoid substring issues)
    short_negs = {'لم', 'لن', 'لا', 'ليس', 'ما', 'مو', 'ماكو', 'بدون', 'عدم', 'غير', 'دون'}
    if words & short_negs:
        return True
    # Multi-word phrases: substring match is safe
    long_negs = ['لم يتم', 'لم يصدر', 'لا يوجد', 'لم يعلن',
                 'نفى', 'ينفي', 'نفت', 'كذّب', 'يكذّب', 'أنكر', 'ينكر']
    return any(neg in text for neg in long_negs)


def _has_assertion(text: str) -> bool:
    """Detect positive assertion in text (explicit or implicit)."""
    # Explicit assertion verbs
    if any(ass in text for ass in ASSERTION_WORDS):
        return True
    # Implicit state assertions (participles/adjectives that assert a state)
    implicit_assertions = [
        'معطل', 'معطّل', 'موقوف', 'مفتوح', 'مغلق', 'صادر', 'معلن',
        'مؤكد', 'ثابت', 'رسمي', 'تم',
    ]
    return any(imp in text for imp in implicit_assertions)


# ========================================================================
# 3. MULTI-SOURCE CROSS-REFERENCING
# ========================================================================

def cross_reference_sources(query: str, contexts: List[Dict]) -> Dict:
    """
    Analyze multiple sources for agreement/disagreement.
    Returns cross-reference analysis.
    """
    if not contexts:
        return {
            'agreement_level': 'none',
            'supporting_count': 0,
            'contradicting_count': 0,
            'neutral_count': 0,
            'unique_sources': 0,
            'details': []
        }
    
    # Get unique source channels/domains
    source_urls = set()
    stances = []
    
    for ctx in contexts:
        url = ctx.get('url', '')
        source_id = _extract_source_id(url)
        text = f"{ctx.get('title', '')} {ctx.get('body', '')}"
        
        stance = detect_stance(query, text)
        stances.append({
            'source': source_id,
            'stance': stance,
            'similarity': ctx.get('similarity', 0),
            'is_official': ctx.get('is_official', False),
            'url': url
        })
        source_urls.add(source_id)
    
    supporting = [s for s in stances if s['stance'] == 'support']
    contradicting = [s for s in stances if s['stance'] == 'contradict']
    neutral = [s for s in stances if s['stance'] in ('neutral', 'related')]
    
    # Determine agreement level (relaxed: Iraqi news rarely appears in 3+ channels)
    if len(supporting) >= 2:
        agreement = 'strong'
    elif len(supporting) == 1:
        agreement = 'moderate'
    elif len(contradicting) > len(supporting):
        agreement = 'contradicted'
    else:
        agreement = 'none'
    
    return {
        'agreement_level': agreement,
        'supporting_count': len(supporting),
        'contradicting_count': len(contradicting),
        'neutral_count': len(neutral),
        'unique_sources': len(source_urls),
        'stances': stances,
        'has_official_support': any(s['is_official'] and s['stance'] == 'support' for s in stances),
        'has_official_contradiction': any(s['is_official'] and s['stance'] == 'contradict' for s in stances),
    }


def _extract_source_id(url: str) -> str:
    """Extract a meaningful source identifier from URL."""
    if not url:
        return 'unknown'
    if 't.me/' in url:
        parts = url.split('/')
        for i, p in enumerate(parts):
            if p == 't.me' and i + 1 < len(parts):
                return f"tg:{parts[i+1]}"
    from urllib.parse import urlparse
    domain = urlparse(url).netloc.lower().replace('www.', '')
    return domain or 'unknown'


# ========================================================================
# 4. CONTEXT-AWARE SOURCE WEIGHTING
# ========================================================================

# Maps topics to the most authoritative source channels
TOPIC_SOURCE_AUTHORITY = {
    'تعطيل': ['IraqiPmo', 'Educationiq', 'mohesr_official_channel'],
    'عطلة': ['IraqiPmo', 'Educationiq', 'mohesr_official_channel'],
    'تربية': ['Educationiq'],
    'مدارس': ['Educationiq'],
    'جامعات': ['mohesr_official_channel'],
    'تعليم': ['mohesr_official_channel', 'Educationiq'],
    'نفط': ['ministry_of_oil'],
    'بنزين': ['ministry_of_oil'],
    'كاز': ['ministry_of_oil'],
    'أمن': ['MODiraq', 'moiiraqi'],
    'دفاع': ['MODiraq'],
    'داخلية': ['moiiraqi'],
    'عمل': ['molsa2023'],
    'رواتب': ['IraqiPmo', 'molsa2023'],
    'راتب': ['IraqiPmo', 'molsa2023'],
}


def calculate_source_authority(query: str, source_url: str) -> float:
    """
    Calculate how authoritative a source is for this specific query.
    Returns a boost multiplier (1.0 = no boost, up to 1.3 = very authoritative).
    """
    if not source_url:
        return 1.0
    
    url_lower = source_url.lower()
    boost = 1.0
    
    for topic_keyword, authority_channels in TOPIC_SOURCE_AUTHORITY.items():
        if topic_keyword in query:
            for channel in authority_channels:
                if channel.lower() in url_lower:
                    boost = max(boost, 1.3)  # Strong boost for matching authority
                    logger.debug(f"Authority boost: {channel} → {topic_keyword} ({boost}x)")
                    break
    
    return boost


# ========================================================================
# 5. CONFIDENCE SCORING - Multi-factor confidence
# ========================================================================

def calculate_confidence(
    best_sim: float,
    cross_ref: Dict,
    intent: str,
    source_authority: float = 1.0,
    verdict_text: str = "",
) -> Dict:
    """
    Calculate a multi-factor confidence score.
    Returns dict with overall score and breakdown.
    """
    factors = {}
    
    # Factor 1: Semantic similarity (0-100)
    sim_score = min(100, int(best_sim * 100))
    factors['similarity'] = sim_score
    
    # Factor 2: Source agreement (0-100) — relaxed scale (2 sources = strong)
    agreement = cross_ref.get('agreement_level', 'none')
    agreement_scores = {'strong': 100, 'moderate': 80, 'weak': 55, 'none': 30, 'contradicted': 15}
    factors['source_agreement'] = agreement_scores.get(agreement, 30)

    # Factor 3: Number of supporting sources (0-100) — relaxed (1 src = 50, 2 = 100)
    supporting = cross_ref.get('supporting_count', 0)
    factors['source_count'] = min(100, supporting * 50)
    
    # Factor 4: Official source (0-100)
    has_official = cross_ref.get('has_official_support', False)
    has_official_contra = cross_ref.get('has_official_contradiction', False)
    if has_official:
        factors['official_support'] = 100
    elif has_official_contra:
        factors['official_support'] = 0
    else:
        factors['official_support'] = 50
    
    # Factor 5: Source authority relevance (0-100)
    factors['authority'] = min(100, int(source_authority * 77))  # 1.3 → 100
    
    # Factor 6: LLM verdict alignment (0-100)
    # Uses the same full-text _llm_confirms()/_llm_rejects() detectors as
    # determine_smart_status() — NOT a verdict_text[:50] prefix check. The
    # Chain-of-Thought prompts put the ✅/⚠️ verdict at the END (step 5,
    # "الحكم النهائي") after 4 numbered analysis steps, so a prefix check
    # never sees it: it silently scores a clear LLM confirmation as neutral
    # (50) instead of confirmed (90), which can drag `overall` just under
    # the verified threshold even though the LLM explicitly said ✅.
    if verdict_text:
        if _llm_confirms(verdict_text):
            factors['llm_confidence'] = 90
        elif _llm_rejects(verdict_text):
            factors['llm_confidence'] = 30
        else:
            factors['llm_confidence'] = 50
    else:
        factors['llm_confidence'] = 50
    
    # Weighted average
    weights = {
        'similarity': 0.25,
        'source_agreement': 0.20,
        'source_count': 0.15,
        'official_support': 0.15,
        'authority': 0.10,
        'llm_confidence': 0.15,
    }
    
    overall = sum(factors[k] * weights[k] for k in factors)

    # Penalty for contradictions — only when the contradiction comes from an
    # official source. Non-official contradictions are common (channels often
    # publish conflicting wording) and shouldn't tank confidence by themselves.
    if cross_ref.get('has_official_contradiction', False):
        overall *= 0.7  # 30% penalty for official contradiction
    elif cross_ref.get('contradicting_count', 0) > cross_ref.get('supporting_count', 0):
        overall *= 0.85  # mild 15% penalty when contradictors outnumber supporters
    
    # Determine confidence level
    if overall >= 80:
        level = 'high'
        label = 'ثقة عالية'
    elif overall >= 55:
        level = 'medium'
        label = 'ثقة متوسطة'
    elif overall >= 35:
        level = 'low'
        label = 'ثقة منخفضة'
    else:
        level = 'very_low'
        label = 'ثقة ضعيفة جداً'
    
    return {
        'overall': round(overall, 1),
        'level': level,
        'label': label,
        'factors': factors,
        'weights': weights,
    }


# ========================================================================
# 6. SMART STATUS DETERMINATION
# ========================================================================

# Comprehensive Arabic rejection phrases (MSA + Iraqi dialect).
# Any of these appearing anywhere in the verdict means the LLM is signalling
# that the claim is NOT verified by the sources.
LLM_REJECTION_MARKERS = [
    # MSA — uncertainty / lack of evidence
    "غير مؤكد", "غير موثوق", "غير موثق", "غير صحيح", "غير دقيق",
    "غير ثابت", "غير صحيحة", "غير مؤكدة",
    # MSA — explicit falsity
    "كاذب", "كاذبة", "مزيف", "مزيفة", "مفبرك", "مفبركة",
    "مضلل", "مضللة", "خاطئ", "خاطئة", "مغلوط",
    # MSA — source-based denial
    # NOTE: "تنفي الادعاء" deliberately excluded — it's a verbatim fragment
    # of _build_verification_prompt()'s own step-3 instruction text
    # ("هل المصادر تؤكد أم تنفي الادعاء؟"), so the LLM echoing its
    # instructed template (routine CoT behavior) false-triggers a rejection
    # regardless of the actual verdict.
    "تنفي ذلك", "ينفي ذلك", "نفى المصدر",
    "المصادر متعارضة", "لا تؤكد", "لا تدعم", "لا يدعم",
    # MSA — absence of evidence
    "لا يمكن التأكد", "لا يمكن التحقق", "لا توجد أدلة",
    "لا توجد معلومات", "لا توجد مصادر", "لم أجد",
    "لا أساس", "لا دليل",
    # Iraqi dialect
    "مو موثوق", "مو صحيح", "مو مؤكد", "ماكو دليل", "ماكو أدلة",
]

# Confirmation phrases (semantic affirmation, not just emoji).
LLM_CONFIRMATION_MARKERS = [
    "الخبر موثوق", "الخبر صحيح", "الخبر مؤكد", "الخبر ثابت",
    "تؤكد المصادر", "يؤكد المصدر", "أكد المصدر", "أكدت المصادر",
    "ثبت من المصادر", "صحيح بناءً على",
]


# The prompts now end with an explicit, parsable verdict line instead of an
# emoji. Reading that line is both more reliable than scanning free text for a
# symbol and independent of the model's formatting habits; the phrase lists
# below remain only as a fallback for responses that omit the line.
_VERDICT_LINE_RE = re.compile(
    r"الحكم\s*النهائي\s*[:：]\s*(موثوق|غير\s*مؤكد|مصادر\s*متعارضة)"
)


def _explicit_verdict(verdict_text: str) -> Optional[str]:
    """Return 'confirm' / 'reject' from the verdict line, or None if absent."""
    m = _VERDICT_LINE_RE.search(verdict_text or "")
    if not m:
        return None
    value = re.sub(r"\s+", " ", m.group(1)).strip()
    return "confirm" if value == "موثوق" else "reject"


def _llm_rejects(verdict_text: str) -> bool:
    """LLM signals the claim is NOT supported by the sources."""
    explicit = _explicit_verdict(verdict_text)
    if explicit is not None:
        return explicit == "reject"
    return any(m in verdict_text for m in LLM_REJECTION_MARKERS)


def _llm_confirms(verdict_text: str) -> bool:
    """LLM affirmatively supports the claim."""
    explicit = _explicit_verdict(verdict_text)
    if explicit is not None:
        return explicit == "confirm"
    # Fallback for responses without the verdict line: an affirmative phrase
    # counts only when nothing in the text also reads as a rejection.
    if any(m in verdict_text for m in LLM_REJECTION_MARKERS):
        return False
    return any(m in verdict_text for m in LLM_CONFIRMATION_MARKERS)


def determine_smart_status(
    is_question: bool,
    best_sim: float,
    confidence: Dict,
    cross_ref: Dict,
    verdict_text: str = "",
) -> str:
    """
    Determine verification status using multi-factor analysis
    instead of simple similarity thresholds.
    """
    llm_rejects = _llm_rejects(verdict_text)
    llm_confirms = _llm_confirms(verdict_text)

    # Plain factual questions are "answered", NOT run through the
    # verified/unverified logic below — UNLESS the answer itself is a
    # rejection/no-evidence signal (e.g. the grounding check in rag_pipeline
    # failed and swapped in the "⚠️ الخبر غير مؤكد... لم يتمكن النظام من
    # إيجاد أدلة كافية" fallback). Without this guard, a completely
    # evidence-less question still renders as a misleading "answered" info
    # box with a confidence bar and a cited (irrelevant) source.
    if is_question and not llm_rejects:
        return "answered"

    overall = confidence.get('overall', 0)
    agreement = cross_ref.get('agreement_level', 'none')
    has_contradiction = cross_ref.get('contradicting_count', 0) > 0
    has_official_contra = cross_ref.get('has_official_contradiction', False)

    # An apparent contradiction from an official source is NOT an override.
    #
    # It used to return "unverified" unconditionally. Measured over 896 claims,
    # that veto fired on 107 of the 188 rejected true claims and on 134 of the
    # 430 correctly-rejected fakes -- it barely discriminated, yet it outranked
    # every other signal. The flag comes from detect_stance(), whose negation
    # list includes 'غير', 'ما' and 'لا', words that appear constantly in
    # ordinary Arabic ("الكسب غير المشروع", "ما ورد"), so it fires on faithful
    # claims routinely.
    #
    # Replaying the run with the veto gated on the LLM also rejecting produced
    # results IDENTICAL to removing it altogether: every fake it caught was
    # already caught by the LLM rule below, so it contributed no detection and
    # only discarded true claims. Removing it moved accuracy 77.7 -> 87.6 and
    # recall 60.0 -> 81.7, costing 0.1 precision and 8 false accepts.
    #
    # The signal is not lost: calculate_confidence() already zeroes the
    # official-support factor and applies a 0.7 multiplier for it, so an
    # official contradiction still lowers confidence through the normal path.
    if has_official_contra:
        logger.info("Official-source contradiction detected (scored via confidence, not vetoed)")

    # CRITICAL: trust the LLM's *semantic* judgement over keyword-based
    # confidence. The confidence score is built from token overlap, source
    # count, and recency — none of which catch claims that are LEXICALLY
    # similar to a source but SEMANTICALLY wrong
    # (e.g. "PM" vs "Speaker of Parliament" share most words).
    # The LLM reads the sources and can tell these apart; the confidence
    # score cannot. So LLM rejection wins, even at high confidence.
    if llm_rejects and not llm_confirms:
        logger.info(f"Status: UNVERIFIED (LLM rejects despite conf={overall:.1f})")
        return "unverified"

    # Verified ONLY when the LLM affirms AND we have meaningful corroboration.
    if llm_confirms and (best_sim >= 0.45 or overall >= 55):
        logger.info(f"Status: VERIFIED (LLM confirms, sim={best_sim:.2f}, conf={overall:.1f})")
        return "verified"

    # LLM is neutral (no explicit ✅ or ⚠️) — fall back to multi-factor.
    # Require strong evidence here because we don't have LLM confirmation.
    if not llm_rejects and not llm_confirms:
        neutral_verified = [
            agreement == 'strong' and best_sim >= 0.55,
            best_sim >= 0.75 and overall >= 65,
        ]
        if any(neutral_verified):
            logger.info(f"Status: VERIFIED (LLM neutral, sim={best_sim:.2f}, conf={overall:.1f})")
            return "verified"

    logger.info(f"Status: UNVERIFIED (conf={overall:.1f}, agreement={agreement}, sim={best_sim:.2f})")
    return "unverified"


# ========================================================================
# 7. SMART VERDICT ENHANCEMENT
# ========================================================================

def reframe_confidence_label(status: str, confidence: Dict) -> str:
    """
    Reframe the confidence label for display based on verification status.

    `calculate_confidence()` measures evidence/agreement STRENGTH — it is
    NOT confidence that the claim is true. For status == "unverified", a
    numerically high score means high confidence in the REJECTION, not in
    the claim (e.g. multiple non-official channels repeating the same
    unconfirmed rumor can score "80% / ثقة متوسطة", which reads as
    contradicting a red "⚠️ الخبر غير مؤكد" box unless reframed here).
    Used by both enhance_verdict() (body text) and app.py (top badge) so
    the two displays never disagree on what a given score means.
    """
    conf_label = confidence.get('label', '')
    if status != 'unverified':
        return conf_label
    return {
        'high': 'ثقة عالية في عدم الموثوقية',
        'medium': 'أدلة غير كافية',
        'low': 'أدلة ضعيفة',
        'very_low': 'لا توجد أدلة كافية',
    }.get(confidence.get('level', ''), conf_label)


def enhance_verdict(
    raw_verdict: str,
    status: str,
    confidence: Dict,
    cross_ref: Dict,
    source_info: Optional[Dict] = None,
) -> str:
    """
    Enhance the verdict with confidence information and cross-reference analysis.
    """
    try:
        conf_overall = confidence.get('overall', 0)
        conf_label = confidence.get('label', '')
        agreement = cross_ref.get('agreement_level', 'none')
        supporting = cross_ref.get('supporting_count', 0)
        contradicting = cross_ref.get('contradicting_count', 0)
        
        if status == "verified":
            src_label = source_info.get("label", "المصادر") if source_info else "المصادر"
            src_url = source_info.get("url", "") if source_info else ""

            lines = ["الحكم: الخبر موثوق"]
            lines.append(f"**درجة الثقة: {conf_overall:.0f}% ({conf_label})**")

            # Add cross-reference info
            if supporting >= 3:
                lines.append(f"تم التأكد من الخبر عبر {supporting} مصادر مختلفة.")
            elif supporting >= 2:
                lines.append(f"الخبر مدعوم من {supporting} مصادر.")
            else:
                lines.append(f"تم التحقق من الخبر بمقارنته مع {src_label}.")

            if cross_ref.get('has_official_support'):
                lines.append("مؤيّد من مصدر رسمي حكومي.")

            # Append the LLM's substantive answer, scrubbing any contradictory
            # rejection lines so the body never says "غير موثوق / غير مؤكد..."
            # under a ✅ header. We use the SAME marker list that
            # determine_smart_status uses, so the two stay in sync.
            body = (raw_verdict or "").strip()
            if body:
                kept = []
                for line in body.split('\n'):
                    if line.strip().startswith('الحكم:'):
                        continue
                    if any(m in line for m in LLM_REJECTION_MARKERS):
                        continue
                    kept.append(line)
                cleaned = '\n'.join(kept).strip()
                if cleaned:
                    lines.append(cleaned)

            if src_url:
                lines.append(f"المصدر: {src_url}")

            return "\n".join(lines)
        
        elif status == "unverified":
            lines = ["الحكم: الخبر غير مؤكد"]

            # Reframe the confidence label so it doesn't read as "high confidence
            # the news is true" when the news is actually NOT verified. What's
            # high here is the confidence in our rejection, not in the claim.
            reframed_label = reframe_confidence_label(status, confidence)
            lines.append(f"**درجة الثقة في الحكم: {conf_overall:.0f}% ({reframed_label})**")

            if contradicting > 0:
                lines.append(f"يوجد {contradicting} مصدر(مصادر) تناقض هذا الادعاء.")
                if cross_ref.get('has_official_contradiction'):
                    lines.append("مصدر رسمي ينفي هذا الخبر.")

            # Add the raw LLM explanation (cleaned of duplicate headers)
            body = (raw_verdict or "").strip()
            if body.startswith("الحكم:"):
                body_lines = body.split('\n')
                body = '\n'.join(body_lines[1:]).strip()

            if body:
                lines.append(body)

            return "\n".join(lines)
        
        else:
            # answered/casual — keep as is
            return raw_verdict
    
    except Exception:
        return raw_verdict


# ========================================================================
# 8. QUERY REWRITING - Extract core search terms
# ========================================================================

def rewrite_query_for_search(query: str) -> str:
    """
    Rewrite user query to extract the core searchable claim.
    Removes filler words, question wrappers, and focuses on key entities.
    """
    if not query or not query.strip():
        return query
    
    q = query.strip()
    
    # Remove question prefixes
    _question_prefixes = [
        'هل صحيح أن', 'هل صحيح ان', 'هل صح أن', 'هل صح ان',
        'سمعت أن', 'سمعت ان', 'قالوا أن', 'قالوا ان',
        'يقولون أن', 'يقولون ان', 'شسمع', 'يكولون',
        'صحيح', 'هل', 'شنو', 'شكو ماكو',
    ]
    for prefix in sorted(_question_prefixes, key=len, reverse=True):
        if q.startswith(prefix + ' '):
            q = q[len(prefix):].strip()
            break
        if q.startswith(prefix):
            q = q[len(prefix):].strip()
            break
    
    # Remove trailing question marks
    q = q.rstrip('؟?').strip()
    
    # Remove filler phrases
    _fillers = ['من فضلك', 'لو سمحت', 'ممكن', 'أريد أعرف', 'اريد اعرف',
                'أبي أعرف', 'ابي اعرف']
    for filler in _fillers:
        q = q.replace(filler, '').strip()
    
    # Clean up extra spaces
    import re
    q = re.sub(r'\s+', ' ', q).strip()
    
    if q and q != query.strip():
        logger.debug(f"Query rewritten: '{query[:40]}' → '{q[:40]}'")
    
    return q if q else query.strip()


def generate_alternative_queries(query: str) -> list:
    """
    Generate alternative query formulations for multi-query search.
    Returns up to 3 alternative queries to try when primary search is weak.
    """
    alternatives = []
    q = query.strip()
    words = q.split()
    
    if len(words) < 2:
        return alternatives
    
    # Strategy 1: Key entities only (nouns, proper nouns)
    # Remove common verbs and particles
    _skip_words = {
        'هل', 'من', 'في', 'على', 'إلى', 'الى', 'عن', 'أن', 'ان',
        'هو', 'هي', 'هم', 'كان', 'كانت', 'يكون', 'تكون',
        'تم', 'يتم', 'سوف', 'قد', 'لقد', 'إن', 'ان', 'مع',
        'هذا', 'هذه', 'ذلك', 'تلك', 'الذي', 'التي',
    }
    key_words = [w for w in words if w not in _skip_words and len(w) > 2]
    if key_words and len(key_words) < len(words):
        alt1 = ' '.join(key_words)
        if alt1 != q:
            alternatives.append(alt1)
    
    # Strategy 2: First half + last keyword (for long queries)
    if len(words) >= 6:
        alt2 = ' '.join(words[:3] + words[-2:])
        if alt2 not in alternatives:
            alternatives.append(alt2)
    
    # Strategy 3: Semantic expansion — add topic key if any query word matches synonyms
    for word in words:
        for key, synonyms in TOPIC_KEYWORDS.items():
            if word in synonyms and key != word:
                # Append the canonical topic key to increase recall
                alt3 = ' '.join((key_words or words) + [key])
                if alt3 != q and alt3 not in alternatives:
                    alternatives.append(alt3)
                break

    return alternatives[:3]


# ========================================================================
# 9. SOURCE FRESHNESS SCORING
# ========================================================================

def calculate_freshness_boost(article_date: str, query_date_context: dict = None) -> float:
    """
    Calculate a freshness multiplier for a source based on its date.
    More recent articles get higher scores.
    Returns: multiplier (1.0 = neutral, up to 1.2 = very fresh, down to 0.85 = old)
    """
    if not article_date:
        return 0.95  # Slight penalty for undated articles

    from datetime import datetime

    # Parse the full timestamp when one is stored. The previous version read
    # article_date[:10] and discarded the time, which made every article look
    # up to 24 hours older than it is: a piece published today at 14:03 was
    # treated as published at 00:00. With a six-hour top tier that made the
    # tier unreachable outside the small hours; the date-only fallback below
    # still covers rows that carry no time component.
    article_dt = None
    for fmt, width in (("%Y-%m-%d %H:%M:%S", 19), ("%Y-%m-%dT%H:%M:%S", 19), ("%Y-%m-%d", 10)):
        try:
            article_dt = datetime.strptime(article_date[:width], fmt)
            break
        except (ValueError, TypeError):
            continue
    if article_dt is None:
        return 0.95

    now = datetime.now()
    age_hours = (now - article_dt).total_seconds() / 3600

    # Windows sized for news verification rather than a live newswire: a user
    # pastes a post days after seeing it, so "recent" has to mean days. The
    # multipliers are unchanged; only the boundaries are stretched.
    if age_hours <= 48:            # up to 2 days: still current news
        return 1.20
    elif age_hours <= 168:         # up to 1 week
        return 1.15
    elif age_hours <= 336:         # up to 2 weeks
        return 1.08
    elif age_hours <= 720:         # up to 1 month: neutral
        return 1.0
    elif age_hours <= 2160:        # up to 3 months: slight penalty
        return 0.92
    else:                          # archival
        return 0.85


# ========================================================================
# 10. EVIDENCE GROUNDING - Validate LLM claims are in sources
# ========================================================================

def validate_grounding(verdict: str, contexts: list) -> dict:
    """
    Check if the LLM's response is grounded in the provided sources.
    Returns grounding analysis with score and details.

    Measures overlap on the COMBINED substantive content, not sentence by
    sentence. The verification/question prompts explicitly ask for a
    Chain-of-Thought answer with numbered section headers (e.g.
    "**1) الادعاء الرئيسي:**") — splitting into sentences and scoring each
    one independently means every header line (near-zero word overlap by
    construction) drags the average down and can discard an otherwise
    well-grounded, correctly-reasoned answer. A single aggregate score is
    robust to that structure while still catching answers with no real
    connection to the sources.
    """
    if not verdict or not contexts:
        return {'grounded': False, 'score': 0.0, 'issues': ['no_context']}

    # Build a combined source text for checking
    source_text = ' '.join(
        f"{ctx.get('title', '')} {ctx.get('body', '')}" for ctx in contexts
    ).lower()
    source_words = set(source_text.split())

    # Extract key claims from the verdict (sentences with factual assertions)
    import re
    verdict_lines = [s.strip() for s in re.split(r'[.\n]', verdict) if len(s.strip()) > 10]

    content_lines = []
    for line in verdict_lines:
        # Skip meta-lines (confidence labels, citation footer, etc.)
        if any(skip in line for skip in ['الحكم:', 'الحكم النهائي', 'درجة الثقة', 'المصدر:', 'http']):
            continue
        # Skip Chain-of-Thought structural headers/labels — a short line
        # ending in ':' (e.g. "**2) المصادر التي تتناول الموضوع:**") is a
        # section marker, not a claim that needs grounding.
        header_stripped = line.strip('* ').strip()
        if header_stripped.endswith(':') and len(header_stripped) < 60:
            continue
        content_lines.append(line)

    if not content_lines:
        return {'grounded': True, 'score': 1.0, 'issues': []}

    combined = ' '.join(content_lines).lower()
    content_words = set(w for w in combined.split() if len(w) > 2)
    overlap_words = content_words & source_words
    score = len(overlap_words) / max(len(content_words), 1)

    # Threshold set at 0.3, not 0.4-0.5: a correctly-reasoned CoT answer
    # mixes verbatim-quoted evidence (high overlap) with the LLM's own
    # inference/commentary sentences (necessarily low overlap — that's what
    # reasoning IS), so even honest, well-grounded answers commonly land
    # around 0.35-0.45 rather than near 1.0.
    ungrounded = [] if score >= 0.3 else [l[:60] for l in content_lines[:3]]

    return {
        'grounded': score >= 0.3,
        'score': round(score, 2),
        'grounded_count': len(overlap_words),
        'total_claims': len(content_words),
        'ungrounded_claims': ungrounded,
        'issues': ungrounded,
    }


# ========================================================================
# 11. FACTUAL CONSISTENCY - entity and number substitution detection
# ========================================================================

def _numbers_in(text: str) -> set:
    """Digit sequences, after unifying Eastern Arabic numerals."""
    t = (text or "").translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return set(re.findall(r"[0-9]+", t))


def _gazetteer_hits(text: str, gazetteer: Dict) -> set:
    """Canonical names from a gazetteer that occur in the text."""
    t = text or ""
    found = set()
    for canonical, variants in gazetteer.items():
        for v in variants:
            if v and v in t:
                found.add(canonical)
                break
    return found


def check_factual_consistency(claim: str, contexts: list, best_sim: float = 0.0,
                              min_sim: float = 0.60) -> Dict:
    """
    Catch single-token factual substitutions that retrieval scoring cannot see.

    Motivating failure: a claim identical to its source except that one
    province, ministry or number has been swapped keeps essentially the same
    cosine/Jaccard similarity as the faithful version, so every retrieval-only
    configuration accepts both. Negated claims are caught because they carry an
    explicit particle; substitutions carry no such marker.

    The test is deliberately narrow: a CONFLICT WITHIN A CATEGORY. It fires
    only when the claim and its own supporting evidence each name something of
    the same kind and those names are disjoint (claim says Baghdad, evidence
    says Najaf). A faithful paraphrase rewords, it does not swap one province
    for another, so this stays quiet on legitimate rewording. Numbers are
    treated the same way: a claim number is a conflict only when the evidence
    reports numbers of its own and the claim's number is absent from all of them.

    Runs only when best_sim >= min_sim, i.e. when the evidence is actually about
    the same event; below that the claim is unsupported anyway and this check
    would say nothing useful.
    """
    result = {'consistent': True, 'conflicts': [], 'checked': False}
    if not claim or not contexts or best_sim < min_sim:
        return result

    from constants import IRAQ_PROVINCES, IRAQ_MINISTRIES

    evidence = " ".join(
        f"{c.get('title','')} {c.get('body','')}" for c in contexts[:5]
    )
    result['checked'] = True

    # --- provinces ---
    c_prov = _gazetteer_hits(claim, IRAQ_PROVINCES)
    e_prov = _gazetteer_hits(evidence, IRAQ_PROVINCES)
    if c_prov and e_prov and not (c_prov & e_prov):
        result['conflicts'].append({
            'type': 'province',
            'in_claim': sorted(c_prov),
            'in_evidence': sorted(e_prov),
        })

    # --- ministries / government bodies ---
    c_min = _gazetteer_hits(claim, IRAQ_MINISTRIES)
    e_min = _gazetteer_hits(evidence, IRAQ_MINISTRIES)
    if c_min and e_min and not (c_min & e_min):
        result['conflicts'].append({
            'type': 'ministry',
            'in_claim': sorted(c_min),
            'in_evidence': sorted(e_min),
        })

    # --- numbers ---
    c_num = _numbers_in(claim)
    e_num = _numbers_in(evidence)
    if c_num and e_num:
        unmatched = c_num - e_num
        # ignore years and short ordinals: they are frequently reworded
        unmatched = {n for n in unmatched if len(n) >= 2 and not (1900 <= int(n) <= 2100)}
        if unmatched:
            result['conflicts'].append({
                'type': 'number',
                'in_claim': sorted(unmatched),
                'in_evidence': sorted(e_num)[:10],
            })

    result['consistent'] = not result['conflicts']
    if result['conflicts']:
        kinds = ", ".join(c['type'] for c in result['conflicts'])
        logger.info(f"Factual consistency: CONFLICT ({kinds})")
    return result
