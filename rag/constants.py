# constants.py
# Centralized constants for the RAG pipeline - reduces code duplication

import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("rag")

# --- Holiday/Vacation Related Terms ---
HOLIDAY_TERMS = [
    'تعطيل', 'تعليق الدوام', 'تعطيل الدوام', 'عطلة', 'إجازة', 'اجازة',
    'توقف الدوام', 'تعطيل المدارس', 'تعطيل الجامعات', 'الدوام الرسمي',
    'عطلة رسمية', 'عطلة محلية', 'دوام المدارس', 'دوام الجامعات',
    'قرار تعطيل', 'بيان تعطيل'
]

# --- Time Markers ---
TOMORROW_MARKERS = ['غداً', 'غدا', 'باجر', 'باچر', 'بكرة']
TODAY_MARKERS = ['اليوم', 'هسة', 'الان', 'الآن']
YESTERDAY_MARKERS = ['أمس', 'امس', 'البارحة']

# --- Scope Markers ---
ALL_IRAQ_MARKERS = [
    'عموم العراق', 'في عموم العراق', 'جميع المحافظات', 'عموم المحافظات',
    'كافة المحافظات', 'في العراق كافة', 'على عموم المحافظات'
]
SOME_PROVINCES_MARKERS = ['بعض المحافظات', 'عدد من المحافظات', 'بعضها', 'بعدد من المحافظات']

# --- Iraqi Provinces with Variants ---
IRAQ_PROVINCES = {
    'بغداد': ['بغداد', 'محافظة بغداد'],
    'البصرة': ['البصرة', 'محافظة البصرة'],
    'نينوى': ['نينوى', 'نينوىٰ', 'الموصل', 'محافظة نينوى'],
    'الأنبار': ['الأنبار', 'الانبار', 'محافظة الأنبار', 'محافظة الانبار'],
    'كربلاء': ['كربلاء', 'كربلاء المقدسة', 'محافظة كربلاء'],
    'النجف': ['النجف', 'النجف الأشرف', 'محافظة النجف'],
    'ديالى': ['ديالى', 'محافظة ديالى'],
    'صلاح الدين': ['صلاح الدين', 'محافظة صلاح الدين'],
    'بابل': ['بابل', 'محافظة بابل', 'الحلة'],
    'واسط': ['واسط', 'محافظة واسط', 'الكوت'],
    'ميسان': ['ميسان', 'محافظة ميسان', 'العمارة'],
    'المثنى': ['المثنى', 'محافظة المثنى', 'السماوة'],
    'ذي قار': ['ذي قار', 'ذيقار', 'محافظة ذي قار', 'الناصرية'],
    'القادسية': ['القادسية', 'محافظة القادسية', 'الديوانية'],
    'كركوك': ['كركوك', 'محافظة كركوك'],
    'السليمانية': ['السليمانية', 'محافظة السليمانية'],
    'أربيل': ['أربيل', 'اربيل', 'محافظة أربيل', 'محافظة اربيل'],
    'دهوك': ['دهوك', 'محافظة دهوك'],
    'إقليم كردستان': ['إقليم كردستان', 'اقليم كردستان', 'كردستان'],
}

# --- Government bodies, for same-category conflict detection ---
# Used by intelligence.check_factual_consistency(): a claim naming one
# ministry while its own supporting evidence names a different one is a
# factual substitution, not a paraphrase.
IRAQ_MINISTRIES = {
    'الداخلية':      ['وزارة الداخلية', 'الداخلية العراقية'],
    'الدفاع':        ['وزارة الدفاع', 'الدفاع العراقية'],
    'النفط':         ['وزارة النفط'],
    'التربية':       ['وزارة التربية'],
    'التعليم العالي':['وزارة التعليم العالي', 'التعليم العالي والبحث العلمي'],
    'الصحة':         ['وزارة الصحة'],
    'المالية':       ['وزارة المالية'],
    'التجارة':       ['وزارة التجارة'],
    'الكهرباء':      ['وزارة الكهرباء'],
    'العمل':         ['وزارة العمل', 'العمل والشؤون الاجتماعية'],
    'الخارجية':      ['وزارة الخارجية'],
    'العدل':         ['وزارة العدل'],
    'النقل':         ['وزارة النقل'],
    'الزراعة':       ['وزارة الزراعة'],
    'الاعمار':       ['وزارة الاعمار', 'وزارة الإعمار', 'الإعمار والإسكان'],
    'الموارد المائية':['وزارة الموارد المائية'],
    'الثقافة':       ['وزارة الثقافة'],
    'الشباب':        ['وزارة الشباب', 'الشباب والرياضة'],
    'الاتصالات':     ['وزارة الاتصالات'],
    'التخطيط':       ['وزارة التخطيط'],
    'الهجرة':        ['وزارة الهجرة', 'الهجرة والمهجرين'],
    'الصناعة':       ['وزارة الصناعة', 'الصناعة والمعادن'],
}

# --- Arabic Day Names ---
ARABIC_DAYS = {
    'Monday': 'الاثنين',
    'Tuesday': 'الثلاثاء',
    'Wednesday': 'الأربعاء',
    'Thursday': 'الخميس',
    'Friday': 'الجمعة',
    'Saturday': 'السبت',
    'Sunday': 'الأحد'
}

# --- Question Detection ---
QUESTION_WORDS = [
    "هل", "ماذا", "متى", "أين", "لماذا", "كيف", "من", "بكم", "كم",
    "شنو", "شكو", "شلون"
]

# --- Casual Message Detection ---
CASUAL_KEYWORDS = [
    "مرحبا", "مرحباً", "اهلا", "أهلا", "هلا", "السلام",
    "صباح", "مساء", "شكرا", "شكراً", "تحية"
]

# --- Topic Keywords for Smart Source Selection ---
TOPIC_KEYWORDS = {
    "عطلة": ["عطلة", "تعطيل", "دوام", "اجازة", "إجازة", "توقف"],
    "راتب": ["راتب", "رواتب", "مالية", "صرف", "تمويل"],
    "امتحان": ["امتحان", "امتحانات", "اختبار", "نتائج", "درجات"],
    "اسعار": ["سعر", "اسعار", "أسعار", "دولار", "دينار", "صرف"],
    "حادث": ["حادث", "انفجار", "حريق", "اصابة", "وفاة", "ضحايا"],
    "قرار": ["قرار", "أمر", "توجيه", "تعليمات", "اعلان"],
}

# --- URL Source Humanization ---
URL_SOURCE_MAPPING = {
    "moe.gov.iq": "موقع وزارة التربية",
    "moedu.gov.iq": "موقع وزارة التربية",
    "mohesr.gov.iq": "موقع وزارة التعليم العالي",
    "moi.gov.iq": "موقع وزارة الداخلية",
    "mod.mil.iq": "موقع وزارة الدفاع",
    "oil.gov.iq": "موقع وزارة النفط",
    "pmo.iq": "موقع رئاسة الوزراء",
    "facebook.com": "فيسبوك",
    "x.com": "تويتر",
    "twitter.com": "تويتر",
    "instagram.com": "إنستغرام",
    "youtube.com": "يوتيوب",
}

# --- Vector Store Settings ---
DEFAULT_SIM_THRESHOLD = 0.40
DEFAULT_TOP_K = 8
EMBEDDING_MAX_LENGTH = 512      # must match vector_store._embed_text() and eval scripts
EMBEDDING_MODEL = "asafaya/bert-base-arabic"

# --- Freshness Boost (step-function by age, applied in intelligence.py) ---
# Boost multipliers per age bucket — newer news gets higher weight in scoring.
# Actual implementation uses these buckets:
#   ≤6h  → 1.20 | ≤24h → 1.15 | ≤48h → 1.08 | ≤7d  → 1.00
#   ≤30d → 0.92 | >30d → 0.85
FRESHNESS_BOOST_RECENT   = 1.20   # ≤ 6 hours
FRESHNESS_BOOST_TODAY    = 1.15   # ≤ 24 hours
FRESHNESS_BOOST_2DAYS    = 1.08   # ≤ 48 hours
FRESHNESS_BOOST_WEEK     = 1.00   # ≤ 7 days
FRESHNESS_BOOST_MONTH    = 0.92   # ≤ 30 days
FRESHNESS_BOOST_OLD      = 0.85   # > 30 days

# --- LLM Settings ---
DEFAULT_LLM_TEMPERATURE = 0.08  # Lower for more deterministic, factual responses
DEFAULT_LLM_TOP_P = 0.85
DEFAULT_LLM_TOP_K = 40
# gpt-oss-120b reasons before it answers, and its hidden reasoning counts against
# this cap. At 700, 4 of the first 30 evaluation claims spent the whole budget
# reasoning and returned an empty answer, which the pipeline reports as an error.
DEFAULT_LLM_MAX_TOKENS = 2000

GEMINI_MODELS = [
    "models/gemini-2.5-flash",
    "models/gemini-2.5-pro",
    "models/gemini-2.0-flash",
    "models/gemini-flash-latest",
    "models/gemini-pro-latest"
]

# Groq inference models (fastest open-weights LLMs). Order = fallback chain:
# primary first, smaller/cheaper later in case of rate-limits or 5xx.
GROQ_MODELS = [
    "llama-3.3-70b-versatile",   # primary — best Arabic quality
    "llama-3.1-8b-instant",      # fast fallback
    "gemma2-9b-it",              # last-resort fallback
]
