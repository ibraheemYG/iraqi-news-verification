"""
Memory Module - Learning from past queries, feedback, and corrections.
Stores query history and uses it to improve future answers.
"""
import os
import sqlite3
import json
import time
from arabic_matching import contains_phrase
from resource_lock import serialized, MEMORY_LOCK
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple

from constants import logger

_mem_conn: Optional[sqlite3.Connection] = None
_DB_PATH = os.path.join(os.path.dirname(__file__), "memory.db")


@serialized(MEMORY_LOCK)
def init_memory(db_path: str = None):
    """Initialize the memory database."""
    global _mem_conn, _DB_PATH
    if db_path:
        _DB_PATH = db_path
    
    _mem_conn = sqlite3.connect(_DB_PATH, check_same_thread=False)
    _mem_conn.execute("PRAGMA journal_mode=WAL")
    
    cur = _mem_conn.cursor()
    
    # --- Query History: stores every query and its result ---
    cur.execute("""
        CREATE TABLE IF NOT EXISTS query_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query TEXT NOT NULL,
            query_normalized TEXT,
            intent TEXT,
            status TEXT,
            verdict TEXT,
            confidence REAL,
            best_sim REAL,
            source_url TEXT,
            timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
            feedback INTEGER DEFAULT 0,
            feedback_note TEXT
        )
    """)
    
    # --- Corrections: when user says answer was wrong ---
    cur.execute("""
        CREATE TABLE IF NOT EXISTS corrections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query TEXT NOT NULL,
            wrong_status TEXT,
            correct_status TEXT,
            user_note TEXT,
            timestamp TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # --- Query Patterns: aggregated patterns for common questions ---
    cur.execute("""
        CREATE TABLE IF NOT EXISTS query_patterns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pattern_key TEXT UNIQUE NOT NULL,
            total_asks INTEGER DEFAULT 1,
            positive_feedback INTEGER DEFAULT 0,
            negative_feedback INTEGER DEFAULT 0,
            avg_confidence REAL DEFAULT 0,
            best_verdict TEXT,
            best_status TEXT,
            last_updated TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Indexes
    cur.execute("CREATE INDEX IF NOT EXISTS idx_qh_query ON query_history(query_normalized)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_qh_time ON query_history(timestamp)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_corr_query ON corrections(query)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_patterns_key ON query_patterns(pattern_key)")
    
    _mem_conn.commit()
    logger.info("Memory module initialized")


@serialized(MEMORY_LOCK)
def _ensure_conn():
    """Ensure connection is ready."""
    global _mem_conn
    if _mem_conn is None:
        init_memory()


def _make_pattern_key(query: str) -> str:
    """
    Create a normalized pattern key from a query.
    This groups similar queries together.
    """
    if not query:
        return ""
    q = query.strip()
    # Remove question marks
    q = q.replace('؟', '').replace('?', '')
    # Normalize alef variants
    q = q.replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا')
    q = q.replace('ة', 'ه')
    # Remove extra spaces
    q = ' '.join(q.split())
    # Version the key so legacy bag-of-words cache entries cannot be reused.
    return 'v2:' + q


# ========================================================================
# RECORDING
# ========================================================================

@serialized(MEMORY_LOCK)
def record_query(
    query: str,
    intent: str = None,
    status: str = None,
    verdict: str = None,
    confidence: float = None,
    best_sim: float = None,
    source_url: str = None,
    query_normalized: str = None,
):
    """Record a query and its result in history."""
    _ensure_conn()
    try:
        _mem_conn.execute(
            """INSERT INTO query_history
               (query, query_normalized, intent, status, verdict, confidence, best_sim, source_url, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (query, query_normalized or query, intent, status,
             (verdict or "")[:1000],  # Limit verdict size
             confidence, best_sim, source_url,
             datetime.now().isoformat())
        )
        
        # Update pattern stats — also refresh best_verdict when new confidence is higher
        pkey = _make_pattern_key(query)
        if pkey:
            _mem_conn.execute(
                """INSERT INTO query_patterns (pattern_key, total_asks, avg_confidence, best_verdict, best_status, last_updated)
                   VALUES (?, 1, ?, ?, ?, ?)
                   ON CONFLICT(pattern_key) DO UPDATE SET
                       total_asks = total_asks + 1,
                       avg_confidence = (avg_confidence * total_asks + ?) / (total_asks + 1),
                       best_verdict = CASE WHEN ? > avg_confidence THEN ? ELSE best_verdict END,
                       best_status  = CASE WHEN ? > avg_confidence THEN ? ELSE best_status  END,
                       last_updated = ?
                """,
                (pkey, confidence or 0, (verdict or "")[:500], status,
                 datetime.now().isoformat(),
                 confidence or 0,
                 confidence or 0, (verdict or "")[:500],
                 confidence or 0, status,
                 datetime.now().isoformat())
            )
        
        _mem_conn.commit()
    except Exception as e:
        logger.warning(f"Memory record error: {e}")


# ========================================================================
# RETRIEVAL & LEARNING
# ========================================================================

_TIME_SENSITIVE_KEYWORDS = {
    'غداً', 'غدا', 'باجر', 'باچر', 'بكرة',
    'اليوم', 'هسة', 'الان', 'الآن',
    'أمس', 'امس', 'البارحة',
    'عطلة', 'تعطيل', 'إجازة', 'اجازة',
    'سعر', 'أسعار', 'اسعار', 'دولار',
}
_CACHE_TTL_HOURS = 6   # استعلامات زمنية حساسة تنتهي بعد 6 ساعات


@serialized(MEMORY_LOCK)
def find_similar_past_query(query: str) -> Optional[Dict]:
    """
    Check if a very similar query was asked before with high confidence.
    Returns the cached answer if the system is confident in it.
    Time-sensitive queries (holidays, prices, today/tomorrow) expire after TTL.
    """
    _ensure_conn()
    try:
        pkey = _make_pattern_key(query)
        if not pkey:
            return None

        row = _mem_conn.execute(
            """SELECT pattern_key, total_asks, positive_feedback, negative_feedback,
                      avg_confidence, best_verdict, best_status, last_updated
               FROM query_patterns
               WHERE pattern_key = ?""",
            (pkey,)
        ).fetchone()

        if not row:
            return None

        _, total, pos, neg, avg_conf, best_verdict, best_status, last_updated = row

        # Check TTL for time-sensitive queries
        words = set(query.split())
        is_time_sensitive = bool(words & _TIME_SENSITIVE_KEYWORDS) or any(
            contains_phrase(query, kw) for kw in _TIME_SENSITIVE_KEYWORDS if len(kw) > 3
        )
        if is_time_sensitive and last_updated:
            try:
                updated_dt = datetime.fromisoformat(last_updated)
                age_hours = (datetime.now() - updated_dt).total_seconds() / 3600
                if age_hours > _CACHE_TTL_HOURS:
                    logger.info(f"Memory TTL expired ({age_hours:.1f}h > {_CACHE_TTL_HOURS}h) for time-sensitive query")
                    return None
            except Exception:
                pass

        # Only reuse if asked multiple times with high confidence
        if total >= 3 and avg_conf and avg_conf >= 60:
            logger.info(f"Memory hit: pattern asked {total}x, conf={avg_conf:.0f}%")
            return {
                'verdict': best_verdict,
                'status': best_status,
                'from_memory': True,
                'times_asked': total,
                'confidence': avg_conf,
            }

        return None
    except Exception as e:
        logger.warning(f"Memory lookup error: {e}")
        return None


@serialized(MEMORY_LOCK)
def get_query_stats() -> Dict:
    """Get aggregate statistics for the admin panel."""
    _ensure_conn()
    try:
        stats = {}
        
        row = _mem_conn.execute("SELECT COUNT(*) FROM query_history").fetchone()
        stats['total_queries'] = row[0] if row else 0
        
        row = _mem_conn.execute("SELECT COUNT(*) FROM query_history WHERE feedback = 1").fetchone()
        stats['positive_feedback'] = row[0] if row else 0
        
        row = _mem_conn.execute("SELECT COUNT(*) FROM query_history WHERE feedback = -1").fetchone()
        stats['negative_feedback'] = row[0] if row else 0
        
        row = _mem_conn.execute("SELECT COUNT(*) FROM corrections").fetchone()
        stats['corrections'] = row[0] if row else 0
        
        row = _mem_conn.execute("SELECT COUNT(*) FROM query_patterns WHERE total_asks >= 2").fetchone()
        stats['repeated_patterns'] = row[0] if row else 0
        
        # Recent queries
        rows = _mem_conn.execute(
            "SELECT query, status, confidence, feedback FROM query_history ORDER BY id DESC LIMIT 10"
        ).fetchall()
        stats['recent'] = [
            {'query': r[0][:60], 'status': r[1], 'confidence': r[2], 'feedback': r[3]}
            for r in rows
        ]
        
        return stats
    except Exception as e:
        logger.warning(f"Stats error: {e}")
        return {}
