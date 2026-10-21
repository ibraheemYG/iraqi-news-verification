import os
import sys
import sqlite3
import re
from resource_lock import serialized, VECTOR_LOCK
from typing import List, Dict, Tuple

import numpy as np
import torch
from transformers import logging as tf_logging

# Retrieval stack, chosen from measured results rather than assumption
# (see evaluation_results_claims/):
#
#   embeddings  Arabic SBERT, not raw mean-pooled AraBERT. On short claim
#               queries raw AraBERT put the correct source article at rank 1
#               only 42.9% of the time (22.5% once the claim was genuinely
#               reworded); the STS-trained model reaches 75.5% / 55.1%.
#   lexical     TF-IDF, not Jaccard. Jaccard weights every token equally and
#               so cannot exploit the rare entity names that identify a claim;
#               swapping it in lifts rank-1 retrieval from 88% to 96%.
#   fusion      per-query min-max normalisation before the weighted sum. The
#               previous code summed raw scores whose scales differ by 40-76x
#               (cosine mean 0.658 vs Jaccard 0.016 vs TF-IDF 0.009), so the
#               nominal 0.8/0.2 split was really ~99% cosine.
#
# On deeply reworded queries the 50/50 SBERT+TF-IDF fusion beats either
# component alone (83.7% vs 77.6% lexical, 55.1% semantic), which is what
# justifies keeping a hybrid at all.
DEFAULT_DB = "vectors_sbert.db"
EMBED_MODEL = "Omartificial-Intelligence-Space/Arabert-all-nli-triplet-Matryoshka"
SEMANTIC_WEIGHT = 0.5
LEXICAL_WEIGHT = 0.5

_conn: sqlite3.Connection | None = None
_model = None
_tfidf = None          # fitted TfidfVectorizer
_tfidf_matrix = None   # L2-normalised KB matrix
_tfidf_urls = None     # row order of _tfidf_matrix


@serialized(VECTOR_LOCK)
def init_vector_store(db_name: str = DEFAULT_DB, model_name: str = EMBED_MODEL):
    global _conn, _model

    # Initialize SQLite
    _conn = sqlite3.connect(db_name, check_same_thread=False)
    cur = _conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS articles (
            url TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            date TEXT,
            embedding BLOB NOT NULL
        )
        """
    )
    _conn.commit()

    # Patch sys.stderr.flush to avoid OSError on Windows/Streamlit (tqdm issue)
    _orig_stderr = sys.stderr
    try:
        if not hasattr(sys.stderr, '_original_flush'):
            _real_flush = getattr(sys.stderr, 'flush', None)
            def _safe_flush():
                try:
                    if _real_flush:
                        _real_flush()
                except OSError:
                    pass
            sys.stderr.flush = _safe_flush
            sys.stderr._original_flush = _real_flush

        _prev_verbosity = tf_logging.get_verbosity()
        tf_logging.set_verbosity_error()
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        os.environ["TQDM_DISABLE"] = "1"
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(model_name)
        tf_logging.set_verbosity(_prev_verbosity)
    finally:
        # Restore original stderr
        if hasattr(_orig_stderr, '_original_flush'):
            _orig_stderr.flush = _orig_stderr._original_flush
            del _orig_stderr._original_flush

    _build_tfidf_index()


@serialized(VECTOR_LOCK)
def _build_tfidf_index():
    """Fit the lexical index over the current KB. Cheap enough (a few thousand
    documents) to rebuild whenever the store is opened or articles are added."""
    global _tfidf, _tfidf_matrix, _tfidf_urls
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize as sk_normalize

    rows = _conn.execute("SELECT url, title, body FROM articles").fetchall()
    if not rows:
        _tfidf, _tfidf_matrix, _tfidf_urls = None, None, []
        return
    _tfidf_urls = [r[0] for r in rows]
    corpus = [f"{r[1]} {r[2]}" for r in rows]
    _tfidf = TfidfVectorizer(max_features=50000, sublinear_tf=True)
    _tfidf_matrix = sk_normalize(_tfidf.fit_transform(corpus), norm="l2")


# ---------------- Arabic Normalization & Tokenization ---------------- #
_ALEF_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه"})
_EASTERN_NUMS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0657-\u065F\u0670\u06D6-\u06ED]")
_NON_LETTER_RE = re.compile(r"[^\u0621-\u063A\u0641-\u064A0-9\s]")

# NOTE: Hand-built name/alias maps were removed. The whole point of using a
# transformer encoder (AraBERT) is that synonyms cluster in the embedding
# space — replacing tokens manually fights the model's own signal and won't
# generalize beyond the maintained list. We keep only the light orthographic
# normalization below, which is known to help BERT-family models trained on
# normalized Arabic text.


def _normalize_ar(text: str) -> str:
    if not text:
        return ""
    t = text.strip()
    t = _DIACRITICS_RE.sub("", t)
    t = t.replace("ـ", "")
    t = t.translate(_ALEF_MAP)
    t = t.translate(_EASTERN_NUMS)
    t = _NON_LETTER_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t)
    return t


def _token_set(text: str) -> set:
    normalized = _normalize_ar(text)
    toks = [w for w in normalized.split() if len(w) >= 2]
    return set(toks)


@serialized(VECTOR_LOCK)
def _embed_text(text: str) -> List[float]:
    """Encode with the sentence-embedding model.

    Pooling and L2 normalisation are handled inside SentenceTransformer, so the
    hand-written mean-pool that the AraBERT path needed is gone. Output is still
    a 768-dim unit vector, so stored embeddings keep the same format and cosine
    similarity remains a plain dot product.
    """
    normalized = _normalize_ar(text) if text else ""
    vec = _model.encode(normalized, normalize_embeddings=True,
                        convert_to_numpy=True).astype(np.float32)
    return vec.tolist()


@serialized(VECTOR_LOCK)
def upsert_articles(articles: List[Dict], progress_callback=None):
    """Insert articles with embeddings, SKIPPING URLs already in the DB.

    Skipping existing URLs avoids re-running AraBERT on thousands of duplicates
    during deep historical fetches — turns hour-long ingests into seconds.

    Args:
        articles: list of {title, body, url, date}
        progress_callback: optional fn(processed:int, total:int, new:int)
    """
    global _conn
    if _conn is None:
        raise RuntimeError("Vector store not initialized. Call init_vector_store() first.")

    cur = _conn.cursor()

    # Pull all existing URLs in one query — far cheaper than per-row SELECTs.
    cur.execute("SELECT url FROM articles")
    existing_urls = {row[0] for row in cur.fetchall()}

    new_articles = [a for a in articles if a.get("url") and a["url"] not in existing_urls]
    skipped = len(articles) - len(new_articles)

    added = 0
    total = len(new_articles)
    for idx, a in enumerate(new_articles, 1):
        try:
            text = f"Title: {a['title']}\nBody: {a['body']}"
            emb = _embed_text(text)
            emb_blob = np.asarray(emb, dtype=np.float32).tobytes()
            cur.execute(
                "INSERT OR IGNORE INTO articles (url, title, body, date, embedding) "
                "VALUES (?, ?, ?, ?, ?)",
                (a["url"], a["title"], a["body"], a.get("date"), emb_blob),
            )
            added += 1

            # Commit every 50 inserts so progress is durable
            if added % 50 == 0:
                _conn.commit()

            if progress_callback:
                progress_callback(idx, total, added)
        except Exception as e:
            print(f"Embedding/upsert failed for {a.get('url')}: {e}")

    _conn.commit()
    if added:
        # the lexical index is fitted over the KB, so new articles are invisible
        # to it until it is refitted
        _build_tfidf_index()
    print(f"VectorStore: added {added} new articles, skipped {skipped} duplicates.")
    return {"added": added, "skipped": skipped, "total_input": len(articles)}


DEFAULT_SIM_THRESHOLD = float(os.getenv("SIM_THRESHOLD", "0.40"))


@serialized(VECTOR_LOCK)
def search(query: str, top_k: int = 8, threshold: float = DEFAULT_SIM_THRESHOLD) -> Tuple[List[Dict], bool, float]:
    """Return top_k most similar articles to the query embedding.
    Returns (contexts, is_relevant, best_similarity_score)
    """
    global _conn
    if _conn is None:
        raise RuntimeError("Vector store not initialized. Call init_vector_store() first.")

    qvec = np.array(_embed_text(query), dtype=np.float32)
    q_tokens = _token_set(query)

    cur = _conn.cursor()
    cur.execute("SELECT url, title, body, date, embedding FROM articles")
    rows = cur.fetchall()
    if not rows:
        return [], False, 0.0

    sims: List[Tuple[float, Dict]] = []

    # Import official channels list to boost their score
    try:
        from config import OFFICIAL_MINISTRY_CHANNELS
    except ImportError:
        OFFICIAL_MINISTRY_CHANNELS = []

    # Import freshness scoring
    try:
        from intelligence import calculate_freshness_boost
    except ImportError:
        calculate_freshness_boost = None

    # --- Lexical scores for the whole KB in one shot ---
    # TF-IDF replaces the previous Jaccard overlap and also supersedes the
    # rare-token boost that used to sit here: IDF already weights corpus-rare
    # terms, so keeping a separate hand-tuned bonus would count the same
    # evidence twice.
    lex_by_url = {}
    if _tfidf is not None:
        qv = _tfidf.transform([query])
        from sklearn.preprocessing import normalize as sk_normalize
        qv = sk_normalize(qv, norm="l2")
        lex_scores = np.asarray((qv @ _tfidf_matrix.T).todense()).ravel()
        lex_by_url = dict(zip(_tfidf_urls, lex_scores))

    # Semantic scores, aligned with the same rows
    sem_by_url, meta = {}, {}
    for url, title, body, date, emb_blob in rows:
        if len((title or "").strip()) + len((body or "").strip()) < 30:
            continue
        try:
            dvec = np.frombuffer(emb_blob, dtype=np.float32)
            sem_by_url[url] = float(np.dot(qvec, dvec))
            meta[url] = (title, body, date)
        except Exception:
            continue
    if not sem_by_url:
        return [], False, 0.0

    # --- Per-query min-max normalisation before fusion ---
    # Semantic and lexical scores live on very different scales, so summing
    # them raw silently hands almost all the weight to whichever scale is
    # larger. Normalising each to [0,1] across the candidate set makes the
    # configured weights mean what they say.
    def _scale(d):
        if not d:
            return {}
        vals = np.fromiter(d.values(), dtype=np.float32)
        lo, hi = float(vals.min()), float(vals.max())
        rng = max(hi - lo, 1e-9)
        return {k: (v - lo) / rng for k, v in d.items()}

    sem_n = _scale(sem_by_url)
    lex_n = _scale({u: lex_by_url.get(u, 0.0) for u in sem_by_url})

    for url in sem_by_url:
        try:
            title, body, date = meta[url]
            sim = sem_by_url[url]
            lex = lex_by_url.get(url, 0.0)
            base_score = SEMANTIC_WEIGHT * sem_n[url] + LEXICAL_WEIGHT * lex_n[url]
            # --- Boost Score for Official Channels ---
            is_official = any(ch.lower() in url.lower() for ch in OFFICIAL_MINISTRY_CHANNELS)
            if is_official:
                base_score *= 1.15
            
            # --- Freshness Boost ---
            if calculate_freshness_boost and date:
                freshness = calculate_freshness_boost(date)
                base_score *= freshness
            
            # Cap at 1.0
            rank_score = min(1.0, base_score)

            # Ranking and relevance are deliberately kept on separate scores.
            # The fused score is min-max normalised WITHIN this query, so the
            # best candidate always lands near 1.0 even when nothing in the KB
            # is actually about the claim — using it for the absolute
            # thresholds downstream (is_relevant, the status bands, the
            # consistency gate) would mark every query relevant. The reported
            # similarity therefore stays the raw semantic cosine, which is an
            # absolute 0-1 quantity comparable across queries, while the fused
            # score is used only to order the candidates.
            final_score = sim

            sims.append(
                (
                    rank_score,
                    {
                        "url": url,
                        "title": title,
                        "body": body[:600],
                        "date": date,
                        "similarity": final_score,
                        "is_official": is_official, # Helpful for UI/LLM
                        "sim_raw": sim,
                        "lexical": lex,
                    },
                )
            )
        except Exception as e:
            continue

    # order by the fused ranking score, but judge relevance on the absolute one
    sims.sort(key=lambda x: x[0], reverse=True)
    top_results = sims[:top_k]
    top_contexts = [item[1] for item in top_results]

    # --- Detailed Logging for Debugging ---
    is_relevant = False
    best_sim = 0.0
    if top_results:
        top_scores = [c["similarity"] for c in top_contexts[:3]]
        best_sim = top_scores[0] if top_scores else 0.0
        print(f"DEBUG: Top 3 absolute similarities: {[f'{score:.4f}' for score in top_scores]}")
        print(f"DEBUG: Threshold is {threshold:.4f}")

        # Consider relevant if ANY of the top 3 results are above the threshold
        if any(score >= threshold for score in top_scores):
            is_relevant = True
            print("DEBUG: Relevance check PASSED. (is_relevant = True)")
        else:
            print("DEBUG: Relevance check FAILED. All top scores are below threshold. (is_relevant = False)")
    else:
        print("DEBUG: No results found in vector store search.")

    return top_contexts, is_relevant, best_sim

@serialized(VECTOR_LOCK)
def get_recent_official_news(limit: int = 5) -> List[Dict]:
    """Retrieve recent news from official sources (ministries) for the UI ticker"""
    global _conn
    if _conn is None:
        init_vector_store()
    
    # Import list of official channels
    try:
        from config import OFFICIAL_MINISTRY_CHANNELS
        # Prepare SQL safe list for LIKE clause or filtering in python
        # Since SQLite doesn't have array types, we fetch recent and filter in python
    except ImportError:
        return []

    cur = _conn.cursor()
    # Fetch more than limit to filter
    cur.execute("SELECT url, title, body, date FROM articles ORDER BY rowid DESC LIMIT 100")
    rows = cur.fetchall()
    
    # Filter out dull administrative content (Activities, protocols, workshops)
    # matching the user's request to exclude "activities and conferences"
    ignore_keywords = [
        "ورشة", "ندوة", "محاضرة", # Training/Academic
        "تهنئة", "تعزية", "تبريك", "نعي", # Social/Protocol
        "مهرجان", "احتفالية", "ماراثون", "فعالية", "فعاليات", # Events
        "حلقة نقاشية", "اجتماع دوري", # Routine meetings
        "مؤتمر علمي", "مؤتمر انتخابي" # Specific non-news conferences
    ]

    official_news = []
    for url, title, body, date in rows:
        # Check if URL belongs to an official channel
        is_official = any(ch.lower() in url.lower() for ch in OFFICIAL_MINISTRY_CHANNELS)
        
        if is_official:
            # Check for non-news keywords
            text_content = f"{title} {body}"
            if any(keyword in text_content for keyword in ignore_keywords):
                continue

            official_news.append({
                "url": url,
                "title": title,
                "body": body,
                "date": date
            })
            if len(official_news) >= limit:
                break
                
    return official_news
