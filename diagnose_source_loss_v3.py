"""
diagnose_source_loss_v3.py
==========================
Why does the source post reach the model for 1,006 claims (evidence_v3.json)
when the fused retriever alone ranks it in the top 20 for about 1,040
(retrieval_independent_v3.json)? The deployed pipeline adds steps between
retrieval and the prompt. This replays the evaluation setting of
capture_evidence_v3.py (frozen KB, pinned clock, memory off, no API call) and
records, for every claim, the stage at which the source post was lost:

  fusion_only   not in the top 20 of plain fusion (no official/freshness boost)
  boosts        in plain-fusion top 20, but pushed out by the official-channel
                boost (x1.15) and the freshness boost
  fallback      in the primary top 20, lost when the multi-query fallback
                (best raw cosine < 0.55) re-sorts by raw cosine and keeps 12
  date_filter   lost in the date filter, which keeps posts within the window
                of the pinned clock plus the 3 best older ones
  reached       source post among the passages given to the model

Also checks that the replayed passages equal evidence_v3.json.
Writes evaluation_results_v3/source_loss_v3.json
"""
import collections, datetime, io, json, os, re, sqlite3, sys

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "evaluation_results_v3", "source_loss_v3.json")
assert not os.path.exists(OUT), "will not overwrite " + OUT
CAPTURED = os.path.join(BASE, "evaluation_results_dataset_v1", "captured.json")
sys.path.insert(0, os.path.join(BASE, "rag"))
sys.path.insert(0, BASE)
os.chdir(os.path.join(BASE, "rag"))
from dotenv import load_dotenv
load_dotenv(os.path.join(BASE, "rag", ".env"))
os.environ.update(SELF_VERIFY="0", LLM_PROVIDER="groq", GROQ_MODEL="openai/gpt-oss-120b")

import memory as mem_mod
import tempfile
mem_mod.init_memory(os.path.join(tempfile.mkdtemp(), "diag_memory.db"))
import rag_arabert
rag_arabert.groq_client = None
import rag_pipeline as rp
import vector_store as vs
import freeze_clock
import config
import intelligence

rp.find_similar_past_query = lambda q: None
rp.record_query = lambda *a, **k: None
log = {}
_search = rp.search
_filter = rp.RAGPipeline._filter_by_date


def plain_search(q, top_k):
    """Fusion without the official-channel and freshness boosts."""
    off, fresh = config.OFFICIAL_MINISTRY_CHANNELS, intelligence.calculate_freshness_boost
    config.OFFICIAL_MINISTRY_CHANNELS, intelligence.calculate_freshness_boost = [], None
    try:
        return _search(q, top_k=top_k)
    finally:
        config.OFFICIAL_MINISTRY_CHANNELS, intelligence.calculate_freshness_boost = off, fresh


def search_spy(q, top_k=8, *a, **k):
    res = _search(q, top_k=top_k, *a, **k)
    if "primary" not in log:
        log["primary"] = [c["url"] for c in res[0]]
        log["primary_best_sim"] = res[2]
        log["plain"] = [c["url"] for c in plain_search(q, top_k)[0]]
    else:
        log.setdefault("alt", []).append([c["url"] for c in res[0]])
    return res


def filter_spy(self, contexts, date_context):
    log["before_date"] = [c.get("url") for c in contexts]
    out = _filter(self, contexts, date_context)
    log["after_date"] = [c.get("url") for c in out]
    return out


def grab(user_query, retrieved_context, *a, **k):
    log["final"] = [c.get("url") for c in retrieved_context]
    raise rag_arabert.PromptCollected("", False)


rp.search = search_spy
rp.RAGPipeline._filter_by_date = filter_spy
rp.generate_response = grab
rag = rp.RAGPipeline()
vs.init_vector_store("vectors_sbert_evalfreeze.db")
freeze_clock.pin(datetime.datetime.fromtimestamp(os.path.getmtime(CAPTURED)))

db = sqlite3.connect("file:vectors_sbert_evalfreeze.db?mode=ro", uri=True)
kb_urls = [r[0] for r in db.execute("SELECT url FROM articles")]
kb_set = set(kb_urls)


def gold_url(p):
    if p["source_url"] in kb_set:
        return p["source_url"]
    post = p["source_url"].rstrip("/").split("/")[-1]
    hits = [u for u in kb_urls if re.fullmatch(r"https://t\.me/c/\d+/" + re.escape(post), u)]
    return hits[0] if len(hits) == 1 else None


ev = {(r["pair_id"], r["side"]): [c["url"] for c in r["contexts"]]
      for r in json.load(io.open(os.path.join(BASE, "evaluation_results_v3", "evidence_v3.json"), encoding="utf-8"))["claims"]}
claims = json.load(io.open(os.path.join(BASE, "paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json"), encoding="utf-8"))

rows, stage = [], collections.Counter()
mismatch = 0
for n, p in enumerate(claims, 1):
    g = gold_url(p)
    for side in ("supported", "contradicted"):
        log.clear()
        try:
            rag.verify_news(p["claim_" + side])
        except rag_arabert.PromptCollected:
            pass
        final = log.get("final", [])
        mismatch += final != ev[(p["pair_id"], side)]
        if g is None:
            s = "no_gold"
        elif g in final:
            s = "reached"
        elif g not in log.get("plain", []):
            s = "fusion_only" if g not in log.get("primary", []) else "boosts_rescued"
        elif g not in log.get("primary", []):
            s = "boosts"
        elif "before_date" in log and g in log["before_date"] and g not in log["after_date"]:
            s = "date_filter"
        elif log.get("alt") is not None:
            s = "fallback"
        else:
            s = "other"
        stage[s] += 1
        rows.append(dict(pair_id=p["pair_id"], side=side, verified_type=p["verified_type"], stage=s,
                         date_filter_applied="before_date" in log, fallback_used="alt" in log,
                         n_final=len(final), primary_best_sim=log.get("primary_best_sim")))
    if n % 100 == 0:
        print("  %d/%d pairs  %s" % (n, len(claims), dict(stage)), flush=True)

summary = {
    "created": str(datetime.datetime.now()),
    "stages": dict(stage),
    "replay_mismatch_vs_evidence_v3": mismatch,
    "date_filter_applied": sum(r["date_filter_applied"] for r in rows),
    "fallback_used": sum(r["fallback_used"] for r in rows),
    "note": "plain fusion here uses the pipeline's own TF-IDF and query rewriting, so its top 20 can differ "
            "slightly from run_retrieval_independent_v3.py",
}
json.dump({"summary": summary, "claims": rows}, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))
print("written:", OUT)
