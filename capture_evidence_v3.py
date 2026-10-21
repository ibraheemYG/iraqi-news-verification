"""
capture_evidence_v3.py
======================
Saves, for each of the 1,072 V3 claims, the evidence passages the system hands
to the language model under the evaluation setting of run_eval_v3.py (frozen
knowledge base, pinned clock, memory off), plus the claim's own source post
from the same knowledge base. No API call: the pipeline's collect mode stops
at the point where the prompt would be sent.

Used by baselines that must see the same evidence as the system (NLI, simple
RAG), and by the oracle-evidence variant.

Writes evaluation_results_v3/evidence_v3.json
"""
import datetime, io, json, os, sqlite3, sys

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "evaluation_results_v3", "evidence_v3.json")
CAPTURED = os.path.join(BASE, "evaluation_results_dataset_v1", "captured.json")
sys.path.insert(0, os.path.join(BASE, "rag"))
sys.path.insert(0, BASE)
os.chdir(os.path.join(BASE, "rag"))
from dotenv import load_dotenv
load_dotenv(os.path.join(BASE, "rag", ".env"))
os.environ.update(SELF_VERIFY="0", LLM_PROVIDER="groq", GROQ_MODEL="openai/gpt-oss-120b")

import memory as mem_mod
mem_mod.init_memory(os.path.join(BASE, "evaluation_results_v3", "evidence_memory.db"))
import rag_arabert
rag_arabert.groq_client = None
import rag_pipeline as rp
import vector_store as vs
import freeze_clock

rp.find_similar_past_query = lambda q: None
rp.record_query = lambda *a, **k: None
seen = {}
_gen = rp.generate_response


def grab(user_query, retrieved_context, is_relevant, *a, **k):
    seen["contexts"] = [dict(url=c.get("url"), title=c.get("title"), body=c.get("body") or c.get("content"),
                             date=str(c.get("date")), similarity=c.get("similarity")) for c in retrieved_context]
    seen["is_relevant"] = is_relevant
    raise rag_arabert.PromptCollected("", False)


rp.generate_response = grab
rag = rp.RAGPipeline()
vs.init_vector_store("vectors_sbert_evalfreeze.db")
freeze_clock.pin(datetime.datetime.fromtimestamp(os.path.getmtime(CAPTURED)))

db = sqlite3.connect("file:%s?mode=ro" % os.path.join(BASE, "rag", "vectors_sbert_evalfreeze.db"), uri=True)
claims = json.load(io.open(os.path.join(BASE, "paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json"), encoding="utf-8"))
rows, no_source = [], 0
for n, p in enumerate(claims, 1):
    src = db.execute("SELECT url, title, body, date FROM articles WHERE url = ?", (p["source_url"],)).fetchone()
    no_source += src is None
    for side, label in (("supported", 1), ("contradicted", 0)):
        seen.clear()
        try:
            rag.verify_news(p["claim_" + side])
        except rag_arabert.PromptCollected:
            pass
        rows.append(dict(pair_id=p["pair_id"], side=side, label=label, verified_type=p["verified_type"],
                         claim=p["claim_" + side], reached_llm="contexts" in seen,
                         is_relevant=seen.get("is_relevant"), contexts=seen.get("contexts", []),
                         source=None if src is None else dict(url=src[0], title=src[1], body=src[2], date=src[3])))
    if n % 100 == 0:
        print("  %d/%d pairs" % (n, len(claims)), flush=True)

json.dump({"created": str(datetime.datetime.now()), "knowledge_base": "vectors_sbert_evalfreeze.db",
           "source_post_missing": no_source, "claims": rows},
          io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
print("claims %d  reached the model %d  source post missing for %d pairs" % (
    len(rows), sum(r["reached_llm"] for r in rows), no_source))
print("written:", OUT)
