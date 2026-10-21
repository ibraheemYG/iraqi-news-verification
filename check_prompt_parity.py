"""
check_prompt_parity.py
======================
Before comparing Claude Haiku 4.5 (7 Sep 2026 batch) with gpt-oss-120b
(10 Oct 2026), check that both models were shown the same thing.

The Haiku batch stored the exact prompt it sent for every claim
(evaluation_results_dataset_v1/captured.json). This script rebuilds today's
prompt for each of the 1,072 V3 claims under the evaluation setting of
run_eval_v3.py (frozen knowledge base, pinned clock, memory off) and stops at
the point where the prompt would be sent: the pipeline's own collect mode
raises before any provider is called, so no API request is made.

Writes evaluation_results_v3/prompt_parity.json
"""
import datetime, hashlib, io, json, os, sys

BASE = os.path.dirname(os.path.abspath(__file__))
CLAIMS = os.path.join(BASE, "paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json")
CAPTURED = os.path.join(BASE, "evaluation_results_dataset_v1", "captured.json")
OUT = os.path.join(BASE, "evaluation_results_v3", "prompt_parity.json")
sys.path.insert(0, os.path.join(BASE, "rag"))
sys.path.insert(0, BASE)
os.chdir(os.path.join(BASE, "rag"))
from dotenv import load_dotenv
load_dotenv(os.path.join(BASE, "rag", ".env"))
os.environ.update(SELF_VERIFY="0", LLM_PROVIDER="groq", GROQ_MODEL="openai/gpt-oss-120b")

import memory as mem_mod
mem_mod.init_memory(os.path.join(BASE, "evaluation_results_v3", "parity_memory.db"))
import rag_arabert
rag_arabert.FALLBACK_MODELS = []
rag_arabert._COLLECT_MODE = True
rag_arabert.groq_client = None          # belt and braces: nothing can reach Groq
import rag_pipeline as rp
import vector_store as vs
import freeze_clock

rp.find_similar_past_query = lambda q: None
rp.record_query = lambda *a, **k: None
rag = rp.RAGPipeline()
vs.init_vector_store("vectors_sbert_evalfreeze.db")
freeze_clock.pin(datetime.datetime.fromtimestamp(os.path.getmtime(CAPTURED)))

old = {(c["pair_id"], c["label"]): c["prompt"] for c in json.load(io.open(CAPTURED, encoding="utf-8"))["captured"]}
pairs = json.load(io.open(CLAIMS, encoding="utf-8"))
rows, same = [], 0
for p in pairs:
    for side, label in (("supported", 1), ("contradicted", 0)):
        rag_arabert._COLLECTED.clear()
        try:
            rag.verify_news(p["claim_" + side])
        except rag_arabert.PromptCollected:
            pass
        except Exception as e:
            print("exception", p["pair_id"], side, str(e)[:100])
        now = rag_arabert._COLLECTED[-1]["prompt"] if rag_arabert._COLLECTED else None
        then = old.get((p["pair_id"], label))
        eq = now is not None and now == then
        same += eq
        rows.append(dict(pair_id=p["pair_id"], side=side, verified_type=p["verified_type"],
                         prompt_now=bool(now), prompt_sep7=bool(then), identical=eq,
                         sha_now=hashlib.sha256(now.encode()).hexdigest()[:12] if now else None,
                         sha_sep7=hashlib.sha256(then.encode()).hexdigest()[:12] if then else None))
print("identical prompts: %d of %d" % (same, len(rows)))
json.dump({"created": str(datetime.datetime.now()),
           "system_instruction_sha_now": hashlib.sha256(rag_arabert._SYSTEM_INSTRUCTION.encode()).hexdigest()[:12],
           "identical": same, "of": len(rows), "per_item": rows},
          io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("written:", OUT)
