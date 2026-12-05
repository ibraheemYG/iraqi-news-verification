"""
count_check_branches_v3.py
==========================
Replays the stored answers of the rerun (ablation_capture.json, no API call)
and counts how often each post-generation branch is reached:

  grounding_called     prelim confidence < 65 and relevant evidence, so
                       validate_grounding() runs
  grounding_low        its score is below 0.30
  grounding_override   score < 0.30 and the model did not affirm the claim, so
                       the verdict is replaced by "unconfirmed"
  consistency_called   check_factual_consistency() runs
  consistency_flip     it reports a conflict, turning verified into unverified

For each grounding override it also records how the model's answer reads
(affirm / reject / neutral), so the paper can state why the override changed
no final label. Writes evaluation_results_v3/check_branches_v3.json
"""
import collections, datetime, io, json, os, sys

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "evaluation_results_v3", "check_branches_v3.json")
assert not os.path.exists(OUT), "will not overwrite " + OUT
CLAIMS = os.path.join(BASE, "paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json")
CAPTURE = os.path.join(BASE, "evaluation_results_v3", "ablation_capture.json")
CAPTURED_AT = os.path.join(BASE, "evaluation_results_dataset_v1", "captured.json")
sys.path.insert(0, os.path.join(BASE, "rag"))
sys.path.insert(0, BASE)
os.chdir(os.path.join(BASE, "rag"))
from dotenv import load_dotenv
load_dotenv(os.path.join(BASE, "rag", ".env"))
os.environ.update(SELF_VERIFY="0", LLM_PROVIDER="groq", GROQ_MODEL="openai/gpt-oss-120b")

import tempfile
import memory as mem_mod
mem_mod.init_memory(os.path.join(tempfile.mkdtemp(), "branch_memory.db"))
import rag_arabert
rag_arabert.groq_client = None
rag_arabert.FALLBACK_MODELS = []
import rag_pipeline as rp
import intelligence
import vector_store as vs
import freeze_clock

rp.find_similar_past_query = lambda q: None
rp.record_query = lambda *a, **k: None
store = json.load(io.open(CAPTURE, encoding="utf-8"))["answers"]
CURRENT, EVENTS = {}, []


def replay_generate(**kw):
    key = "%s|%s" % (CURRENT["pair_id"], CURRENT["side"])
    if key not in store or "verdict" not in store[key]:
        raise RuntimeError("no stored answer for %s; refusing to call the provider" % key)
    return store[key]["verdict"], store[key]["is_question"]


def reading(text):
    if intelligence._llm_rejects(text):
        return "reject"
    if intelligence._llm_confirms(text):
        return "affirm"
    return "neutral"


_vg, _fc = rp.validate_grounding, rp.check_factual_consistency


def vg_spy(verdict, contexts):
    g = _vg(verdict, contexts)
    score = g.get("score", 1.0)
    EVENTS.append(dict(CURRENT, branch="grounding_called", score=score, reading=reading(verdict),
                       low=not g.get("grounded", True),
                       override=(not g.get("grounded", True)) and score < 0.30 and not rp._llm_confirms(verdict)))
    return g


def fc_spy(*a, **k):
    c = _fc(*a, **k)
    EVENTS.append(dict(CURRENT, branch="consistency_called", flip=not c.get("consistent", True)))
    return c


rp.generate_response = replay_generate
rp.validate_grounding = vg_spy
rp.check_factual_consistency = fc_spy
rag = rp.RAGPipeline()
vs.init_vector_store("vectors_sbert_evalfreeze.db")
freeze_clock.pin(datetime.datetime.fromtimestamp(os.path.getmtime(CAPTURED_AT)))

pairs = json.load(io.open(CLAIMS, encoding="utf-8"))
finals = {}
for p in pairs:
    for side in ("supported", "contradicted"):
        CURRENT.clear(); CURRENT.update(pair_id=p["pair_id"], side=side)
        finals[(p["pair_id"], side)] = rag.verify_news(p["claim_" + side]).get("status")

g = [e for e in EVENTS if e["branch"] == "grounding_called"]
c = [e for e in EVENTS if e["branch"] == "consistency_called"]
ov = [e for e in g if e["override"]]
summary = {
    "created": str(datetime.datetime.now()),
    "claims": len(finals),
    "grounding_called": len(g),
    "grounding_low": sum(e["low"] for e in g),
    "grounding_override": len(ov),
    "override_by_model_reading": dict(collections.Counter(e["reading"] for e in ov)),
    "override_by_side": dict(collections.Counter(e["side"] for e in ov)),
    "override_final_status": dict(collections.Counter(finals[(e["pair_id"], e["side"])] for e in ov)),
    "grounding_called_by_reading": dict(collections.Counter(e["reading"] for e in g)),
    "consistency_called": len(c),
    "consistency_flip": sum(e["flip"] for e in c),
    "consistency_flip_by_side": dict(collections.Counter(e["side"] for e in c if e["flip"])),
    "final_status": dict(collections.Counter(finals.values())),
}
json.dump({"summary": summary, "events": EVENTS}, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))
print("written:", OUT)
