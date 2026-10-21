"""
run_ablation_v3.py
==================
Component ablations and the retrieval-only baseline, on the 1,072 claims of
Mendeley Data V3, under the same frozen setting as run_eval_v3.py.

Two passes, so that only one of them costs anything:

  capture   runs the full pipeline once and stores, for every claim, the raw
            text the language model returned and the final status;
  replay    re-runs the pipeline with each stored answer served from that file
            and one post-LLM component switched off at a time. No API call is
            made: a claim whose answer is missing stops the run rather than
            reaching the provider.

What each replay configuration removes:

  full              nothing; reproduces the capture pass
  no_grounding      the grounding override (validate_grounding always passes)
  no_consistency    the factual-consistency override after a verified status
  llm_only          everything after the model: verified iff its answer affirms
                    the claim and does not reject it
  retrieval_only    no model at all: supported iff the best similarity reaches
                    a threshold (the system's own 0.40, and the best threshold
                    found on these claims, reported as an upper bound)

    python run_ablation_v3.py capture
    python run_ablation_v3.py replay
"""
import collections, datetime, io, json, os, sys, time

BASE = os.path.dirname(os.path.abspath(__file__))
CLAIMS = os.path.join(BASE, "paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json")
OUT_DIR = os.path.join(BASE, "evaluation_results_v3")
CAPTURE = os.path.join(OUT_DIR, "ablation_capture.json")
RESULTS = os.path.join(OUT_DIR, "ablation_results.json")
CAPTURED_AT = os.path.join(BASE, "evaluation_results_dataset_v1", "captured.json")
MODE = sys.argv[1] if len(sys.argv) > 1 else "capture"
assert MODE in ("capture", "replay"), MODE

sys.path.insert(0, os.path.join(BASE, "rag"))
sys.path.insert(0, BASE)
os.chdir(os.path.join(BASE, "rag"))
from dotenv import load_dotenv
load_dotenv(os.path.join(BASE, "rag", ".env"))
os.environ.update(SELF_VERIFY="0", LLM_PROVIDER="groq", GROQ_MODEL="openai/gpt-oss-120b")

import memory as mem_mod
mem_mod.init_memory(os.path.join(OUT_DIR, "ablation_memory.db"))
import rag_arabert
rag_arabert.FALLBACK_MODELS = []
import rag_pipeline as rp
import intelligence
import vector_store as vs
import freeze_clock

# memory is per-claim noise here: every claim is unique, so it never serves a verdict
rp.find_similar_past_query = lambda q: None
rp.record_query = lambda *a, **k: None

pairs = json.load(io.open(CLAIMS, encoding="utf-8"))
items = [{"pair_id": p["pair_id"], "side": s, "label": l, "verified_type": p["verified_type"],
          "claim": p["claim_" + s]} for p in pairs for s, l in (("supported", 1), ("contradicted", 0))]

rag = rp.RAGPipeline()
vs.init_vector_store("vectors_sbert_evalfreeze.db")
PIN = datetime.datetime.fromtimestamp(os.path.getmtime(CAPTURED_AT))
freeze_clock.pin(PIN)

# retrieval is deterministic in this setting; remember it so replays search once
_search, _memo, BEST = rp.search, {}, {}


def memo_search(q, top_k=8, threshold=vs.DEFAULT_SIM_THRESHOLD):
    k = (q, top_k, threshold)
    if k not in _memo:
        _memo[k] = _search(q, top_k=top_k, threshold=threshold)
    return _memo[k]


rp.search = memo_search
_generate = rp.generate_response
CURRENT = {}


def pred_of(status):
    return None if status in ("error", "exception") else (1 if status in ("verified", "answered") else 0)


def run_all(label):
    out = []
    for it in items:
        CURRENT.clear()
        CURRENT.update(it)
        try:
            r = rag.verify_news(it["claim"])
            status = r.get("status")
        except Exception as e:
            status = "exception"
            print("   exception on %s %s: %s" % (it["pair_id"], it["side"], str(e)[:120]))
        out.append(dict(pair_id=it["pair_id"], side=it["side"], label=it["label"],
                        verified_type=it["verified_type"], status=status, pred=pred_of(status)))
    return out


def score(rows):
    rows = [r for r in rows if r["pred"] is not None]
    TP = sum(r["label"] == 1 and r["pred"] == 1 for r in rows); TN = sum(r["label"] == 0 and r["pred"] == 0 for r in rows)
    FP = sum(r["label"] == 0 and r["pred"] == 1 for r in rows); FN = sum(r["label"] == 1 and r["pred"] == 0 for r in rows)
    P = TP / (TP + FP) if TP + FP else 0; R = TP / (TP + FN) if TP + FN else 0
    return dict(scored=len(rows), TP=TP, TN=TN, FP=FP, FN=FN, accuracy=round(100 * (TP + TN) / max(len(rows), 1), 2),
                precision=round(100 * P, 2), recall=round(100 * R, 2),
                f1=round(200 * P * R / (P + R), 2) if P + R else 0.0,
                false_claim_detection=round(100 * TN / max(TN + FP, 1), 2))


# ======================================================================= capture
if MODE == "capture":
    store = {}
    if os.path.exists(CAPTURE):
        store = json.load(io.open(CAPTURE, encoding="utf-8"))["answers"]

    def capturing_generate(**kw):
        key = "%s|%s" % (CURRENT["pair_id"], CURRENT["side"])
        verdict, is_q = _generate(**kw)
        store[key] = {"verdict": verdict, "is_question": is_q}
        return verdict, is_q

    rp.generate_response = capturing_generate
    t0, rows = time.time(), []
    for i, it in enumerate(items, 1):
        key = "%s|%s" % (it["pair_id"], it["side"])
        if key in store and "status" in store[key]:
            rows.append(store[key]["row"]); continue
        CURRENT.clear(); CURRENT.update(it)
        try:
            status = rag.verify_news(it["claim"]).get("status")
        except Exception as e:
            status = "exception"
        row = dict(pair_id=it["pair_id"], side=it["side"], label=it["label"],
                   verified_type=it["verified_type"], status=status, pred=pred_of(status))
        store.setdefault(key, {})["status"] = status
        store[key]["row"] = row
        rows.append(row)
        if i % 25 == 0 or i == len(items):
            json.dump({"pinned_clock": str(PIN), "answers": store},
                      io.open(CAPTURE, "w", encoding="utf-8"), ensure_ascii=False)
            s = score(rows)
            print("  [%d/%d] acc %.2f  errors %d  %.1fs/claim" % (
                i, len(items), s["accuracy"], len(rows) - s["scored"], (time.time() - t0) / i), flush=True)
    print("capture written:", CAPTURE)
    sys.exit(0)

# ======================================================================= replay
store = json.load(io.open(CAPTURE, encoding="utf-8"))["answers"]


def replay_generate(**kw):
    key = "%s|%s" % (CURRENT["pair_id"], CURRENT["side"])
    if key not in store or "verdict" not in store[key]:
        raise RuntimeError("no stored answer for %s; refusing to call the provider" % key)
    return store[key]["verdict"], store[key]["is_question"]


rp.generate_response = replay_generate
results = {}

print("replay: full")
full = run_all("full")
results["full"] = score(full)
capture_rows = [store["%s|%s" % (r["pair_id"], r["side"])]["row"] for r in full]
results["full_matches_capture"] = sum(a["pred"] == b["pred"] for a, b in zip(full, capture_rows))

print("replay: no_grounding")
_vg = rp.validate_grounding
rp.validate_grounding = lambda verdict, contexts: {"grounded": True, "score": 1.0}
results["no_grounding"] = score(run_all("no_grounding"))
rp.validate_grounding = _vg

print("replay: no_consistency")
_fc = rp.check_factual_consistency
rp.check_factual_consistency = lambda *a, **k: {"consistent": True, "conflicts": []}
results["no_consistency"] = score(run_all("no_consistency"))
rp.check_factual_consistency = _fc

print("llm_only")
llm_rows = []
for it in items:
    s = store["%s|%s" % (it["pair_id"], it["side"])]
    v = s.get("verdict")
    pred = None if v is None else (1 if intelligence._llm_confirms(v) and not intelligence._llm_rejects(v) else 0)
    llm_rows.append(dict(it, pred=pred))
results["llm_only"] = score(llm_rows)

print("retrieval_only")
best = {}
for it in items:
    q = rp.rewrite_query_for_search(it["claim"])
    best[(it["pair_id"], it["side"])] = memo_search(q, top_k=20)[2]
def at(t):
    return score([dict(it, pred=int(best[(it["pair_id"], it["side"])] >= t)) for it in items])
results["retrieval_only_at_0.40"] = at(0.40)
grid = [round(0.30 + 0.005 * k, 3) for k in range(141)]
best_t = max(grid, key=lambda t: at(t)["accuracy"])
results["retrieval_only_best_threshold"] = dict(at(best_t), threshold=best_t,
                                                note="threshold chosen on these claims: an upper bound")
pair_sims = collections.defaultdict(dict)
for (pid, side), v in best.items():
    pair_sims[pid][side] = v
results["retrieval_pairs_where_contradicted_scores_at_least_supported"] = sum(
    d["contradicted"] >= d["supported"] for d in pair_sims.values())

json.dump({"created": str(datetime.datetime.now()), "pinned_clock": str(PIN), "results": results},
          io.open(RESULTS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in results.items():
    print(k, v)
print("written:", RESULTS)
