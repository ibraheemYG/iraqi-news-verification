"""
run_threshold_sensitivity_v3.py
===============================
Sensitivity of the benchmark results to every threshold of the system, asked at
the supervisor's review (2026-11-15): the thresholds were set by judgement in
development, so this script measures afterwards what happens when each one is
moved while all the others stay at their deployed values.

No external API is called. The pipeline is replayed once over the 1,072
benchmark claims with the stored answers of the rerun (ablation_capture.json),
exactly as count_check_branches_v3.py does, and the inputs of every decision are
recorded per claim. The decisions after the model's answer are then recomputed
offline for each threshold value:

  exact (the model's answer does not depend on the threshold)
    affirm_sim      0.45  verified when the model affirms and best_sim >= this ...
    affirm_conf     55    ... or confidence >= this
    neutral_sim     0.75  neutral branch, with confidence >= neutral_conf
    neutral_conf    65
    neutral_strong  0.55  neutral branch with strong agreement
    grounding       0.30  grounding override below this score
    grounding_conf  65    grounding check runs when the preliminary confidence < this
    consistency     0.60  factual-consistency check runs when best_sim >= this

  bounded (moving it changes the model's input, so a claim that crosses it would
  need a new model answer; its outcome is unknown and is reported as a range)
    gate            0.40  relevance gate (no-evidence prompt below it)
    fallback        0.55  fallback search below it

A claim that the raised gate sends to the no-evidence branch is counted as
unconfirmed, which is what the no-evidence prompt asks the model to say; this is
checked against the claims that took that branch in the rerun.

The deployed values reproduce the rerun claim for claim (asserted). This is a
description of the system, not a tuning step: the evaluated system is not
changed, and a value that scores higher here was chosen on the test data and
must not be read as a better setting.

Writes evaluation_results_v3/threshold_sensitivity_v3.json
"""
import collections, datetime, io, json, os, sys
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "evaluation_results_v3", "threshold_sensitivity_v3.json")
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
mem_mod.init_memory(os.path.join(tempfile.mkdtemp(), "sens_memory.db"))
import rag_arabert
rag_arabert.groq_client = None
rag_arabert.FALLBACK_MODELS = []
import rag_pipeline as rp
import intelligence as it
import vector_store as vs
import freeze_clock

rp.find_similar_past_query = lambda q: None
rp.record_query = lambda *a, **k: None
store = json.load(io.open(CAPTURE, encoding="utf-8"))["answers"]
CUR = {}
REC = {}

_search, _cc, _dss, _fbd = rp.search, rp.calculate_confidence, rp.determine_smart_status, rp.RAGPipeline._filter_by_date


def search_spy(q, top_k=8, *a, **k):
    ctx, rel, best = _search(q, top_k, *a, **k)
    REC[CUR["key"]]["searches"].append({"top_k": top_k, "top3": [c.get("similarity", 0.0) for c in ctx[:3]], "best": best, "rel": rel})
    return ctx, rel, best


def fbd_spy(self, contexts, date_context):
    REC[CUR["key"]]["date_filter"] = True
    return _fbd(self, contexts, date_context)


def replay_generate(**kw):
    r = REC[CUR["key"]]
    r.update(query=kw["user_query"], contexts=kw["retrieved_context"], is_relevant=kw["is_relevant"])
    s = store[CUR["key"]]
    return s["verdict"], s["is_question"]


def cc_spy(**kw):
    r = REC[CUR["key"]]
    if "cc" not in r:
        r["cc"] = {k: kw[k] for k in ("best_sim", "cross_ref", "intent", "source_authority")}
    return _cc(**kw)


def dss_spy(**kw):
    r = REC[CUR["key"]]
    r["dss_in"] = {"is_question": kw["is_question"], "best_sim": kw["best_sim"], "overall": kw["confidence"]["overall"]}
    return _dss(**kw)


rp.search = search_spy
rp.generate_response = replay_generate
rp.calculate_confidence = cc_spy
rp.determine_smart_status = dss_spy
rp.RAGPipeline._filter_by_date = fbd_spy
rag = rp.RAGPipeline()
vs.init_vector_store("vectors_sbert_evalfreeze.db")
freeze_clock.pin(datetime.datetime.fromtimestamp(os.path.getmtime(CAPTURED_AT)))

pairs = json.load(io.open(CLAIMS, encoding="utf-8"))
items = []
for p in pairs:
    for side in ("supported", "contradicted"):
        key = "%s|%s" % (p["pair_id"], side)
        CUR["key"] = key
        REC[key] = {"searches": [], "date_filter": False}
        out = rag.verify_news(p["claim_" + side])
        REC[key]["final"] = out.get("status")
        items.append((p["pair_id"], side, key))
print("replayed", len(items))

# ---------------------------------------------------------------- offline decision
DEPLOYED = dict(affirm_sim=0.45, affirm_conf=55, neutral_sim=0.75, neutral_conf=65, neutral_strong=0.55,
                grounding=0.30, grounding_conf=65, consistency=0.60, gate=0.40, fallback=0.55)
NO_EVIDENCE = "الحكم النهائي: غير مؤكد\nلم يتمكن النظام من إيجاد أدلة كافية في المصادر لتأكيد هذا الخبر."


def status_after_answer(r, th):
    """post-answer part of verify_news(), with the thresholds as parameters"""
    verdict, is_q = store[r["key"]]["verdict"], store[r["key"]]["is_question"]
    is_q = is_q in (True, "True")
    ctx, rel, c = r["contexts"], r["is_relevant"], r["cc"]
    conf = lambda v: _cc(best_sim=c["best_sim"], cross_ref=c["cross_ref"], intent=c["intent"], source_authority=c["source_authority"], verdict_text=v)["overall"]
    prelim = conf(verdict)
    if rel and ctx and prelim < th["grounding_conf"]:
        g = it.validate_grounding(verdict, ctx)
        if g.get("score", 1.0) < th["grounding"] and not it._llm_confirms(verdict):
            verdict = NO_EVIDENCE
    overall, best = conf(verdict), c["best_sim"]
    rej, aff = it._llm_rejects(verdict), it._llm_confirms(verdict)
    agreement = c["cross_ref"].get("agreement_level", "none")
    if is_q and not rej:
        st = "answered"
    elif rej and not aff:
        st = "unverified"
    elif aff and (best >= th["affirm_sim"] or overall >= th["affirm_conf"]):
        st = "verified"
    elif not rej and not aff and ((agreement == "strong" and best >= th["neutral_strong"]) or (best >= th["neutral_sim"] and overall >= th["neutral_conf"])):
        st = "verified"
    else:
        st = "unverified"
    if st == "verified" and ctx:
        if not it.check_factual_consistency(r["query"], ctx, best_sim=best, min_sim=th["consistency"]).get("consistent", True):
            st = "unverified"
    return st


def relevance_value(r):
    """largest gate value at which the claim is still judged relevant (the pipeline's own rule)"""
    s = r["searches"]
    v = max(s[0]["top3"]) if s and s[0]["top3"] else 0.0
    if len(s) > 1:                                  # fallback: an alternative's relevance counts if it raised best_sim
        best = s[0]["best"]
        for a in s[1:]:
            if a["best"] > best and a["top3"]:
                v = max(v, max(a["top3"]))
                best = a["best"]
    return v


for pid, side, key in items:
    REC[key]["key"] = key
    REC[key]["label"] = side == "supported"
    REC[key]["first_best"] = REC[key]["searches"][0]["best"] if REC[key]["searches"] else 0.0
    REC[key]["rel_value"] = relevance_value(REC[key])

recs = [REC[k] for _, _, k in items]
pair_of = [pid for pid, _, _ in items]
dep = [status_after_answer(r, DEPLOYED) for r in recs]
mismatch = [r["key"] for r, s in zip(recs, dep) if s != r["final"]]
stored = [r["key"] for r in recs if store[r["key"]].get("status") != r["final"]]
print("offline vs replay mismatches:", len(mismatch), "| replay vs stored rerun:", len(stored))
assert not mismatch, mismatch[:10]
noev = [r for r in recs if not r["is_relevant"]]
print("no-evidence claims in the rerun:", len(noev), collections.Counter(r["final"] for r in noev))
datef = sum(r["date_filter"] for r in recs)


def metrics(pred):
    y = np.array([r["label"] for r in recs]); v = np.array([p == "verified" for p in pred])
    return {"accuracy": round(100 * float((y == v).mean()), 2), "contradicted_confirmed": int((~y & v).sum()), "supported_missed": int((y & ~v).sum())}


BASE_M = metrics(dep)
GRIDS = {
    "affirm_sim": [round(0.05 * i, 2) for i in range(0, 19)],
    "affirm_conf": list(range(0, 101, 5)) + [101],
    "neutral_sim": [round(0.05 * i, 2) for i in range(6, 21)] + [1.01],
    "neutral_conf": list(range(0, 101, 5)),
    "neutral_strong": [round(0.05 * i, 2) for i in range(6, 21)] + [1.01],
    "grounding": [round(0.05 * i, 2) for i in range(0, 13)],
    "grounding_conf": list(range(0, 101, 5)),
    "consistency": [round(0.05 * i, 2) for i in range(6, 20)] + [1.01],
}
res = {}
preds = {}
for name, grid in GRIDS.items():
    rows = []
    for v in grid:
        th = dict(DEPLOYED, **{name: v})
        pr = [status_after_answer(r, th) for r in recs]
        preds[(name, v)] = pr
        m = metrics(pr); m["value"] = v
        m["changed_claims"] = sum(a != b for a, b in zip(pr, dep))
        rows.append(m)
    res[name] = {"deployed": DEPLOYED[name], "kind": "exact", "rows": rows}
    print(name, " ".join("%s:%.2f" % (x["value"], x["accuracy"]) for x in rows))

# ---- gate: raising it sends claims below it to the no-evidence branch (unconfirmed); lowering it can only
# change the claims that took that branch, whose new answers are unknown
rows = []
for v in [round(0.05 * i, 2) for i in range(6, 15)]:
    pr, unknown = list(dep), []
    for i, r in enumerate(recs):
        if v >= DEPLOYED["gate"]:
            if r["is_relevant"] and r["rel_value"] < v:
                pr[i] = "unverified"
        elif not r["is_relevant"] and r["rel_value"] >= v:
            unknown.append(i)
    m = metrics(pr); m.update(value=v, changed_claims=sum(a != b for a, b in zip(pr, dep)), unknown=len(unknown))
    if unknown:
        lo = list(pr); hi = list(pr)
        for i in unknown:
            lo[i] = "unverified" if recs[i]["label"] else "verified"
            hi[i] = "verified" if recs[i]["label"] else "unverified"
        m["accuracy_range"] = [metrics(lo)["accuracy"], metrics(hi)["accuracy"]]
    m["sent_to_no_evidence"] = sum(1 for r in recs if r["rel_value"] < v)
    rows.append(m)
res["gate"] = {"deployed": 0.40, "kind": "raised: exact under the stated assumption; lowered: bounded", "rows": rows}
print("gate", " ".join("%s:%.2f(%d unk)" % (x["value"], x["accuracy"], x["unknown"]) for x in rows))

# ---- fallback: a claim whose first best_sim lies between the deployed and the new value changes its model input
rows = []
for v in [round(0.05 * i, 2) for i in range(6, 16)]:
    lo_v, hi_v = min(v, DEPLOYED["fallback"]), max(v, DEPLOYED["fallback"])
    unknown = [i for i, r in enumerate(recs) if r["is_relevant"] and lo_v <= r["first_best"] < hi_v]
    lo, hi = list(dep), list(dep)
    for i in unknown:
        lo[i] = "unverified" if recs[i]["label"] else "verified"
        hi[i] = "verified" if recs[i]["label"] else "unverified"
    rows.append({"value": v, "unknown": len(unknown), "accuracy_range": [metrics(lo)["accuracy"], metrics(hi)["accuracy"]],
                 "unknown_now_correct": sum((dep[i] == "verified") == recs[i]["label"] for i in unknown)})
res["fallback"] = {"deployed": 0.55, "kind": "bounded", "rows": rows,
                   "fallback_used_in_rerun": sum(1 for r in recs if len(r["searches"]) > 1)}
print("fallback", " ".join("%s:%d unk" % (x["value"], x["unknown"]) for x in rows))

# ---- for each exact threshold: the best value on this benchmark and a pair bootstrap of its gain over the deployed value
rng = np.random.default_rng(2026)
pids = sorted(set(pair_of)); idx = {p: [i for i, q in enumerate(pair_of) if q == p] for p in pids}
y = np.array([r["label"] for r in recs])
dep_ok = np.array([(s == "verified") == l for s, l in zip(dep, y)], dtype=float)
B = 10000
draws = rng.integers(0, len(pids), size=(B, len(pids)))
pair_ok = lambda ok: np.array([ok[idx[p]].sum() for p in pids])
dep_pair = pair_ok(dep_ok)
for name in GRIDS:
    best = max(res[name]["rows"], key=lambda x: (x["accuracy"], -abs(x["value"] - DEPLOYED[name])))
    ok = np.array([(s == "verified") == l for s, l in zip(preds[(name, best["value"])], y)], dtype=float)
    d = pair_ok(ok) - dep_pair
    boot = d[draws].sum(axis=1) / (2 * len(pids)) * 100
    near = [x["value"] for x in res[name]["rows"] if abs(x["accuracy"] - BASE_M["accuracy"]) <= 0.5]
    res[name]["best_on_benchmark"] = {"value": best["value"], "accuracy": best["accuracy"], "gain_points": round(best["accuracy"] - BASE_M["accuracy"], 2),
                                      "gain_ci95": [round(float(np.percentile(boot, 2.5)), 2), round(float(np.percentile(boot, 97.5)), 2)]}
    res[name]["within_half_point_of_deployed"] = [min(near), max(near)] if near else None

json.dump({"created": str(datetime.datetime.now()), "claims": len(recs), "pairs": len(pids),
           "deployed": DEPLOYED, "deployed_metrics": BASE_M, "rerun_reproduced": not mismatch,
           "replay_vs_stored_status_mismatches": len(stored), "no_evidence_in_rerun": len(noev),
           "no_evidence_final_status": dict(collections.Counter(r["final"] for r in noev)), "date_filter_claims": datef,
           "note": "post-hoc description on the test benchmark; the best value per threshold was chosen on the same data and is not a better setting",
           "bootstrap": {"draws": B, "seed": 2026, "unit": "claim pair"}, "thresholds": res},
          io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("deployed:", BASE_M)
for name in GRIDS:
    print(name, res[name]["best_on_benchmark"], "| within 0.5 pt:", res[name]["within_half_point_of_deployed"])
print("written:", OUT)
