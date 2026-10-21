"""
analyze_v3_stats.py
===================
Confidence intervals and paired tests for the V3 evaluation, computed from
result files only (no API calls).

The two claims of a pair share one source post, so they are not independent.
Every interval and test here resamples or permutes whole pairs:

  * 95% intervals: percentile bootstrap over pairs, 10,000 resamples, seed 2026;
  * paired differences: the same pair bootstrap on the difference, plus a
    sign-flip permutation test on per-pair differences (10,000 draws);
  * exact McNemar on claims is also reported, labelled as assuming independent
    claims, for readers who expect it.

Comparisons are made only on claims both sides could score.

Model verdicts are read with one parser for both models (verdict_to_pred, the
pipeline's own reading, as in score_from_verdicts.py), so the Haiku and gpt-oss
verdict lines are extracted the same way.

Writes evaluation_results_v3/stats_v3.json
"""
import io, json, math, os, random, sys

BASE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(BASE, "evaluation_results_v3")
sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))
from intelligence import _explicit_verdict, _llm_confirms, _llm_rejects

B, SEED = 10000, 2026


def load(*p):
    return json.load(io.open(os.path.join(BASE, *p), encoding="utf-8"))


def verdict_to_pred(text):
    e = _explicit_verdict(text)
    if e == "confirm":
        return 1
    if e == "reject":
        return 0
    if _llm_confirms(text):
        return 1
    if _llm_rejects(text):
        return 0
    return 0


claims = load("paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json")
PAIRS = [p["pair_id"] for p in claims]
LABEL = {"supported": 1, "contradicted": 0}

# ---------------------------------------------------------------- predictions, keyed (pair_id, side)
sys_main = {(r["pair_id"], r["side"]): r["pred"] for r in load("evaluation_results_v3", "eval_v3_full.json")["per_item"]}
cap = load("evaluation_results_v3", "ablation_capture.json")["answers"]
sys_rerun, llm_only, gpt_verdict = {}, {}, {}
for k, v in cap.items():
    pid, side = k.split("|"); key = (int(pid), side)
    sys_rerun[key] = v["row"]["pred"]
    t = v.get("verdict")
    llm_only[key] = None if t is None else int(_llm_confirms(t) and not _llm_rejects(t))
    gpt_verdict[key] = None if t is None else verdict_to_pred(t)
closed = {(r["pair_id"], r["side"]): r["pred"] for r in load("evaluation_results_v3", "closedbook_v3.json")["per_item"]}
v3 = set(PAIRS)
haiku = {}
for r in load("evaluation_results_dataset_v1", "dataset_v1_verdict_scored.json")["per_item"]:
    if r["pair_id"] in v3:
        haiku[(r["pair_id"], "supported" if r["label"] == 1 else "contradicted")] = r["pred"]

parity_path = os.path.join(V3, "prompt_parity.json")
parity = None
if os.path.exists(parity_path):
    parity = {(r["pair_id"], r["side"]): r["identical"] for r in load("evaluation_results_v3", "prompt_parity.json")["per_item"]}


def metrics(pred, keys):
    TP = TN = FP = FN = 0
    for k in keys:
        y, p = LABEL[k[1]], pred[k]
        TP += y == 1 and p == 1; TN += y == 0 and p == 0; FP += y == 0 and p == 1; FN += y == 1 and p == 0
    n = TP + TN + FP + FN
    P = TP / (TP + FP) if TP + FP else float("nan"); R = TP / (TP + FN) if TP + FN else float("nan")
    return dict(n=n, TP=TP, TN=TN, FP=FP, FN=FN, accuracy=100 * (TP + TN) / n, precision=100 * P, recall=100 * R,
                f1=200 * P * R / (P + R) if P + R else float("nan"),
                contradicted_not_verified=100 * TN / (TN + FP) if TN + FP else float("nan"))


def scorable(*preds):
    return [(pid, s) for pid in PAIRS for s in ("supported", "contradicted")
            if all(p.get((pid, s)) is not None for p in preds)]


def by_pair(keys):
    d = {}
    for k in keys:
        d.setdefault(k[0], []).append(k)
    return d


def pct(xs, q):
    xs = sorted(x for x in xs if not math.isnan(x)); i = (len(xs) - 1) * q
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def ci(pred, keys, rnd):
    groups = list(by_pair(keys).values())
    point = metrics(pred, keys); draws = {m: [] for m in ("accuracy", "precision", "recall", "f1", "contradicted_not_verified")}
    for _ in range(B):
        ks = [k for g in (rnd.choice(groups) for _ in groups) for k in g]
        m = metrics(pred, ks)
        for name in draws:
            draws[name].append(m[name])
    return {name: dict(value=round(point[name], 2), ci95=[round(pct(v, .025), 2), round(pct(v, .975), 2)])
            for name, v in draws.items()} | {c: point[c] for c in ("n", "TP", "TN", "FP", "FN")}


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(name, a, b, keys, rnd, note=""):
    correct = lambda pred, k: int(pred[k] == LABEL[k[1]])
    groups = by_pair(keys)
    d_pair = [sum(correct(a, k) - correct(b, k) for k in g) for g in groups.values()]
    n = len(keys)
    diff = 100 * sum(d_pair) / n
    gl = list(groups.values()); boots = []
    for _ in range(B):
        ks = [k for g in (rnd.choice(gl) for _ in gl) for k in g]
        boots.append(100 * sum(correct(a, k) - correct(b, k) for k in ks) / len(ks))
    obs = abs(sum(d_pair)); hits = 0
    for _ in range(B):
        hits += abs(sum(d if rnd.random() < .5 else -d for d in d_pair)) >= obs
    b_ = sum(correct(a, k) and not correct(b, k) for k in keys)
    c_ = sum(correct(b, k) and not correct(a, k) for k in keys)
    return dict(comparison=name, claims=n, pairs=len(groups), accuracy_a=round(100 * sum(correct(a, k) for k in keys) / n, 2),
                accuracy_b=round(100 * sum(correct(b, k) for k in keys) / n, 2), diff_points=round(diff, 2),
                diff_ci95=[round(pct(boots, .025), 2), round(pct(boots, .975), 2)],
                p_pair_permutation=round((hits + 1) / (B + 1), 4),
                only_a_correct=b_, only_b_correct=c_, p_mcnemar_exact_claims_independent=round(mcnemar_exact(b_, c_), 4),
                note=note)


rnd = random.Random(SEED)
out = {"method": __doc__.strip().split("\n\n")[1], "bootstrap_resamples": B, "seed": SEED, "intervals": {}, "comparisons": []}

all_keys = scorable(sys_main)
out["intervals"]["system_main"] = ci(sys_main, all_keys, rnd)
out["intervals"]["system_rerun"] = ci(sys_rerun, scorable(sys_rerun), rnd)
out["intervals"]["gptoss_evidence_no_postprocessing"] = ci(llm_only, scorable(llm_only), rnd)
cb_keys = scorable(sys_main, closed)
out["intervals"]["system_main_on_closedbook_scorable"] = ci(sys_main, cb_keys, rnd)
out["intervals"]["closedbook"] = ci(closed, cb_keys, rnd)
out["closedbook_excluded"] = [dict(pair_id=k[0], side=k[1]) for k in all_keys if closed.get(k) is None]

out["comparisons"].append(compare("main run vs rerun (same system)", sys_main, sys_rerun, scorable(sys_main, sys_rerun), rnd))
out["comparisons"].append(compare("rerun: full system vs evidence verdict without post-processing",
                                  sys_rerun, llm_only, scorable(sys_rerun, llm_only), rnd,
                                  "same stored model answers; only the post-generation checks differ"))
out["comparisons"].append(compare("full system (main) vs same model without evidence", sys_main, closed, cb_keys, rnd,
                                  "differs in prompt, evidence, decision policy and post-processing, not retrieval alone"))
hk = scorable(gpt_verdict, haiku)
out["comparisons"].append(compare("gpt-oss-120b vs Claude Haiku 4.5, verdict line, same parser", gpt_verdict, haiku, hk, rnd,
                                  "Haiku answers are from the 7 Sep 2026 batch"))
out["intervals"]["gptoss_verdict_line"] = ci(gpt_verdict, hk, rnd)
out["intervals"]["haiku_verdict_line"] = ci(haiku, hk, rnd)
if parity:
    same = [k for k in hk if parity.get(k)]
    out["prompt_parity"] = dict(identical=len(same), of=len(hk))
src_path = os.path.join(V3, "prompt_parity_sources.json")
if os.path.exists(src_path):
    src = {(r["pair_id"], r["side"]): r for r in load("evaluation_results_v3", "prompt_parity_sources.json")}
    same_set = [k for k in hk if set(src[k]["urls_now"]) == set(src[k]["urls_sep7"])]
    out["source_parity"] = dict(same_source_set=len(same_set),
                                same_top_source=sum(bool(src[k]["urls_now"]) and src[k]["urls_now"][:1] == src[k]["urls_sep7"][:1] for k in hk),
                                of=len(hk))
    out["comparisons"].append(compare("gpt-oss-120b vs Claude Haiku 4.5, claims with the same retrieved sources",
                                      gpt_verdict, haiku, same_set, rnd,
                                      "same set of source links; the prompt template still differs"))
    out["intervals"]["gptoss_verdict_line_same_sources"] = ci(gpt_verdict, same_set, rnd)
    out["intervals"]["haiku_verdict_line_same_sources"] = ci(haiku, same_set, rnd)

ctrl_path = os.path.join(V3, "controlled_haiku_prompts.json")
if os.path.exists(ctrl_path):
    ctrl = load("evaluation_results_v3", "controlled_haiku_prompts.json")
    gpt_on_haiku = {(r["pair_id"], "supported" if r["label"] == 1 else "contradicted"): r["pred"] for r in ctrl["per_item"]}
    ck = scorable(gpt_on_haiku, haiku)
    out["controlled"] = dict(errors=sum(r["pred"] is None for r in ctrl["per_item"]), settings=ctrl["metadata"])
    out["comparisons"].append(compare("CONTROLLED gpt-oss-120b vs Claude Haiku 4.5, byte-identical prompts",
                                      gpt_on_haiku, haiku, ck, rnd,
                                      "gpt-oss given the exact system and user prompts Haiku received on 7 Sep; same parser"))
    out["intervals"]["gptoss_on_haiku_prompts"] = ci(gpt_on_haiku, ck, rnd)
    out["intervals"]["haiku_on_own_prompts"] = ci(haiku, ck, rnd)
    out["comparisons"].append(compare("gpt-oss-120b: Sep 7 prompts vs today's prompts (same model, verdict line)",
                                      gpt_on_haiku, gpt_verdict, scorable(gpt_on_haiku, gpt_verdict), rnd,
                                      "effect of the prompt template and retrieval changes since 7 Sep"))

nli_path = os.path.join(V3, "nli_baseline_v3.json")
if os.path.exists(nli_path):
    nli = load("evaluation_results_v3", "nli_baseline_v3.json")["per_item"]
    for rule in ("sys_any_entail", "sys_max_prob", "oracle_any_entail", "oracle_max_prob"):
        pred = {(r["pair_id"], r["side"]): r[rule] for r in nli}
        out["intervals"]["nli_" + rule] = ci(pred, scorable(pred), rnd)
        if rule in ("sys_any_entail", "oracle_max_prob"):
            out["comparisons"].append(compare("full system (main) vs NLI %s" % rule, sys_main, pred,
                                              scorable(sys_main, pred), rnd,
                                              "mDeBERTa-v3 XNLI, no fine-tuning; any_entail is the pre-declared primary rule"))

srag_path = os.path.join(V3, "simple_rag_v3.json")
if os.path.exists(srag_path):
    srag = {(r["pair_id"], r["side"]): r["pred"] for r in load("evaluation_results_v3", "simple_rag_v3.json")["per_item"]}
    sk = scorable(sys_main, srag)
    out["intervals"]["simple_rag"] = ci(srag, sk, rnd)
    out["intervals"]["system_main_on_simple_rag_scorable"] = ci(sys_main, sk, rnd)
    out["comparisons"].append(compare("full system (main) vs simple RAG (same model, same evidence, generic prompt)",
                                      sys_main, srag, sk, rnd, "simple RAG: three-way generic prompt, no policy or checks"))
    out["comparisons"].append(compare("evidence verdict without post-processing (rerun) vs simple RAG",
                                      llm_only, srag, scorable(llm_only, srag), rnd,
                                      "isolates the system prompt from the post-generation checks"))

json.dump(out, io.open(os.path.join(V3, "stats_v3.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in out["intervals"].items():
    print("%-38s n=%4d acc %.2f [%s]  F1 %.2f  rejected-contra %.2f" % (k, v["n"], v["accuracy"]["value"],
          " – ".join(map(str, v["accuracy"]["ci95"])), v["f1"]["value"], v["contradicted_not_verified"]["value"]))
for c in out["comparisons"]:
    print("%s\n   n=%d  %.2f vs %.2f  diff %+.2f [%s]  perm p=%.4f  only A %d / only B %d  McNemar p=%.4f" % (
        c["comparison"], c["claims"], c["accuracy_a"], c["accuracy_b"], c["diff_points"],
        " – ".join(map(str, c["diff_ci95"])), c["p_pair_permutation"], c["only_a_correct"], c["only_b_correct"],
        c["p_mcnemar_exact_claims_independent"]))
print("closed-book excluded:", out["closedbook_excluded"])
if parity:
    print("prompt parity:", out["prompt_parity"])
