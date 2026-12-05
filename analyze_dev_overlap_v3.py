"""
analyze_dev_overlap_v3.py
=========================
Question raised at the supervisor's review (2026-11-14): was the final
benchmark independent of the claims used while the system was being developed?

The pipeline's prompt, decision policy and checks were revised in August 2026
against earlier versions of the claim set (evaluation_results_claims/). This
script measures how many pairs of the final benchmark (Mendeley V3, 536 pairs)
contain a claim whose text was already used in those development runs, and
compares the stored final results on the two groups of pairs. No model is
called: every figure comes from stored outputs.

  seen pair    at least one of its two claims appears, with identical text,
               in a development run of August 2026
  unseen pair  neither claim appears in any development run

Also checks the 49 claims on which the retrieval weights were chosen
(claim_set/paraphrase_set.json) against the benchmark's source posts.

Output: evaluation_results_v3/dev_overlap_v3.json

    python analyze_dev_overlap_v3.py
"""
import glob, io, json, os, random, re

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "evaluation_results_v3", "dev_overlap_v3.json")
assert not os.path.exists(OUT), "will not overwrite " + OUT
B, SEED = 10000, 2026


def load(*p):
    return json.load(io.open(os.path.join(ROOT, *p), encoding="utf-8"))


norm = lambda s: re.sub(r"\s+", " ", (s or "").strip())
v3 = load("paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json")
assert len(v3) == 536

# ---- claims used in the development runs ----
dev_files = sorted(glob.glob(os.path.join(ROOT, "evaluation_results_claims", "*eval_results*.json"))) + \
    [os.path.join(ROOT, "evaluation_results_claims", "claim_eval_haiku_50pilot.json")]
dev_text, per_file = set(), {}
for f in dev_files:
    d = json.load(io.open(f, encoding="utf-8"))
    items = d.get("per_item") or d.get("per_query") or []
    t = {norm(i.get("claim") or i.get("query")) for i in items if isinstance(i, dict) and (i.get("claim") or i.get("query"))}
    per_file[os.path.basename(f)] = {"date": str(d.get("metadata", {}).get("date"))[:10], "claims": len(t)}
    dev_text |= t
dev_text.discard("")

seen = {}
for p in v3:
    a, b = norm(p["claim_supported"]) in dev_text, norm(p["claim_contradicted"]) in dev_text
    seen[str(p["pair_id"])] = a or b
n_seen = sum(seen.values())
claims_seen = sum((norm(p["claim_supported"]) in dev_text) + (norm(p["claim_contradicted"]) in dev_text) for p in v3)

# ---- retrieval-weight development set ----
para = load("claim_set", "paraphrase_set.json")
urls = {p["source_url"] for p in v3}
para_urls = {x.get("gold") or x.get("gold_url") or x.get("url") or x.get("source_url") for x in para}
para_keys = sorted(para[0].keys())
para_text = {norm(v) for x in para for v in x.values() if isinstance(v, str)}
v3_text = {norm(p["claim_supported"]) for p in v3} | {norm(p["claim_contradicted"]) for p in v3}


# ---- stored final predictions ----
def preds(path, field="pred"):
    out = {}
    for i in load(*path)["per_item"]:
        v = i.get(field)
        out[(str(i["pair_id"]), i["side"])] = None if v is None else int(v)
    return out


LABEL = {(str(i["pair_id"]), i["side"]): int(i["label"]) for i in load("evaluation_results_v3", "eval_v3_full.json")["per_item"]}
METHODS = {
    "system_main": preds(("evaluation_results_v3", "eval_v3_full.json")),
    "standard_prompt": preds(("evaluation_results_v3", "simple_rag_v3.json")),
    "nli_primary_system_passages": preds(("evaluation_results_v3", "nli_baseline_v3.json"), "sys_any_entail"),
}
assert len(LABEL) == 1072 and all(len(m) == 1072 for m in METHODS.values())
PAIRS = sorted(seen, key=int)
SIDES = ("supported", "contradicted")


def pair_score(m, pid):
    """(correct, total, contradicted left unconfirmed, contradicted total) for one pair."""
    c = sum(METHODS[m][(pid, s)] == LABEL[(pid, s)] for s in SIDES)
    return c, 2, int(METHODS[m][(pid, "contradicted")] == 0), 1


def acc(m, pids):
    sc = [pair_score(m, p) for p in pids]
    return 100.0 * sum(x[0] for x in sc) / sum(x[1] for x in sc), 100.0 * sum(x[2] for x in sc) / sum(x[3] for x in sc)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


rnd = random.Random(SEED)
groups = {"seen": [p for p in PAIRS if seen[p]], "unseen": [p for p in PAIRS if not seen[p]]}
res = {}
for m in METHODS:
    res[m] = {}
    boots = {}
    for g, pids in groups.items():
        a, u = acc(m, pids)
        bs = []
        for _ in range(B):
            smp = [pids[rnd.randrange(len(pids))] for _ in pids]
            bs.append(acc(m, smp)[0])
        boots[g] = bs
        res[m][g] = {"pairs": len(pids), "accuracy": round(a, 2), "ci95": [round(pct(bs, .025), 2), round(pct(bs, .975), 2)],
                     "contradicted_unconfirmed": round(u, 2)}
    diff = [x - y for x, y in zip(boots["unseen"], boots["seen"])]
    obs = res[m]["unseen"]["accuracy"] - res[m]["seen"]["accuracy"]
    # permutation of the seen/unseen label over pairs
    ge = 0
    allp = groups["seen"] + groups["unseen"]
    k = len(groups["unseen"])
    for _ in range(B):
        rnd.shuffle(allp)
        d = acc(m, allp[:k])[0] - acc(m, allp[k:])[0]
        ge += abs(d) >= abs(obs) - 1e-12
    res[m]["unseen_minus_seen"] = {"difference": round(obs, 2), "ci95": [round(pct(diff, .025), 2), round(pct(diff, .975), 2)],
                                   "p_permutation": round((ge + 1) / (B + 1), 4)}

# system minus standard prompt inside each group (paired over pairs, sign-flip)
paired = {}
for g, pids in groups.items():
    d = [pair_score("system_main", p)[0] - pair_score("standard_prompt", p)[0] for p in pids]
    obs = 100.0 * sum(d) / (2 * len(pids))
    ge = 0
    for _ in range(B):
        s = sum(x if rnd.random() < .5 else -x for x in d)
        ge += abs(100.0 * s / (2 * len(pids))) >= abs(obs) - 1e-12
    bs = []
    for _ in range(B):
        smp = [d[rnd.randrange(len(d))] for _ in d]
        bs.append(100.0 * sum(smp) / (2 * len(d)))
    paired[g] = {"system_minus_standard": round(obs, 2), "ci95": [round(pct(bs, .025), 2), round(pct(bs, .975), 2)],
                 "p_sign_flip": round((ge + 1) / (B + 1), 4)}

out = {
    "method": "pairs split by whether a claim's text occurs in a development run; pair bootstrap and permutation, %d draws, seed %d" % (B, SEED),
    "development_runs": per_file,
    "development_claim_texts": len(dev_text),
    "benchmark": {"pairs": 536, "pairs_seen": n_seen, "pairs_unseen": 536 - n_seen, "claims_seen": claims_seen, "claims_total": 1072},
    "by_generator_unseen": {},
    "results": res,
    "system_vs_standard_prompt": paired,
    "retrieval_weight_development_set": {"claims": len(para), "keys": para_keys,
                                         "source_posts_in_benchmark": len({u for u in para_urls if u} & urls),
                                         "claim_texts_in_benchmark": len(para_text & v3_text)},
}
# ---- error counts, edit types and the exact McNemar test on the later pairs ----
from math import comb
TYPE = {str(p["pair_id"]): p["verified_type"] for p in v3}
counts = {}
for g, pids in groups.items():
    t = {}
    for p in pids:
        t[TYPE[p]] = t.get(TYPE[p], 0) + 1
    counts[g] = {"edit_types": t}
    for m in ("system_main", "standard_prompt"):
        counts[g][m] = {"contradicted_confirmed": sum(METHODS[m][(p, "contradicted")] == 1 for p in pids),
                        "supported_missed": sum(METHODS[m][(p, "supported")] == 0 for p in pids)}
u = groups["unseen"]
b_ = sum(METHODS["system_main"][(p, "contradicted")] == 1 and METHODS["standard_prompt"][(p, "contradicted")] == 0 for p in u)
c_ = sum(METHODS["system_main"][(p, "contradicted")] == 0 and METHODS["standard_prompt"][(p, "contradicted")] == 1 for p in u)
n_ = b_ + c_
out["error_counts"] = counts
out["mcnemar_unseen_contradicted"] = {"system_only_confirms": b_, "standard_only_confirms": c_,
                                      "p_exact": min(1.0, 2 * sum(comb(n_, k) for k in range(0, min(b_, c_) + 1)) / 2 ** n_)}

# ---- how often the raw-cosine thresholds bind in the main run (evidence_v3.json) ----
ev = load("evaluation_results_v3", "evidence_v3.json")["claims"]
best = [max(c["similarity"] for c in x["contexts"]) for x in ev if x.get("contexts")]
sb = sorted(best)
out["threshold_binding"] = {"claims": len(ev), "no_evidence_branch": sum(not x.get("is_relevant") for x in ev),
                            "best_raw_cosine_below": {str(c): sum(v < c for v in best) for c in (0.40, 0.45, 0.55, 0.60, 0.75)},
                            "median_best_raw_cosine": round((sb[len(sb) // 2 - 1] + sb[len(sb) // 2]) / 2, 3)}

gen = {}
for p in v3:
    if not seen[str(p["pair_id"])]:
        gen[p.get("generator") or "unrecorded"] = gen.get(p.get("generator") or "unrecorded", 0) + 1
out["by_generator_unseen"] = gen
io.open(OUT, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps({k: out[k] for k in ("benchmark", "results", "system_vs_standard_prompt", "retrieval_weight_development_set", "by_generator_unseen")},
                 ensure_ascii=False, indent=1))
