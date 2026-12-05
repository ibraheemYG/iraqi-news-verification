"""
analyze_reviewer_round_v3.py
============================
Reanalysis of stored predictions for the review notes of 2026-11-07. No model
call. Same pair-level bootstrap and sign-flip permutation as analyze_v3_stats.py
(10,000 draws, seed 2026).

  by_generator        system, standard RAG prompt and NLI (primary rule) for
                      each generating model of the benchmark pairs
  without_same_model  every Table 3 comparison with the 118 pairs written by
                      gpt-oss-120b (the verifying model) removed
  closedbook_full     the 6 closed-book answers that named neither option,
                      counted as errors and, separately, as "not verified"
  holm                Holm adjustment for the four primary comparisons and,
                      as a sensitivity check, for every reported comparison
  cost_rerun          Table 6 costs for the rerun, the run the check ablation
                      was replayed from
  confusion           confusion matrices of the main configurations

Writes evaluation_results_v3/reviewer_round_v3.json
"""
import io, json, math, os, random

BASE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(BASE, "evaluation_results_v3")
OUT = os.path.join(V3, "reviewer_round_v3.json")
assert not os.path.exists(OUT), "will not overwrite " + OUT
B, SEED = 10000, 2026
LABEL = {"supported": 1, "contradicted": 0}


def load(*p):
    return json.load(io.open(os.path.join(BASE, *p), encoding="utf-8"))


claims = load("paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json")
PAIRS = [int(p["pair_id"]) for p in claims]
GEN = {int(p["pair_id"]): p["generator"] for p in claims}


def per_item(name, field="pred"):
    return {(int(r["pair_id"]), r["side"]): r[field] for r in load("evaluation_results_v3", name)["per_item"]}


sys_main = per_item("eval_v3_full.json")
simple = per_item("simple_rag_v3.json")
nli = per_item("nli_baseline_v3.json", "sys_any_entail")
closed = per_item("closedbook_v3.json")
cap = load("evaluation_results_v3", "ablation_capture.json")["answers"]
sys_rerun = {(int(k.split("|")[0]), k.split("|")[1]): v["row"]["pred"] for k, v in cap.items()}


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


def scorable(keys, *preds):
    return [k for k in keys if all(p.get(k) is not None for p in preds)]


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
    point = metrics(pred, keys); draws = {m: [] for m in ("accuracy", "contradicted_not_verified")}
    for _ in range(B):
        m = metrics(pred, [k for g in (rnd.choice(groups) for _ in groups) for k in g])
        for name in draws:
            draws[name].append(m[name])
    out = {name: dict(value=round(point[name], 2), ci95=[round(pct(v, .025), 2), round(pct(v, .975), 2)]) for name, v in draws.items()}
    out.update({c: point[c] for c in ("n", "TP", "TN", "FP", "FN")})
    return out


def compare(name, a, b, keys, rnd):
    correct = lambda pred, k: int(pred[k] == LABEL[k[1]])
    groups = by_pair(keys); gl = list(groups.values())
    d_pair = [sum(correct(a, k) - correct(b, k) for k in g) for g in gl]
    boots = []
    for _ in range(B):
        ks = [k for g in (rnd.choice(gl) for _ in gl) for k in g]
        boots.append(100 * sum(correct(a, k) - correct(b, k) for k in ks) / len(ks))
    obs, hits = abs(sum(d_pair)), 0
    for _ in range(B):
        hits += abs(sum(d if rnd.random() < .5 else -d for d in d_pair)) >= obs
    return dict(comparison=name, claims=len(keys), diff_points=round(100 * sum(d_pair) / len(keys), 2),
                diff_ci95=[round(pct(boots, .025), 2), round(pct(boots, .975), 2)], p_pair_permutation=round((hits + 1) / (B + 1), 4))


rnd = random.Random(SEED)
ALL = [(pid, s) for pid in PAIRS for s in ("supported", "contradicted")]
out = {"method": "pair bootstrap and sign-flip permutation, %d draws, seed %d" % (B, SEED)}

# ---------------------------------------------------------------- by generating model
out["by_generator"] = {}
for g in sorted(set(GEN.values())):
    keys = [k for k in ALL if GEN[k[0]] == g]
    out["by_generator"][g] = {"pairs": len(keys) // 2,
                              "system": ci(sys_main, scorable(keys, sys_main), rnd),
                              "standard_prompt": ci(simple, scorable(keys, simple), rnd),
                              "nli_primary": ci(nli, scorable(keys, nli), rnd)}

# ---------------------------------------------------------------- without the 118 same-model pairs
keep = [k for k in ALL if GEN[k[0]] != "openai/gpt-oss-120b"]
out["without_same_model"] = {
    "pairs": len(keep) // 2,
    "system": ci(sys_main, scorable(keep, sys_main), rnd),
    "comparisons": [compare("system vs closed-book", sys_main, closed, scorable(keep, sys_main, closed), rnd),
                    compare("system vs NLI primary (system passages)", sys_main, nli, scorable(keep, sys_main, nli), rnd),
                    compare("system vs standard prompt", sys_main, simple, scorable(keep, sys_main, simple), rnd)]}

# ---------------------------------------------------------------- closed-book on all 1,072
invalid = [k for k in ALL if closed.get(k) is None]
as_error = {k: (closed[k] if closed.get(k) is not None else 1 - LABEL[k[1]]) for k in ALL}
as_unverified = {k: (closed[k] if closed.get(k) is not None else 0) for k in ALL}
out["closedbook_full"] = {"invalid": [list(k) for k in invalid],
                          "invalid_as_error": ci(as_error, ALL, rnd),
                          "invalid_as_unverified": ci(as_unverified, ALL, rnd),
                          "system_vs_closedbook_invalid_as_error": compare("system vs closed-book, invalid = error", sys_main, as_error, ALL, rnd)}

# ---------------------------------------------------------------- Holm
stats = load("evaluation_results_v3", "stats_v3.json")["comparisons"]
ext = load("evaluation_results_v3", "external", "external_summary.json")["datasets"]
fam = [(c["comparison"], c["p_pair_permutation"]) for c in stats]
for ds in ("ans", "arastance"):
    for name, v in ext[ds]["paired"].items():
        fam.append(("%s: %s" % (ds, name), v["p"]))
PRIMARY = ["full system (main) vs same model without evidence",
           "full system (main) vs NLI sys_any_entail",
           "full system (main) vs simple RAG (same model, same evidence, generic prompt)",
           "CONTROLLED gpt-oss-120b vs Claude Haiku 4.5, byte-identical prompts"]


def holm(items):
    order = sorted(items, key=lambda x: x[1]); m = len(order); adj, run = {}, 0.0
    for i, (n, p) in enumerate(order):
        run = max(run, min(1.0, (m - i) * p)); adj[n] = round(run, 4)
    return [dict(comparison=n, p=p, p_holm=adj[n]) for n, p in items]


prim = [x for x in fam if x[0] in PRIMARY]
assert len(prim) == len(PRIMARY), [x[0] for x in prim]
out["holm"] = {"primary_family": holm(prim), "all_reported": holm(fam)}

# ---------------------------------------------------------------- Table 6, rerun row
rr = metrics(sys_rerun, scorable(ALL, sys_rerun))
out["cost_rerun"] = {"FP": rr["FP"], "FN": rr["FN"], "n": rr["n"],
                     "per_1000": {str(r): round(1000 * (rr["FN"] + r * rr["FP"]) / rr["n"], 1) for r in (0.5, 1, 2, 3, 5, 10)}}

# ---------------------------------------------------------------- confusion matrices
out["confusion"] = {name: {c: metrics(p, scorable(ALL, p))[c] for c in ("n", "TP", "FN", "FP", "TN")}
                    for name, p in (("system_main", sys_main), ("system_rerun", sys_rerun), ("standard_prompt", simple),
                                    ("nli_primary_system_passages", nli), ("closedbook", closed))}

json.dump(out, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("without_same_model", "closedbook_full", "cost_rerun", "confusion")}, ensure_ascii=False, indent=1)[:4000])
for g, v in out["by_generator"].items():
    print("%-22s pairs %3d | system acc %s cnv %s | std %s | nli %s" % (
        g, v["pairs"], v["system"]["accuracy"], v["system"]["contradicted_not_verified"],
        v["standard_prompt"]["accuracy"]["value"], v["nli_primary"]["accuracy"]["value"]))
for r in out["holm"]["primary_family"]:
    print("PRIMARY", r)
print("written:", OUT)
