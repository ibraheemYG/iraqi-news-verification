"""
cost_sensitivity_v3.py
======================
When is the system's operating point the cheaper one? Let r be the cost of
confirming a contradicted claim (a false confirmation, FP) relative to the
cost of leaving a supported claim unconfirmed (a missed confirmation, FN).
For two configurations A and B scored on the same claims, A is cheaper when

    r * FP_A + FN_A  <  r * FP_B + FN_B,

so the break-even ratio is r* = (FN_A - FN_B) / (FP_B - FP_A) whenever
FP_A < FP_B. Intervals for r* come from the same pair-level bootstrap used
elsewhere (10,000 resamples, seed 2026); resamples in which A no longer has
fewer false confirmations are counted and reported, not dropped silently.

Computed from saved predictions only; no model is called.
Writes evaluation_results_v3/cost_sensitivity_v3.json
"""
import io, json, os, random, re, sys, csv

BASE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(BASE, "evaluation_results_v3")
sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))
from intelligence import _llm_confirms, _llm_rejects
os.chdir(BASE)
B, SEED = 10000, 2026
rnd = random.Random(SEED)


def load(*p):
    return json.load(io.open(os.path.join(BASE, *p), encoding="utf-8"))


LAB = {"supported": 1, "contradicted": 0}
system = {(r["pair_id"], r["side"]): r["pred"] for r in load("evaluation_results_v3", "eval_v3_full.json")["per_item"]}
simple = {(r["pair_id"], r["side"]): r["pred"] for r in load("evaluation_results_v3", "simple_rag_v3.json")["per_item"]}
cap = load("evaluation_results_v3", "ablation_capture.json")["answers"]
rerun, no_checks = {}, {}
for k, v in cap.items():
    pid, side = k.split("|"); key = (int(pid), side)
    rerun[key] = v["row"]["pred"]
    no_checks[key] = int(_llm_confirms(v["verdict"]) and not _llm_rejects(v["verdict"]))
nli = {(r["pair_id"], r["side"]): r["sys_any_entail"] for r in load("evaluation_results_v3", "nli_baseline_v3.json")["per_item"]}


def counts(pred, keys, label):
    fp = sum(label[k] == 0 and pred[k] == 1 for k in keys)
    fn = sum(label[k] == 1 and pred[k] == 0 for k in keys)
    return fp, fn


def breakeven(a, b, keys, label, cluster):
    fpa, fna = counts(a, keys, label); fpb, fnb = counts(b, keys, label)
    point = (fna - fnb) / (fpb - fpa) if fpb != fpa else None
    groups = {}
    for k in keys:
        groups.setdefault(cluster(k), []).append(k)
    gl = list(groups.values()); vals, flipped = [], 0
    for _ in range(B):
        s = [k for g in (rnd.choice(gl) for _ in gl) for k in g]
        fa, na = counts(a, s, label); fb, nb = counts(b, s, label)
        if fb <= fa:
            flipped += 1; continue
        vals.append((na - nb) / (fb - fa))
    vals.sort()
    ci = [round(vals[int(0.025 * len(vals))], 2), round(vals[int(0.975 * len(vals)) - 1], 2)] if vals else None
    return dict(FP_A=fpa, FN_A=fna, FP_B=fpb, FN_B=fnb, breakeven=round(point, 2) if point is not None else None,
                ci95=ci, resamples_where_A_lost_its_FP_advantage=flipped)


out = {"note": __doc__.strip().split("\n\n")[1], "benchmark": {}, "external": {}, "cost_per_1000": {}}
keys = sorted(system)
label = {k: LAB[k[1]] for k in keys}
pair = lambda k: k[0]
out["benchmark"]["system_vs_standard_prompt"] = breakeven(system, simple, keys, label, pair)
out["benchmark"]["rerun_with_checks_vs_without_checks"] = breakeven(rerun, no_checks, keys, label, pair)
out["benchmark"]["system_vs_nli_system_passages"] = breakeven(system, nli, keys, label, pair)

# expected cost per 1,000 claims (in units of one missed confirmation) for a grid of ratios
for r in (0.5, 1, 2, 3, 5, 10):
    out["cost_per_1000"][str(r)] = {name: round(1000 * (r * counts(p, keys, label)[0] + counts(p, keys, label)[1]) / len(keys), 1)
                                    for name, p in (("system", system), ("standard prompt", simple),
                                                    ("model verdict without checks", no_checks), ("NLI, system passages", nli))}

# external datasets: system vs standard prompt
norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[ً-ْـ]", "", t)).strip()
ans_rows = list(csv.DictReader(io.open(os.path.join(BASE, "external_data", "ans", "stance_test.csv"), encoding="utf-8")))
ara_lines = [json.loads(l) for l in io.open(os.path.join(BASE, "external_data", "arastance", "test.jsonl"), encoding="utf-8") if l.strip()]
for ds in ("ans", "arastance"):
    s = {r["id"]: r for r in load("evaluation_results_v3", "external", ds + "_system.json")["per_item"]}
    p = {r["id"]: r for r in load("evaluation_results_v3", "external", ds + "_simple.json")["per_item"]}
    ids = [i for i in s if s[i]["pred"] is not None and p[i]["pred"] is not None and s[i]["orig_label"] != "Unrelated"]
    lab = {i: s[i]["label"] for i in ids}
    clus = (lambda i: norm(ans_rows[int(i.split("-")[1])]["s1"])) if ds == "ans" else \
           (lambda i: norm(ara_lines[int(i.split("-")[1])]["claim"]))
    out["external"][ds] = breakeven({i: s[i]["pred"] for i in ids}, {i: p[i]["pred"] for i in ids}, ids, lab, clus)

json.dump(out, io.open(os.path.join(V3, "cost_sensitivity_v3.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("benchmark", "external")}, ensure_ascii=False, indent=1))
print("cost per 1000 claims:", json.dumps(out["cost_per_1000"], ensure_ascii=False))
