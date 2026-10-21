"""
analyze_dev_variants.py
=======================
Compares the prompt variants of run_dev_variants.py on the external
DEVELOPMENT splits. For each dataset and variant: accuracy, supported items
missed, contradicted items wrongly verified, and (AraStance) discuss items
wrongly verified; for the three-way variant, how each gold stance was labelled.
Paired differences against v0 resample whole clusters (AraStance: claim text;
ANS: headline), 10,000 draws, seed 2026.

Writes evaluation_results_v3/dev_variants/dev_summary.json
"""
import csv, io, json, os, random, re

BASE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(BASE, "evaluation_results_v3", "dev_variants")
rnd = random.Random(2026)
norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[ً-ْـ]", "", t)).strip()

cluster = {}
for i, line in enumerate(io.open(os.path.join(BASE, "external_data", "arastance", "dev.jsonl"), encoding="utf-8")):
    if line.strip():
        cluster["ara%d" % i] = norm(json.loads(line)["claim"])
ans = list(csv.DictReader(io.open(os.path.join(BASE, "external_data", "ans", "stance_dev.csv"), encoding="utf-8")))


def cl(i):
    return cluster["ara" + i.split("-")[1]] if i.startswith("aradev") else ans[int(i.split("-")[1])]["s1"]


def load(ds, v):
    p = os.path.join(D, "%s_%s.json" % (ds, v))
    return {r["id"]: r for r in json.load(io.open(p, encoding="utf-8"))["per_item"]} if os.path.exists(p) else None


out = {}
for ds, contra, neutral in (("arastance", "Disagree", "Discuss"), ("ans", "disagree", "other")):
    res = {v: load(ds, v) for v in ("v0", "v1", "v2")}
    res = {v: r for v, r in res.items() if r}
    if "v0" not in res:
        continue
    ids = [i for i in res["v0"] if all(r.get(i) and r[i]["pred"] is not None for r in res.values())]
    d = {"items": len(ids), "unread": {v: sum(x["pred"] is None for x in r.values()) for v, r in res.items()}, "variants": {}, "vs_v0": {}}
    for v, r in res.items():
        rows = [r[i] for i in ids]
        lab = lambda o: [x for x in rows if x["orig_label"] == o]
        sup = [x for x in rows if x["label"] == 1]
        d["variants"][v] = dict(
            accuracy=round(100 * sum(x["pred"] == x["label"] for x in rows) / len(rows), 2),
            supported_missed="%d/%d" % (sum(x["pred"] == 0 for x in sup), len(sup)),
            contradicted_verified="%d/%d" % (sum(x["pred"] == 1 for x in lab(contra)), len(lab(contra))),
            neutral_verified="%d/%d" % (sum(x["pred"] == 1 for x in lab(neutral)), len(lab(neutral))),
            three_way={o: {k: sum(x["verdict"] == k for x in lab(o)) for k in ("supported", "contradicted", "unconfirmed")}
                       for o in sorted({x["orig_label"] for x in rows})} if v == "v2" else None)
        if v != "v0":
            g = {}
            for i in ids:
                g.setdefault(cl(i), []).append(i)
            gl = list(g.values())
            c = lambda rr, i: int(rr[i]["pred"] == rr[i]["label"])
            diff = 100 * sum(c(r, i) - c(res["v0"], i) for i in ids) / len(ids); boots = []
            for _ in range(10000):
                s = [i for x in (rnd.choice(gl) for _ in gl) for i in x]
                boots.append(100 * sum(c(r, i) - c(res["v0"], i) for i in s) / len(s))
            boots.sort()
            d["vs_v0"][v] = dict(diff=round(diff, 2), ci95=[round(boots[249], 2), round(boots[9749], 2)], clusters=len(gl))
    out[ds] = d

json.dump(out, io.open(os.path.join(D, "dev_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for ds, d in out.items():
    print("\n==== %s dev  items %d  unread %s" % (ds, d["items"], d["unread"]))
    for v, m in d["variants"].items():
        print("  %s acc %6.2f  supported missed %s  contradicted verified %s  neutral verified %s" % (
            v, m["accuracy"], m["supported_missed"], m["contradicted_verified"], m["neutral_verified"]))
        if m["three_way"]:
            print("     three-way:", m["three_way"])
    for v, p in d["vs_v0"].items():
        print("  %s - v0: %+.2f %s (clusters %d)" % (v, p["diff"], p["ci95"], p["clusters"]))
