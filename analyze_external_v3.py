"""
analyze_external_v3.py
======================
Scores the external verification-stage test (run_external_v3.py) on ANS and
AraStance, with the label mapping fixed in that script.

Items that share evidence or a claim are not independent: in ANS several
claims are written from one headline, in AraStance one claim comes with
several articles. Intervals and paired tests therefore resample or permute
whole clusters (ANS: the headline s1; AraStance: the claim), 10,000 draws,
seed 2026.

Primary scores:
  ANS        all 379 test items;
  AraStance  pairs labelled agree, disagree or discuss; unrelated pairs are
             reported apart as the share wrongly verified.
Also reported for each method: contradicted items wrongly verified (ANS
disagree; AraStance disagree), and supported items missed.

Writes evaluation_results_v3/external/external_summary.json
"""
import csv, io, json, math, os, random

BASE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(BASE, "evaluation_results_v3", "external")
B, SEED = 10000, 2026
rnd = random.Random(SEED)

ans_rows = list(csv.DictReader(io.open(os.path.join(BASE, "external_data", "ans", "stance_test.csv"), encoding="utf-8")))
cluster = {"ans-%d" % i: "ans:" + r["s1"] for i, r in enumerate(ans_rows)}


# AraStance: 12 claims appear twice in the test split under different files;
# cluster on the normalised claim text so repeated claims stay together.
import re
_norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[ً-ْـ]", "", t)).strip()
for i, line in enumerate(io.open(os.path.join(BASE, "external_data", "arastance", "test.jsonl"), encoding="utf-8")):
    if line.strip():
        cluster["ara-line-%d" % i] = "ara:" + _norm(json.loads(line)["claim"])


def cl(item_id):
    if item_id.startswith("ara-"):
        return cluster["ara-line-" + item_id.split("-")[1]]
    return cluster[item_id]


def load(ds, m):
    p = os.path.join(EXT, "%s_%s.json" % (ds, m))
    return {r["id"]: r for r in json.load(io.open(p, encoding="utf-8"))["per_item"]} if os.path.exists(p) else None


def metrics(rows, pred_key="pred"):
    TP = sum(r["label"] == 1 and r[pred_key] == 1 for r in rows); TN = sum(r["label"] == 0 and r[pred_key] == 0 for r in rows)
    FP = sum(r["label"] == 0 and r[pred_key] == 1 for r in rows); FN = sum(r["label"] == 1 and r[pred_key] == 0 for r in rows)
    n = len(rows); P = TP / (TP + FP) if TP + FP else float("nan"); R = TP / (TP + FN) if TP + FN else float("nan")
    return dict(n=n, TP=TP, TN=TN, FP=FP, FN=FN, accuracy=100 * (TP + TN) / n if n else float("nan"),
                precision=100 * P, recall=100 * R, f1=200 * P * R / (P + R) if P + R else float("nan"))


def pct(xs, q):
    xs = sorted(x for x in xs if not math.isnan(x)); i = (len(xs) - 1) * q
    lo, hi = int(math.floor(i)), int(math.ceil(i)); return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def groups(rows):
    g = {}
    for r in rows:
        g.setdefault(cl(r["id"]), []).append(r)
    return list(g.values())


def acc_ci(rows, pred_key="pred"):
    gs = groups(rows); acc = []
    for _ in range(B):
        s = [r for g in (rnd.choice(gs) for _ in gs) for r in g]
        acc.append(100 * sum(r[pred_key] == r["label"] for r in s) / len(s))
    return [round(pct(acc, .025), 2), round(pct(acc, .975), 2)]


def paired(a, b, ids):
    ra = [a[i] for i in ids]; gidx = {}
    for i in ids:
        gidx.setdefault(cl(i), []).append(i)
    gl = list(gidx.values())
    corr = lambda d, i: int(d[i]["pred"] == d[i]["label"])
    d_cl = [sum(corr(a, i) - corr(b, i) for i in g) for g in gl]
    diff = 100 * sum(d_cl) / len(ids); boots = []
    for _ in range(B):
        s = [i for g in (rnd.choice(gl) for _ in gl) for i in g]
        boots.append(100 * sum(corr(a, i) - corr(b, i) for i in s) / len(s))
    obs = abs(sum(d_cl)); hits = sum(abs(sum(d if rnd.random() < .5 else -d for d in d_cl)) >= obs for _ in range(B))
    return dict(n=len(ids), clusters=len(gl), diff=round(diff, 2), ci95=[round(pct(boots, .025), 2), round(pct(boots, .975), 2)],
                p=round((hits + 1) / (B + 1), 4))


out = {"method": __doc__.strip().split("\n\n")[1], "datasets": {}}
for ds in ("ans", "arastance"):
    res = {m: load(ds, m) for m in ("system", "simple", "nli")}
    if not all(res.values()):
        continue
    v2 = load(ds, "system_v2")          # optional: present once the v2 test has run
    if v2:
        res["system_v2"] = v2
    ids = [i for i in res["system"] if all(res[m].get(i) and res[m][i]["pred"] is not None for m in res)]
    unscored = {m: sum(r["pred"] is None for r in res[m].values()) for m in res}
    primary = [i for i in ids if ds == "ans" or res["system"][i]["orig_label"] != "Unrelated"]
    unrelated = [i for i in ids if ds == "arastance" and res["system"][i]["orig_label"] == "Unrelated"]
    contra = "disagree" if ds == "ans" else "Disagree"
    d = {"items_scored_by_all": len(ids), "unscored": unscored, "primary_items": len(primary), "methods": {}, "paired": {}}
    variants = [("system", "pred", "النظام (مع فحص الاتساق)"), ("system", "pred_prompt", "النظام دون فحص الاتساق"),
                ("simple", "pred", "RAG بسيط"), ("nli", "pred_any_entail", "NLI، القاعدة الأساسية"),
                ("nli", "pred_max_prob", "NLI، القاعدة الثانوية")] + ([("system_v2", "pred", "النظام v2 (قاعدة النقل وحكم ثلاثي)")] if "system_v2" in res else [])
    for m, key, name in variants:
        rows = [dict(res[m][i], pred=res[m][i][key]) for i in primary]
        mt = metrics(rows)
        mt.update(label=name, accuracy_ci95=acc_ci(rows),
                  contradicted_wrongly_verified=sum(r["orig_label"] == contra and r["pred"] == 1 for r in rows),
                  contradicted_total=sum(r["orig_label"] == contra for r in rows),
                  by_orig_label={lab: dict(n=sum(r["orig_label"] == lab for r in rows),
                                           verified=sum(r["orig_label"] == lab and r["pred"] == 1 for r in rows))
                                 for lab in sorted({r["orig_label"] for r in rows})})
        if unrelated:
            ur = [res[m][i][key] for i in unrelated]
            mt["unrelated_wrongly_verified"] = sum(ur); mt["unrelated_total"] = len(ur)
        d["methods"]["%s:%s" % (m, key)] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in mt.items()}
    sysd = {i: res["system"][i] for i in primary}
    if "system_v2" in res:
        d["paired"]["system_v2 vs system"] = paired({i: res["system_v2"][i] for i in primary}, sysd, primary)
        rows2 = [res["system_v2"][i] for i in primary]
        d["v2_three_way"] = {lab: {k: sum(r["orig_label"] == lab and r.get("verdict3") == k for r in rows2)
                                   for k in ("supported", "contradicted", "unconfirmed")}
                             for lab in sorted({r["orig_label"] for r in rows2})}
    for m, key in (("simple", "pred"), ("nli", "pred_any_entail")):
        other = {i: dict(res[m][i], pred=res[m][i][key]) for i in primary}
        d["paired"]["system vs %s:%s" % (m, key)] = paired(sysd, other, primary)
    out["datasets"][ds] = d

json.dump(out, io.open(os.path.join(EXT, "external_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for ds, d in out["datasets"].items():
    print("\n==== %s  primary items %d  unscored %s" % (ds, d["primary_items"], d["unscored"]))
    for k, m in d["methods"].items():
        extra = "  unrelated verified %s/%s" % (m["unrelated_wrongly_verified"], m["unrelated_total"]) if "unrelated_total" in m else ""
        print("  %-28s acc %6.2f %s  P %6.2f  R %6.2f  F1 %6.2f  contradicted verified %d/%d%s" % (
            m["label"], m["accuracy"], m["accuracy_ci95"], m["precision"], m["recall"], m["f1"],
            m["contradicted_wrongly_verified"], m["contradicted_total"], extra))
    for k, p in d["paired"].items():
        print("  %-36s diff %+.2f %s  p=%.4f  (n=%d, clusters=%d)" % (k, p["diff"], p["ci95"], p["p"], p["n"], p["clusters"]))
    if "v2_three_way" in d:
        print("  v2 three-way:", d["v2_three_way"])
