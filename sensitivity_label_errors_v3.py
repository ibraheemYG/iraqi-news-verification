"""
sensitivity_label_errors_v3.py
==============================
Sensitivity of the main V3 result to the 8 pairs whose 'supported' claim the
author confirmed as mislabelled (date_review_8_decisions.json).

Two views, both computed from saved predictions (no API call):
  excluded   the 8 pairs dropped (16 claims);
  relabelled the 8 'supported' claims counted as not supported.
These pairs were found by reading the system's own errors, so the correction
can only move the score up: it is reported as a sensitivity check, never as
the headline figure. Pair-level bootstrap, 10,000 resamples, seed 2026.

Writes evaluation_results_v3/sensitivity_label_errors_v3.json
"""
import io, json, math, os, random

BASE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(BASE, "evaluation_results_v3")
bad = set(json.load(io.open(os.path.join(V3, "date_review_8_decisions.json"), encoding="utf-8"))["pair_ids"])
rows = json.load(io.open(os.path.join(V3, "eval_v3_full.json"), encoding="utf-8"))["per_item"]
rnd = random.Random(2026)


def metr(rs):
    TP = sum(r["label"] == 1 and r["pred"] == 1 for r in rs); TN = sum(r["label"] == 0 and r["pred"] == 0 for r in rs)
    FP = sum(r["label"] == 0 and r["pred"] == 1 for r in rs); FN = sum(r["label"] == 1 and r["pred"] == 0 for r in rs)
    P = TP / (TP + FP); R = TP / (TP + FN)
    return dict(n=len(rs), TP=TP, TN=TN, FP=FP, FN=FN, accuracy=round(100 * (TP + TN) / len(rs), 2),
                precision=round(100 * P, 2), recall=round(100 * R, 2), f1=round(200 * P * R / (P + R), 2))


def ci(rs):
    g = {}
    for r in rs:
        g.setdefault(r["pair_id"], []).append(r)
    gl = list(g.values()); acc = []
    for _ in range(10000):
        s = [r for x in (rnd.choice(gl) for _ in gl) for r in x]
        acc.append(100 * sum(r["pred"] == r["label"] for r in s) / len(s))
    acc.sort(); return [round(acc[249], 2), round(acc[9749], 2)]


views = {"as_published": rows,
         "excluded": [r for r in rows if r["pair_id"] not in bad],
         "relabelled": [dict(r, label=0) if r["pair_id"] in bad and r["side"] == "supported" else r for r in rows]}
out = {"note": __doc__.strip().split("\n\n")[1], "pairs": sorted(bad), "views": {}}
for k, v in views.items():
    m = metr(v); m["accuracy_ci95"] = ci(v); out["views"][k] = m
    print("%-13s n=%d acc %.2f %s  P %.2f  R %.2f  F1 %.2f  FN %d" % (k, m["n"], m["accuracy"], m["accuracy_ci95"], m["precision"], m["recall"], m["f1"], m["FN"]))
json.dump(out, io.open(os.path.join(V3, "sensitivity_label_errors_v3.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
