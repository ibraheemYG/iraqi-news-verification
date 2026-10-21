"""
analyze_rejection_reasons_v3.py
===============================
Does the system reject a contradicted claim because it saw a contradiction,
or only because it found nothing to confirm it?

The verification prompt allows two final labels only (موثوق / غير مؤكد), so
the final label cannot tell the two apart. This reads the model's own
explanation (stored answers of the rerun, ablation_capture.json) and sorts
each "غير مؤكد" answer by the wording it uses:

  conflict  names a difference or contradiction with the source;
  absent    says the source does not mention the claim or a detail of it;
  both      uses both kinds of wording;
  neither   uses neither.

The patterns are fixed below. This is a wording heuristic, not a human
judgement: it shows the size of the question, not a final answer.

Writes evaluation_results_v3/rejection_reasons_v3.json
"""
import collections, io, json, os, re

BASE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(BASE, "evaluation_results_v3")
CON = re.compile(r"اختلاف(ا)? جوهري|يختلف|مختلف|تعارض|يتعارض|يناقض|تناقض|بدلاً من|بدلا من|وليس")
ABS = re.compile(r"لا (ي|ت)ذكر|لا يوجد (أي )?مصدر|لم (ي|ت)ذكر|غير مذكور|لا تتضمن|لا يتضمن|غائب")
FINAL = re.compile(r"الحكم النهائي\s*[:：]\s*\**\s*([^\n*.،]+)")

cap = json.load(io.open(os.path.join(V3, "ablation_capture.json"), encoding="utf-8"))["answers"]
final_labels, reasons = collections.Counter(), collections.Counter()
for key, v in cap.items():
    side = key.split("|")[1]
    text = v.get("verdict") or ""
    m = FINAL.findall(text)
    lab = m[-1].strip() if m else "none"
    final_labels[(side, lab)] += 1
    if lab != "غير مؤكد":
        continue
    con, ab = bool(CON.search(text)), bool(ABS.search(text))
    kind = "both" if con and ab else "conflict" if con else "absent" if ab else "neither"
    reasons[(side, kind)] += 1

out = {"note": __doc__.strip().split("\n\n")[1],
       "final_label_by_side": [dict(side=s, label=l, n=n) for (s, l), n in sorted(final_labels.items())],
       "unconfirmed_reason_by_side": [dict(side=s, reason=r, n=n) for (s, r), n in sorted(reasons.items())]}
json.dump(out, io.open(os.path.join(V3, "rejection_reasons_v3.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for r in out["final_label_by_side"]:
    print("final", r)
for r in out["unconfirmed_reason_by_side"]:
    print("reason", r)
