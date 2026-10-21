"""
analyze_arastance_errors.py
===========================
Where is the evidence in the AraStance pairs the system got wrong?

For every error of the system on the primary AraStance test pairs
(agree pairs it did not verify; disagree and discuss pairs it verified),
the full article is split into overlapping windows at sentence boundaries
(~400 characters, the size of the system's own evidence cut), and the NLI
model (mDeBERTa-v3 XNLI, as in run_nli_baseline_v3.py) scores the claim
against the part the system saw (title + first 400 characters) and against
every window.

Preliminary cause, from fixed thresholds (0.5 on the label probability):
  beyond_cut        the part the system saw shows no entailment, but a later
                    window does (agree errors) -- evidence cut off;
  visible_missed    the part the system saw already entails the claim
                    (agree errors) -- the evidence was there;
  no_clear_evidence no window entails the claim (agree errors) -- the label
                    or the claim may admit another reading;
  for disagree/discuss errors the same split is made on contradiction /
  entailment so the reader can see what the model was shown.

This is a machine pre-sort to guide reading, not a verdict. The file also
holds the text needed to check each case by hand.

Writes evaluation_results_v3/external/arastance_error_review.json
"""
import io, json, os, re
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(BASE, "evaluation_results_v3", "external")
NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
CUT, WIN, TH = 400, 400, 0.5

lines = [json.loads(l) for l in io.open(os.path.join(BASE, "external_data", "arastance", "test.jsonl"), encoding="utf-8") if l.strip()]
sysr = {r["id"]: r for r in json.load(io.open(os.path.join(EXT, "arastance_system.json"), encoding="utf-8"))["per_item"]}

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSequenceClassification.from_pretrained(NAME).to(dev).eval()
lab = {v.lower(): int(k) for k, v in model.config.id2label.items()}
E, C = lab["entailment"], lab["contradiction"]


def probs(premises, claim):
    out = []
    for i in range(0, len(premises), 16):
        b = premises[i:i + 16]
        x = tok(b, [claim] * len(b), return_tensors="pt", padding=True, truncation="only_first", max_length=512).to(dev)
        with torch.no_grad():
            out += model(**x).logits.softmax(-1).cpu().tolist()
    return out


def windows(text):
    sents = [s for s in re.split(r"(?<=[.!؟?\n])\s+", text) if s.strip()]
    wins, cur, start, pos = [], "", 0, 0
    for s in sents:
        if cur and len(cur) + len(s) > WIN:
            wins.append((start, cur)); start, cur = pos, ""
        if not cur:
            start = pos
        cur = (cur + " " + s).strip(); pos += len(s) + 1
    if cur:
        wins.append((start, cur))
    return wins


review = []
for rid, r in sysr.items():
    st = r["orig_label"]
    err = (st == "Agree" and r["pred"] == 0) or (st in ("Disagree", "Discuss") and r["pred"] == 1)
    if not err:
        continue
    _, i, j = rid.split("-"); d = lines[int(i)]; j = int(j)
    title, body = d["article_title"][j] or "", d["article"][j] or ""
    seen = "%s %s" % (title, body[:CUT])
    p_seen = probs([seen], d["claim"])[0]
    wins = windows(body)
    p_w = probs([w for _, w in wins], d["claim"]) if wins else []
    best_e = max(range(len(p_w)), key=lambda k: p_w[k][E]) if p_w else None
    best_c = max(range(len(p_w)), key=lambda k: p_w[k][C]) if p_w else None
    later_e = [k for k in range(len(p_w)) if wins[k][0] >= CUT and p_w[k][E] >= TH]
    if st == "Agree":
        cause = ("visible_missed" if p_seen[E] >= TH else "beyond_cut" if later_e else "no_clear_evidence")
    else:
        cause = "verified_against_" + st.lower()
    review.append(dict(id=rid, stance=st, cause_presort=cause, claim=d["claim"], article_title=title,
                       article_chars=len(body), seen_entail=round(p_seen[E], 3), seen_contra=round(p_seen[C], 3),
                       best_entail=round(p_w[best_e][E], 3) if p_w else None,
                       best_entail_at_char=wins[best_e][0] if p_w else None,
                       best_entail_window=wins[best_e][1][:500] if p_w else None,
                       best_contra=round(p_w[best_c][C], 3) if p_w else None,
                       seen_text=seen[:600], system_answer=r.get("answer")))

summary = {}
for x in review:
    summary.setdefault(x["stance"], {}).setdefault(x["cause_presort"], 0)
    summary[x["stance"]][x["cause_presort"]] += 1
json.dump({"note": __doc__.strip().split("\n\n")[1], "summary": summary, "cases": review},
          io.open(os.path.join(EXT, "arastance_error_review.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))
ag = [x for x in review if x["stance"] == "Agree"]
print("agree errors: article length median %d chars" % sorted(x["article_chars"] for x in ag)[len(ag) // 2])
