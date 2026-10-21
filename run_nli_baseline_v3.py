"""
run_nli_baseline_v3.py
======================
Off-the-shelf NLI baseline on the 1,072 claims of Mendeley Data V3.

Model: MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7, a
multilingual NLI classifier (entailment / neutral / contradiction) whose
training data include Arabic. Used as published: no fine-tuning, no threshold
fitted on these claims.

Two evidence settings:
  system_evidence  the passages the system itself hands to its language model
                   (evaluation_results_v3/evidence_v3.json), each read as the
                   model reads it: title + first 400 characters of the body;
  oracle_source    the claim's own source post from the frozen knowledge base,
                   an upper bound that removes retrieval errors.

Decision rules, fixed before any result was seen:
  any_entail (primary)  supported if the model's top label is entailment for
                        at least one passage;
  max_prob (secondary)  supported if the highest entailment probability over
                        the passages exceeds the highest contradiction
                        probability.

Inputs are truncated to max_length=512, premise first.
Writes evaluation_results_v3/nli_baseline_v3.json
"""
import datetime, io, json, os, sqlite3, sys
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(BASE, "evaluation_results_v3")
OUT = os.path.join(V3, "nli_baseline_v3.json")
NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
MAX_LEN, BATCH = 512, 16

ev = json.load(io.open(os.path.join(V3, "evidence_v3.json"), encoding="utf-8"))["claims"]
claims = {p["pair_id"]: p for p in json.load(io.open(os.path.join(
    BASE, "paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json"), encoding="utf-8"))}

# source posts stored under the channel's numeric address (t.me/c/<id>/<post>)
db = sqlite3.connect("file:%s?mode=ro" % os.path.join(BASE, "rag", "vectors_sbert_evalfreeze.db"), uri=True)


def source_post(p):
    row = db.execute("SELECT url, title, body FROM articles WHERE url = ?", (p["source_url"],)).fetchone()
    if row:
        return row, "url"
    post = p["source_url"].rstrip("/").split("/")[-1]
    rows = db.execute("SELECT url, title, body FROM articles WHERE url LIKE ?", ("https://t.me/c/%/" + post,)).fetchall()
    return (rows[0], "numeric_channel_url") if len(rows) == 1 else (None, "not found")


dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSequenceClassification.from_pretrained(NAME).to(dev).eval()
lab = {v.lower(): int(k) for k, v in model.config.id2label.items()}
E, N, C = lab["entailment"], lab["neutral"], lab["contradiction"]


def probs(pairs):
    out = []
    for i in range(0, len(pairs), BATCH):
        prem, hyp = zip(*pairs[i:i + BATCH])
        x = tok(list(prem), list(hyp), return_tensors="pt", padding=True, truncation="only_first", max_length=MAX_LEN).to(dev)
        with torch.no_grad():
            out += model(**x).logits.softmax(-1).cpu().tolist()
    return out


def decide(ps):
    if not ps:
        return 0, 0
    any_entail = int(any(max(range(3), key=lambda j: p[j]) == E for p in ps))
    max_prob = int(max(p[E] for p in ps) > max(p[C] for p in ps))
    return any_entail, max_prob


rows, src_how = [], {}
for k, r in enumerate(ev, 1):
    p = claims[r["pair_id"]]
    passages = ["%s %s" % (c.get("title") or "", (c.get("body") or "")[:400]) for c in r["contexts"]]
    ps_sys = probs([(t, r["claim"]) for t in passages])
    src, how = source_post(p)
    src_how[r["pair_id"]] = how
    ps_src = probs([("%s %s" % (src[1] or "", src[2] or ""), r["claim"])]) if src else []
    a1, a2 = decide(ps_sys); o1, o2 = decide(ps_src)
    rows.append(dict(pair_id=r["pair_id"], side=r["side"], label=r["label"], verified_type=r["verified_type"],
                     passages=len(passages), sys_any_entail=a1, sys_max_prob=a2,
                     oracle_any_entail=o1 if src else None, oracle_max_prob=o2 if src else None,
                     oracle_probs=[round(v, 4) for v in ps_src[0]] if ps_src else None))
    if k % 100 == 0:
        print("  %d/%d" % (k, len(ev)), flush=True)


def acc(key):
    ok = [x for x in rows if x[key] is not None]
    return round(100 * sum(x[key] == x["label"] for x in ok) / len(ok), 2), len(ok)


summary = {k: acc(k) for k in ("sys_any_entail", "sys_max_prob", "oracle_any_entail", "oracle_max_prob")}
json.dump({"created": str(datetime.datetime.now()), "model": NAME, "max_length": MAX_LEN, "device": dev,
           "labels": model.config.id2label, "source_lookup": {h: sum(v == h for v in src_how.values()) for h in set(src_how.values())},
           "accuracy_and_n": summary, "per_item": rows},
          io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in summary.items():
    print("%-20s accuracy %.2f%%  (n=%d)" % (k, v[0], v[1]))
print("written:", OUT)
