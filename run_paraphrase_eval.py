"""
run_paraphrase_eval.py
======================
Measures how each retriever holds up as lexical overlap with the source is
removed while meaning is preserved.

Three query sets, same 50 gold articles:
  original -> the reviewed true claim (shares the source's distinctive nouns)
  light    -> fully reworded, proper nouns kept
  deep     -> nothing reused, entities referred to descriptively

If TF-IDF's 96% R@1 on `original` comes from genuine retrieval it should
survive rewording; if it comes from token overlap it will fall away as overlap
drops, and the semantic retriever should degrade more slowly. That comparison
is the whole point of the experiment, so both are reported at every level.
"""
import json, os, sys, time, datetime
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))

import sqlite3, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from transformers import AutoTokenizer, AutoModel
from vector_store import _normalize_ar, _token_set

PARA    = os.path.join("..", "claim_set", "paraphrase_set.json")
OUT_DIR = os.path.join("..", "evaluation_results_claims")
MODEL, MAXLEN, BATCH = "asafaya/bert-base-arabic", 512, 32
KS = (1, 5, 10, 20)

data = json.load(open(PARA, encoding="utf-8"))
conn = sqlite3.connect("vectors.db"); cur = conn.cursor()
cur.execute("SELECT url, title, body FROM articles")
kb = cur.fetchall(); conn.close()
kb_urls = [r[0] for r in kb]; kb_texts = [f"{r[1]} {r[2]}" for r in kb]
pos = {u: i for i, u in enumerate(kb_urls)}

data = [d for d in data if d["gold"] in pos]
gold = np.array([pos[d["gold"]] for d in data])
print(f"queries: {len(data)}   KB: {len(kb_texts)}")
print(f"mean overlap  light={np.mean([d['overlap_light'] for d in data]):.3f}  "
      f"deep={np.mean([d['overlap_deep'] for d in data]):.3f}")

vec = TfidfVectorizer(max_features=50000, sublinear_tf=True)
kb_m = normalize(vec.fit_transform(kb_texts), norm="l2")

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
mdl = AutoModel.from_pretrained(MODEL).to(dev).eval()

def embed(texts, tag=""):
    out = []
    for i in range(0, len(texts), BATCH):
        b = [_normalize_ar(t) for t in texts[i:i + BATCH]]
        enc = tok(b, max_length=MAXLEN, truncation=True, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = mdl(**enc)
            m = enc["attention_mask"].unsqueeze(-1).expand(o.last_hidden_state.size()).float()
            v = (o.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)
            v = v.cpu().numpy().astype(np.float32)
        out.append(v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12))
        if tag and (i // BATCH) % 40 == 0:
            print(f"   {tag} {i}/{len(texts)}", flush=True)
    return np.vstack(out)

print("embedding KB ...")
kb_e = embed(kb_texts, "kb")
kb_tok = [_token_set(t) for t in kb_texts]

def minmax(S):
    lo = S.min(axis=1, keepdims=True); hi = S.max(axis=1, keepdims=True)
    return (S - lo) / np.maximum(hi - lo, 1e-9)

def metrics(S, name):
    order = np.argsort(-S, axis=1)
    r = np.array([int(np.where(order[i] == gold[i])[0][0]) + 1 for i in range(len(gold))])
    out = {"retriever": name, "MRR": round(float((1 / r).mean()), 4),
           "median_rank": int(np.median(r))}
    for k in KS:
        out[f"R@{k}"] = round(100 * float((r <= k).mean()), 2)
    return out

results = {}
t0 = time.time()
for level in ("original", "light", "deep"):
    key = {"original": "original", "light": "light", "deep": "deep"}[level]
    queries = [d[key] for d in data]
    S_tf = np.asarray((normalize(vec.transform(queries), norm="l2") @ kb_m.T).todense()).astype(np.float32)
    S_cos = (embed(queries) @ kb_e.T).astype(np.float32)
    q_tok = [_token_set(q) for q in queries]
    S_jac = np.zeros_like(S_cos)
    for i, qi in enumerate(q_tok):
        if qi:
            for j, dj in enumerate(kb_tok):
                u = qi | dj
                if u:
                    S_jac[i, j] = len(qi & dj) / len(u)

    lvl = [
        metrics(S_tf, "TF-IDF"),
        metrics(S_cos, "AraBERT cosine"),
        metrics(0.8 * S_cos + 0.2 * S_jac, "hybrid 0.8cos+0.2jac (current)"),
        metrics(0.5 * minmax(S_cos) + 0.5 * minmax(S_tf), "minmax 0.5cos+0.5tfidf"),
        metrics(0.2 * minmax(S_cos) + 0.8 * minmax(S_tf), "minmax 0.2cos+0.8tfidf"),
    ]
    results[level] = lvl
    print(f"\n=== {level.upper()} ===")
    print(f"{'retriever':<34}{'R@1':>7}{'R@5':>7}{'R@20':>7}{'MRR':>9}")
    for m in lvl:
        print(f"{m['retriever']:<34}{m['R@1']:>7}{m['R@5']:>7}{m['R@20']:>7}{m['MRR']:>9}")

out = {"metadata": {"date": str(datetime.datetime.now()), "queries": len(data),
                    "kb_articles": len(kb_texts),
                    "mean_overlap_light": round(float(np.mean([d['overlap_light'] for d in data])), 3),
                    "mean_overlap_deep": round(float(np.mean([d['overlap_deep'] for d in data])), 3),
                    "runtime_seconds": round(time.time() - t0, 1)},
       "results": results}
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR, "paraphrase_eval_results.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(f"\nsaved -> {os.path.join(OUT_DIR, 'paraphrase_eval_results.json')}")
print(f"total {time.time()-t0:.1f}s")
