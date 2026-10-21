"""
run_sbert_retrieval_eval.py
===========================
Fills the missing cell: a properly trained Arabic sentence-embedding model
evaluated on RETRIEVAL, across the three paraphrase levels.

Earlier the fine-tuned Arabic SBERT model was tested only on the binary
classification task, where max-similarity cannot separate a true claim from a
one-word-altered version of itself, so that test could not show whether the
model retrieves well. Retrieval ranking is a different question and is exactly
where a model trained for semantic similarity should earn its place --
especially on the `deep` set, where the wording no longer overlaps the source.

Compared at every level: TF-IDF, raw AraBERT (mean-pooled, no STS training),
Arabic SBERT, and fusions of SBERT with TF-IDF.
"""
import json, os, sys, time, datetime
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))

import sqlite3, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
from vector_store import _normalize_ar

PARA    = os.path.join("..", "claim_set", "paraphrase_set.json")
OUT_DIR = os.path.join("..", "evaluation_results_claims")
SBERT   = "Omartificial-Intelligence-Space/Arabert-all-nli-triplet-Matryoshka"
ARABERT = "asafaya/bert-base-arabic"
MAXLEN, BATCH = 512, 32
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

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)

# ── TF-IDF ──
vec = TfidfVectorizer(max_features=50000, sublinear_tf=True)
kb_tf = normalize(vec.fit_transform(kb_texts), norm="l2")

# ── raw AraBERT (project recipe) ──
print("embedding KB with raw AraBERT ...")
tok = AutoTokenizer.from_pretrained(ARABERT)
mdl = AutoModel.from_pretrained(ARABERT).to(dev).eval()

def embed_arabert(texts):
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
    return np.vstack(out)

kb_ab = embed_arabert(kb_texts)

# ── Arabic SBERT ──
print(f"embedding KB with {SBERT} ...")
st = SentenceTransformer(SBERT, device=dev)
kb_sb = st.encode(kb_texts, batch_size=BATCH, normalize_embeddings=True,
                  convert_to_numpy=True, show_progress_bar=True).astype(np.float32)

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

results, t0 = {}, time.time()
for level in ("original", "light", "deep"):
    q = [d[level] for d in data]
    S_tf = np.asarray((normalize(vec.transform(q), norm="l2") @ kb_tf.T).todense()).astype(np.float32)
    S_ab = (embed_arabert(q) @ kb_ab.T).astype(np.float32)
    S_sb = (st.encode(q, batch_size=BATCH, normalize_embeddings=True,
                      convert_to_numpy=True).astype(np.float32) @ kb_sb.T)
    lvl = [
        metrics(S_tf, "TF-IDF"),
        metrics(S_ab, "AraBERT raw"),
        metrics(S_sb, "Arabic SBERT"),
        metrics(0.5 * minmax(S_sb) + 0.5 * minmax(S_tf), "minmax 0.5 SBERT + 0.5 TF-IDF"),
        metrics(0.3 * minmax(S_sb) + 0.7 * minmax(S_tf), "minmax 0.3 SBERT + 0.7 TF-IDF"),
    ]
    results[level] = lvl
    ov = ("-" if level == "original"
          else round(float(np.mean([d[f"overlap_{level}"] for d in data])), 3))
    print(f"\n=== {level.upper()}  (mean lexical overlap: {ov}) ===")
    print(f"{'retriever':<32}{'R@1':>8}{'R@5':>8}{'R@20':>8}{'MRR':>9}")
    for m in lvl:
        print(f"{m['retriever']:<32}{m['R@1']:>8}{m['R@5']:>8}{m['R@20']:>8}{m['MRR']:>9}")

out = {"metadata": {"date": str(datetime.datetime.now()), "queries": len(data),
                    "kb_articles": len(kb_texts), "sbert_model": SBERT,
                    "arabert_model": ARABERT,
                    "runtime_seconds": round(time.time() - t0, 1)},
       "results": results}
with open(os.path.join(OUT_DIR, "sbert_retrieval_results.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(f"\nsaved -> {os.path.join(OUT_DIR, 'sbert_retrieval_results.json')}")
print(f"total {time.time()-t0:.1f}s")
