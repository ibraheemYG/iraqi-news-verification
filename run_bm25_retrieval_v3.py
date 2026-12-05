"""
run_bm25_retrieval_v3.py
========================
Adds BM25 (Okapi, k1 = 1.2, b = 0.75, Robertson and Zaragoza 2009) to the
independent retrieval test of run_retrieval_independent_v3.py: same frozen
knowledge base (vectors_sbert_evalfreeze.db, 8,917 posts, title + body), same
1,072 V3 claims as queries, same gold-post lookup, same Arabic normalisation
(vector_store._normalize_ar) and whitespace tokens. BM25 is written out here
so that no new package is needed. Also reports BM25 fused with the Arabic
SBERT score under the deployed per-query min-max 0.5/0.5 rule.

Writes evaluation_results_v3/retrieval_bm25_v3.json
"""
import datetime, io, json, math, os, re, sqlite3, sys, time
import numpy as np
from scipy import sparse

BASE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(BASE, "evaluation_results_v3")
OUT = os.path.join(V3, "retrieval_bm25_v3.json")
assert not os.path.exists(OUT), "will not overwrite " + OUT
sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))
from vector_store import _normalize_ar

K1, BB, KS, MAXLEN = 1.2, 0.75, (1, 5, 8, 20), 512
SBERT = "Omartificial-Intelligence-Space/Arabert-all-nli-triplet-Matryoshka"

db = sqlite3.connect("file:vectors_sbert_evalfreeze.db?mode=ro", uri=True)
kb = db.execute("SELECT url, title, body FROM articles").fetchall()
kb_urls = [r[0] for r in kb]; kb_texts = ["%s %s" % (r[1], r[2]) for r in kb]
pos = {u: i for i, u in enumerate(kb_urls)}
claims = json.load(io.open(os.path.join(BASE, "paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json"), encoding="utf-8"))


def gold_url(p):
    if p["source_url"] in pos:
        return p["source_url"]
    post = p["source_url"].rstrip("/").split("/")[-1]
    hits = [u for u in kb_urls if re.fullmatch(r"https://t\.me/c/\d+/" + re.escape(post), u)]
    return hits[0] if len(hits) == 1 else None


queries = [dict(pair_id=p["pair_id"], side=s, text=p["claim_" + s], gold=gold_url(p)) for p in claims for s in ("supported", "contradicted")]
missing = sum(q["gold"] is None for q in queries)
queries = [q for q in queries if q["gold"] is not None]
gold = np.array([pos[q["gold"]] for q in queries])

tok = lambda t: _normalize_ar(t).split()
docs = [tok(t) for t in kb_texts]
vocab = {}
for d in docs:
    for w in d:
        vocab.setdefault(w, len(vocab))
rows, cols, vals = [], [], []
for i, d in enumerate(docs):
    counts = {}
    for w in d:
        counts[vocab[w]] = counts.get(vocab[w], 0) + 1
    for j, c in counts.items():
        rows.append(i); cols.append(j); vals.append(c)
tf = sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(vocab)), dtype=np.float32)
dl = np.array([len(d) for d in docs], dtype=np.float32); avgdl = dl.mean()
df = np.asarray((tf > 0).sum(axis=0)).ravel()
idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5)).astype(np.float32)
tf = tf.tocoo()
norm = K1 * (1 - BB + BB * dl[tf.row] / avgdl)
w = tf.data * (K1 + 1) / (tf.data + norm) * idf[tf.col]
W = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).T.tocsr()     # vocab x docs

t0 = time.time()
S_bm = np.zeros((len(queries), len(docs)), dtype=np.float32)
for i, q in enumerate(queries):
    ids = sorted({vocab[x] for x in tok(q["text"]) if x in vocab})
    if ids:
        S_bm[i] = np.asarray(W[ids].sum(axis=0)).ravel()

from sentence_transformers import SentenceTransformer
import torch
st = SentenceTransformer(SBERT, device="cuda" if torch.cuda.is_available() else "cpu")
st.max_seq_length = min(st.max_seq_length or MAXLEN, MAXLEN)
kb_sb = st.encode(kb_texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
S_sb = st.encode([q["text"] for q in queries], batch_size=32, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32) @ kb_sb.T


def minmax(S):
    lo = S.min(axis=1, keepdims=True); hi = S.max(axis=1, keepdims=True)
    return (S - lo) / np.maximum(hi - lo, 1e-9)


def ranks(S):
    order = np.argsort(-S, axis=1)
    return np.array([int(np.where(order[i] == gold[i])[0][0]) + 1 for i in range(len(gold))])


def metrics(r, name):
    out = {"retriever": name, "n": int(len(r)), "MRR": round(float((1 / r).mean()), 4)}
    for k in KS:
        out["R@%d" % k] = round(100 * float((r <= k).mean()), 2)
    return out


res = [metrics(ranks(S_bm), "BM25 (k1 1.2, b 0.75)"),
       metrics(ranks(0.5 * minmax(S_sb) + 0.5 * minmax(S_bm)), "minmax 0.5 SBERT + 0.5 BM25")]
json.dump({"created": str(datetime.datetime.now()), "knowledge_base": "vectors_sbert_evalfreeze.db", "kb_articles": len(docs),
           "queries": len(queries), "queries_without_gold": missing, "bm25": {"k1": K1, "b": BB, "tokens": "_normalize_ar + whitespace"},
           "results": res, "runtime_seconds": round(time.time() - t0, 1)},
          io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for m in res:
    print("%-34s R@1 %6.2f  R@5 %6.2f  R@20 %6.2f  MRR %.4f" % (m["retriever"], m["R@1"], m["R@5"], m["R@20"], m["MRR"]))
print("written:", OUT)
