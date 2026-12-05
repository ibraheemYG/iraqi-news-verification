"""
run_rrf_retrieval_v3.py
=======================
Adds reciprocal rank fusion (RRF, Cormack et al. 2009; score = sum over
retrievers of 1 / (k + rank), k = 60 as in that paper) to the independent
retrieval test, as a reviewer-style check of the deployed per-query min-max
score fusion. Everything else is copied from run_retrieval_independent_v3.py
and run_bm25_retrieval_v3.py: the frozen knowledge base
(vectors_sbert_evalfreeze.db, 8,917 posts, read-only), the 1,072 V3 claims as
queries, the gold-post lookup, the TF-IDF settings, BM25 (k1 1.2, b 0.75) and
the Arabic SBERT model with max_length 512. No language model is called.

The deployed fusion, TF-IDF and BM25 are recomputed here and must match the
stored result files exactly; the script stops otherwise.

Writes evaluation_results_v3/retrieval_rrf_v3.json
"""
import datetime, io, json, os, re, sqlite3, sys, time
import numpy as np
from scipy import sparse

BASE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(BASE, "evaluation_results_v3")
OUT = os.path.join(V3, "retrieval_rrf_v3.json")
assert not os.path.exists(OUT), "will not overwrite " + OUT
sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
from vector_store import _normalize_ar

SBERT = "Omartificial-Intelligence-Space/Arabert-all-nli-triplet-Matryoshka"
MAXLEN, BATCH, KS, K1, BB, RRF_K = 512, 32, (1, 5, 8, 20), 1.2, 0.75, 60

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
queries = [q for q in queries if q["gold"] is not None]
gold = np.array([pos[q["gold"]] for q in queries])
qt = [q["text"] for q in queries]
t0 = time.time()

# TF-IDF, as in run_retrieval_independent_v3.py
vec = TfidfVectorizer(max_features=50000, sublinear_tf=True)
kb_tf = normalize(vec.fit_transform(kb_texts), norm="l2")
S_tf = np.asarray((normalize(vec.transform(qt), norm="l2") @ kb_tf.T).todense()).astype(np.float32)

# BM25, as in run_bm25_retrieval_v3.py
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
nrm = K1 * (1 - BB + BB * dl[tf.row] / avgdl)
W = sparse.csr_matrix((tf.data * (K1 + 1) / (tf.data + nrm) * idf[tf.col], (tf.row, tf.col)), shape=tf.shape).T.tocsr()
S_bm = np.zeros((len(queries), len(docs)), dtype=np.float32)
for i, q in enumerate(qt):
    ids = sorted({vocab[x] for x in tok(q) if x in vocab})
    if ids:
        S_bm[i] = np.asarray(W[ids].sum(axis=0)).ravel()

# Arabic SBERT
st = SentenceTransformer(SBERT, device="cuda" if torch.cuda.is_available() else "cpu")
st.max_seq_length = min(st.max_seq_length or MAXLEN, MAXLEN)
kb_sb = st.encode(kb_texts, batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
S_sb = st.encode(qt, batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32) @ kb_sb.T


def minmax(S):
    lo = S.min(axis=1, keepdims=True); hi = S.max(axis=1, keepdims=True)
    return (S - lo) / np.maximum(hi - lo, 1e-9)


def rank_matrix(S):
    """rank of every document for every query (1 = best), ties broken by index as np.argsort does"""
    order = np.argsort(-S, axis=1, kind="quicksort")
    R = np.empty_like(order)
    rr = np.arange(1, S.shape[1] + 1)
    for i in range(S.shape[0]):
        R[i, order[i]] = rr
    return R


def ranks(S):
    order = np.argsort(-S, axis=1)
    return np.array([int(np.where(order[i] == gold[i])[0][0]) + 1 for i in range(len(gold))])


def metrics(r, name):
    out = {"retriever": name, "n": int(len(r)), "MRR": round(float((1 / r).mean()), 4)}
    for k in KS:
        out["R@%d" % k] = round(100 * float((r <= k).mean()), 2)
    return out


R_sb, R_tf, R_bm = rank_matrix(S_sb), rank_matrix(S_tf), rank_matrix(S_bm)
res = [metrics(ranks(S_tf), "TF-IDF"), metrics(ranks(S_bm), "BM25 (k1 1.2, b 0.75)"), metrics(ranks(S_sb), "Arabic SBERT"),
       metrics(ranks(0.5 * minmax(S_sb) + 0.5 * minmax(S_tf)), "minmax 0.5 SBERT + 0.5 TF-IDF (deployed)"),
       metrics(ranks(0.5 * minmax(S_sb) + 0.5 * minmax(S_bm)), "minmax 0.5 SBERT + 0.5 BM25"),
       metrics(ranks(1.0 / (RRF_K + R_sb) + 1.0 / (RRF_K + R_tf)), "RRF k=60, SBERT + TF-IDF"),
       metrics(ranks(1.0 / (RRF_K + R_sb) + 1.0 / (RRF_K + R_bm)), "RRF k=60, SBERT + BM25")]

# the recomputed rows must equal the stored ones
old = {m["retriever"]: m for m in json.load(io.open(os.path.join(V3, "retrieval_independent_v3.json"), encoding="utf-8"))["results"]["all"]}
old.update({m["retriever"]: m for m in json.load(io.open(os.path.join(V3, "retrieval_bm25_v3.json"), encoding="utf-8"))["results"]})
for name, ref in (("TF-IDF", "TF-IDF"), ("Arabic SBERT", "Arabic SBERT"), ("BM25 (k1 1.2, b 0.75)", "BM25 (k1 1.2, b 0.75)"),
                  ("minmax 0.5 SBERT + 0.5 TF-IDF (deployed)", "minmax 0.5 SBERT + 0.5 TF-IDF (deployed)"),
                  ("minmax 0.5 SBERT + 0.5 BM25", "minmax 0.5 SBERT + 0.5 BM25")):
    new = next(m for m in res if m["retriever"] == name)
    for k in ("R@1", "R@5", "R@20"):
        assert abs(new[k] - old[ref][k]) < 0.01, ("does not reproduce the stored result", name, k, new[k], old[ref][k])

json.dump({"created": str(datetime.datetime.now()), "knowledge_base": "vectors_sbert_evalfreeze.db", "kb_articles": len(docs),
           "queries": len(queries), "rrf_k": RRF_K, "reproduced": "TF-IDF, BM25, SBERT and both min-max fusions match the stored files",
           "results": res, "runtime_seconds": round(time.time() - t0, 1)},
          io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for m in res:
    print("%-44s R@1 %6.2f  R@5 %6.2f  R@20 %6.2f  MRR %.4f" % (m["retriever"], m["R@1"], m["R@5"], m["R@20"], m["MRR"]))
print("written:", OUT)
