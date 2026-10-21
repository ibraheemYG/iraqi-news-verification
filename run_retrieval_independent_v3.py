"""
run_retrieval_independent_v3.py
===============================
Independent retrieval test. The fusion weights (0.5 SBERT + 0.5 TF-IDF, per-
query min-max) were chosen on ~50 development queries in August 2026. Here the
same retrievers are scored, with the weights left exactly as chosen, on
queries that played no part in that choice: the 1,072 claims of Mendeley
Data V3, each of which knows its source post.

Knowledge base: the frozen evaluation base (vectors_sbert_evalfreeze.db,
8,917 articles), read-only. Same model names, TF-IDF settings and
max_length=512 as run_sbert_retrieval_eval.py.

Also reported: where the source post sits in the passages the running system
actually handed to its language model (evaluation_results_v3/evidence_v3.json).

Caveat recorded in the output: V3 claims were written from their source posts,
so their wording is close to the source (like the "original" level of the
development study), not a deep paraphrase.

Writes evaluation_results_v3/retrieval_independent_v3.json
"""
import datetime, io, json, os, re, sqlite3, sys, time
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(BASE, "evaluation_results_v3")
OUT = os.path.join(V3, "retrieval_independent_v3.json")
sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
from vector_store import _normalize_ar

SBERT = "Omartificial-Intelligence-Space/Arabert-all-nli-triplet-Matryoshka"
ARABERT = "asafaya/bert-base-arabic"
MAXLEN, BATCH, KS = 512, 32, (1, 5, 8, 20)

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


queries = []
for p in claims:
    g = gold_url(p)
    for side in ("supported", "contradicted"):
        queries.append(dict(pair_id=p["pair_id"], side=side, text=p["claim_" + side], gold=g))
missing = sum(q["gold"] is None for q in queries)
queries = [q for q in queries if q["gold"] is not None]
gold = np.array([pos[q["gold"]] for q in queries])
print("queries %d (no gold %d)  KB %d" % (len(queries), missing, len(kb_texts)))

dev = "cuda" if torch.cuda.is_available() else "cpu"
vec = TfidfVectorizer(max_features=50000, sublinear_tf=True)
kb_tf = normalize(vec.fit_transform(kb_texts), norm="l2")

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
            v = ((o.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)).cpu().numpy().astype(np.float32)
        out.append(v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12))
    return np.vstack(out)


st = SentenceTransformer(SBERT, device=dev)
st.max_seq_length = min(st.max_seq_length or MAXLEN, MAXLEN)
t0 = time.time()
kb_sb = st.encode(kb_texts, batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
kb_ab = embed_arabert(kb_texts)
q = [x["text"] for x in queries]
S_tf = np.asarray((normalize(vec.transform(q), norm="l2") @ kb_tf.T).todense()).astype(np.float32)
S_sb = st.encode(q, batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32) @ kb_sb.T
S_ab = embed_arabert(q) @ kb_ab.T

tokset = lambda t: set(_normalize_ar(t).split())
kb_sets = [tokset(t) for t in kb_texts]
S_jac = np.zeros_like(S_ab)
for i, t in enumerate(q):
    a = tokset(t)
    S_jac[i] = [len(a & b) / max(len(a | b), 1) for b in kb_sets]


def minmax(S):
    lo = S.min(axis=1, keepdims=True); hi = S.max(axis=1, keepdims=True)
    return (S - lo) / np.maximum(hi - lo, 1e-9)


def ranks(S):
    order = np.argsort(-S, axis=1)
    return np.array([int(np.where(order[i] == gold[i])[0][0]) + 1 for i in range(len(gold))])


def metrics(r, name, idx=None):
    r = r if idx is None else r[idx]
    out = {"retriever": name, "n": int(len(r)), "MRR": round(float((1 / r).mean()), 4), "median_rank": int(np.median(r))}
    for k in KS:
        out["R@%d" % k] = round(100 * float((r <= k).mean()), 2)
    return out


R = {"TF-IDF": ranks(S_tf), "AraBERT raw": ranks(S_ab), "Arabic SBERT": ranks(S_sb),
     "old hybrid 0.8 AraBERT + 0.2 Jaccard (raw sum)": ranks(0.8 * S_ab + 0.2 * S_jac),
     "minmax 0.5 SBERT + 0.5 TF-IDF (deployed)": ranks(0.5 * minmax(S_sb) + 0.5 * minmax(S_tf)),
     "minmax 0.3 SBERT + 0.7 TF-IDF (alternative considered)": ranks(0.3 * minmax(S_sb) + 0.7 * minmax(S_tf))}
sup = np.array([x["side"] == "supported" for x in queries])
results = {side: [metrics(r, n, idx) for n, r in R.items()]
           for side, idx in (("all", None), ("supported", sup), ("contradicted", ~sup))}

# where the source post sits among the passages the system actually used
ev = {(r["pair_id"], r["side"]): r for r in json.load(io.open(os.path.join(V3, "evidence_v3.json"), encoding="utf-8"))["claims"]}
in_ctx, pos_in_ctx = 0, []
for x in queries:
    urls = [c["url"] for c in ev[(x["pair_id"], x["side"])]["contexts"]]
    if x["gold"] in urls:
        in_ctx += 1; pos_in_ctx.append(urls.index(x["gold"]) + 1)
system = {"source_in_passages": in_ctx, "of": len(queries), "pct": round(100 * in_ctx / len(queries), 2),
          "source_first": sum(p == 1 for p in pos_in_ctx),
          "note": "passages given to the model by the deployed pipeline; their order is the pipeline's, after re-ranking"}

json.dump({"created": str(datetime.datetime.now()), "knowledge_base": "vectors_sbert_evalfreeze.db", "kb_articles": len(kb_texts),
           "queries": len(queries), "queries_without_gold": missing, "weights": "unchanged from the development study",
           "caveat": "V3 claims are written from their source posts; wording is close to the source",
           "results": results, "system_passages": system, "runtime_seconds": round(time.time() - t0, 1)},
          io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for side, lst in results.items():
    print("\n==", side)
    for m in lst:
        print("%-56s R@1 %6.2f  R@5 %6.2f  R@20 %6.2f  MRR %.4f" % (m["retriever"], m["R@1"], m["R@5"], m["R@20"], m["MRR"]))
print("\nsystem passages:", system)
print("written:", OUT)
