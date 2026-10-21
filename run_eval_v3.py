"""
run_eval_v3.py
==============
Runs the published claim set (Mendeley Data V3, 536 pairs = 1,072 claims)
through the production verification pipeline.

Fixed so that the result can be attributed and replayed:

  * one model only. The pipeline normally falls back to other Groq models when
    one fails, which would mix verdicts from different models in one table;
    here a rate-limited call waits and retries the same model instead;
  * the knowledge base frozen at collection time (vectors_sbert_evalfreeze.db),
    which contains all 536 source posts, and the clock pinned to the same
    instant, because freshness weighting ages articles against "now";
  * a throwaway memory database, so a cached verdict for one claim can never
    be served to its pair;
  * self-verification off, as in the earlier runs.

Every call records its token usage, latency and Groq's remaining rate-limit
budget, so a pilot run can price and time the full run before it starts.

    python run_eval_v3.py --pilot 10      # 10 pairs, stratified by reviewed type
    python run_eval_v3.py                 # all 536 pairs, resumable
"""
import argparse, collections, datetime, io, json, os, random, sys, time

BASE = os.path.dirname(os.path.abspath(__file__))
CLAIMS = os.path.join(BASE, "paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json")
OUT_DIR = os.path.join(BASE, "evaluation_results_v3")
CAPTURED = os.path.join(BASE, "evaluation_results_dataset_v1", "captured.json")

ap = argparse.ArgumentParser()
ap.add_argument("--pilot", type=int, default=0, help="number of pairs; 0 runs all")
ap.add_argument("--model", default="openai/gpt-oss-120b")
args = ap.parse_args()

os.makedirs(OUT_DIR, exist_ok=True)
tag = "pilot%d" % args.pilot if args.pilot else "full"
OUT = os.path.join(OUT_DIR, "eval_v3_%s.json" % tag)

sys.path.insert(0, os.path.join(BASE, "rag"))
sys.path.insert(0, BASE)
os.chdir(os.path.join(BASE, "rag"))
from dotenv import load_dotenv
load_dotenv(os.path.join(BASE, "rag", ".env"))
os.environ["SELF_VERIFY"] = "0"
os.environ["LLM_PROVIDER"] = "groq"
os.environ["GROQ_MODEL"] = args.model

import memory as mem_mod
EVAL_MEM = os.path.join(OUT_DIR, "eval_memory_%s.db" % tag)
if os.path.exists(EVAL_MEM):
    os.remove(EVAL_MEM)
mem_mod.init_memory(EVAL_MEM)

import rag_arabert
rag_arabert.FALLBACK_MODELS = []                  # no silent switch to another model
from rag_pipeline import RAGPipeline
import vector_store as vs

# ---------------------------------------------------------------- call ledger
CALLS = []
_create = rag_arabert.groq_client.chat.completions.with_raw_response.create


def ledgered_create(**kw):
    for attempt in range(8):
        t = time.time()
        try:
            raw = _create(**kw)
        except Exception as e:                    # 429 and friends
            msg = str(e)
            status = getattr(e, "status_code", None)
            wait = 20 * (attempt + 1)
            resp = getattr(e, "response", None)
            if resp is not None:
                ra = resp.headers.get("retry-after")
                if ra:
                    try:
                        wait = max(wait, float(ra) + 1)
                    except ValueError:
                        pass
            CALLS.append({"ok": False, "status": status, "error": msg[:200], "wait": wait})
            if status == 429 and attempt < 7:
                print("    rate limited, waiting %.0fs" % wait, flush=True)
                time.sleep(wait)
                continue
            raise
        parsed = raw.parse()
        h = raw.headers
        u = parsed.usage
        CALLS.append({"ok": True, "seconds": round(time.time() - t, 2),
                      "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
                      "remaining_tokens": h.get("x-ratelimit-remaining-tokens"),
                      "remaining_requests": h.get("x-ratelimit-remaining-requests"),
                      "limit_tokens": h.get("x-ratelimit-limit-tokens"),
                      "limit_requests": h.get("x-ratelimit-limit-requests"),
                      "reset_tokens": h.get("x-ratelimit-reset-tokens"),
                      "reset_requests": h.get("x-ratelimit-reset-requests")})
        return parsed
    raise RuntimeError("rate limited eight times in a row")


rag_arabert.groq_client.chat.completions.create = ledgered_create

# ---------------------------------------------------------------- data
pairs = json.load(io.open(CLAIMS, encoding="utf-8"))
if args.pilot:
    rnd = random.Random(2026)
    by_type = collections.defaultdict(list)
    for p in pairs:
        by_type[p["verified_type"]].append(p)
    for v in by_type.values():
        rnd.shuffle(v)
    pick, order = [], sorted(by_type)
    while len(pick) < args.pilot:
        for t in order:
            if by_type[t] and len(pick) < args.pilot:
                pick.append(by_type[t].pop())
    pairs = pick
items = []
for p in pairs:
    for side, label in (("supported", 1), ("contradicted", 0)):
        items.append({"pair_id": p["pair_id"], "side": side, "label": label,
                      "verified_type": p["verified_type"], "requested_type": p["requested_type"],
                      "claim": p["claim_" + side]})
print("pairs %d  claims %d  model %s" % (len(pairs), len(items), args.model))

# ---------------------------------------------------------------- pipeline
rag = RAGPipeline()
vs.init_vector_store("vectors_sbert_evalfreeze.db")
import freeze_clock
PIN = datetime.datetime.fromtimestamp(os.path.getmtime(CAPTURED))
freeze_clock.pin(PIN)
print("knowledge base frozen, clock pinned to %s" % PIN)

done = {}
if os.path.exists(OUT):
    prev = json.load(io.open(OUT, encoding="utf-8"))
    done = {(r["pair_id"], r["side"]): r for r in prev.get("per_item", [])}
    CALLS.extend(prev.get("calls", []))
    print("resuming: %d claims already done" % len(done))

results, t0 = list(done.values()), time.time()


def save(final=False):
    meta = {"date": str(datetime.datetime.now()), "model": args.model, "provider": "groq",
            "fallback_models": "disabled", "self_verification": False,
            "max_output_tokens": rag_arabert.DEFAULT_LLM_MAX_TOKENS,
            "temperature": rag_arabert.DEFAULT_LLM_TEMPERATURE, "top_p": rag_arabert.DEFAULT_LLM_TOP_P,
            "knowledge_base": "vectors_sbert_evalfreeze.db", "clock_pinned_to": str(PIN),
            "claims_file": "Mendeley Data V3 claims.json", "pairs": len(pairs),
            "claims": len(items), "final": final}
    json.dump({"metadata": meta, "per_item": results, "calls": CALLS},
              io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


for i, it in enumerate(items, 1):
    if (it["pair_id"], it["side"]) in done:
        continue
    t = time.time()
    try:
        r = rag.verify_news(it["claim"])
        status = r.get("status")
        pred = None if status == "error" else (1 if status in ("verified", "answered") else 0)
        conf = (r.get("confidence") or {}).get("overall")
        err = None
    except Exception as e:
        status, pred, conf, err = "exception", None, None, str(e)[:200]
    results.append(dict(it, claim=it["claim"][:160], status=status, pred=pred, confidence=conf,
                        error=err, seconds=round(time.time() - t, 1)))
    if i % 10 == 0 or i == len(items):
        ok = [r for r in results if r["pred"] is not None]
        acc = 100 * sum(r["pred"] == r["label"] for r in ok) / max(len(ok), 1)
        print("  [%d/%d] scored %d  errors %d  acc %.1f%%  %.1fs/claim" % (
            i, len(items), len(ok), len(results) - len(ok), acc,
            (time.time() - t0) / max(i - len(done), 1)), flush=True)
        save()
save(final=True)

# ---------------------------------------------------------------- summary
ok_calls = [c for c in CALLS if c.get("ok")]
pt = [c["prompt_tokens"] for c in ok_calls]
ct = [c["completion_tokens"] for c in ok_calls]
scored = [r for r in results if r["pred"] is not None]
print("\n" + "=" * 64)
print("claims %d  scored %d  failed %d" % (len(results), len(scored), len(results) - len(scored)))
if scored:
    print("accuracy %.1f%%" % (100 * sum(r["pred"] == r["label"] for r in scored) / len(scored)))
print("calls ok %d  rate-limited/failed %d" % (len(ok_calls), len(CALLS) - len(ok_calls)))
if ok_calls:
    print("tokens per call: prompt %.0f  completion %.0f" % (sum(pt) / len(pt), sum(ct) / len(ct)))
    print("seconds per call %.1f" % (sum(c["seconds"] for c in ok_calls) / len(ok_calls)))
    last = ok_calls[-1]
    print("rate limits now: tokens %s/%s (reset %s)  requests %s/%s (reset %s)" % (
        last["remaining_tokens"], last["limit_tokens"], last["reset_tokens"],
        last["remaining_requests"], last["limit_requests"], last["reset_requests"]))
    per_claim = (sum(pt) + sum(ct)) / max(len(results), 1)
    print("projected full run: %.1fM tokens for 1,072 claims" % (per_claim * 1072 / 1e6))
print("written: %s" % OUT)
