"""
run_external_v3.py
==================
External test of the verification stage. The knowledge base covers Iraqi news
from Oct 2025 to Aug 2026, so an external claim would find no evidence in it;
instead each claim is given the evidence that ships with it in the external
dataset, and three methods judge exactly the same input:

  system   the system's own verification prompt and system instruction
           (rag_arabert._build_verification_prompt, build_context_block),
           its verdict reading (verdict_to_pred, as in score_from_verdicts.py),
           and then its factual-consistency override with best_sim taken as
           the raw SBERT cosine between claim and evidence, as in the pipeline.
           Both readings are stored: before and after the override. Checks that
           need retrieval scores from the knowledge base cannot run here;
  simple   the generic three-way prompt of run_simple_rag_v3.py, verbatim;
  nli      mDeBERTa-v3 XNLI with the two rules of run_nli_baseline_v3.py.

Model, temperature, top_p and max_tokens are those of the main run. Nothing is
tuned on the external data. Label mapping, fixed before any run:

  ANS        agree -> supported (1); disagree -> contradicted (0);
             other -> not supported (0), also reported on its own.
  AraStance  claim-article pairs of the test split; agree -> supported (1);
             disagree and discuss -> not supported (0); unrelated -> not
             supported (0), reported apart from the primary score as a check
             on verifying a claim from an unrelated article; the 5 pairs with
             no stance label are excluded. Each method sees the article title
             and its first 400 characters, the system's own cut.

    python run_external_v3.py --dataset ans --method system [--pilot 20]
Writes evaluation_results_v3/external/<dataset>_<method>[_pilotN].json (resumable).
"""
import argparse, csv, datetime, io, json, os, random, sys, time

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "evaluation_results_v3", "external")
os.makedirs(OUT_DIR, exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["ans", "arastance"])
ap.add_argument("--method", required=True, choices=["system", "system_v2", "simple", "nli"])
ap.add_argument("--pilot", type=int, default=0)
args = ap.parse_args()
tag = "%s_%s%s" % (args.dataset, args.method, "_pilot%d" % args.pilot if args.pilot else "")
OUT = os.path.join(OUT_DIR, tag + ".json")

sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))
from dotenv import load_dotenv
load_dotenv(os.path.join(BASE, "rag", ".env"))


# ---------------------------------------------------------------- data
def load_ans():
    rows = list(csv.DictReader(io.open(os.path.join(BASE, "external_data", "ans", "stance_test.csv"), encoding="utf-8")))
    m = {"agree": 1, "disagree": 0, "other": 0}
    return [dict(id="ans-%d" % i, claim=r["s2"], label=m[r["stance"]], orig_label=r["stance"],
                 contexts=[dict(title=r["s1"], body="", url="", date="")]) for i, r in enumerate(rows)]


def load_arastance():
    m = {"Agree": 1, "Disagree": 0, "Discuss": 0, "Unrelated": 0}
    out = []
    for i, line in enumerate(io.open(os.path.join(BASE, "external_data", "arastance", "test.jsonl"), encoding="utf-8")):
        if not line.strip():
            continue
        d = json.loads(line)
        for j, st in enumerate(d["stance"]):
            if st not in m:                       # 5 pairs carry no stance label: excluded
                continue
            out.append(dict(id="ara-%d-%d" % (i, j), claim=d["claim"], label=m[st], orig_label=st,
                            contexts=[dict(title=d["article_title"][j] or "", body=d["article"][j] or "",
                                           url=d["article_url"][j] or "", date="")]))
    return out


items = {"ans": load_ans, "arastance": load_arastance}[args.dataset]()
if args.pilot:
    random.Random(2026).shuffle(items)
    items = items[:args.pilot]

done = {}
if os.path.exists(OUT):
    done = {r["id"]: r for r in json.load(io.open(OUT, encoding="utf-8"))["per_item"]
            if r.get("pred") is not None or not r.get("error")}      # failed calls are retried
rows, tokens, t0 = list(done.values()), [0, 0], time.time()

# ---------------------------------------------------------------- methods
if args.method in ("system", "system_v2", "simple"):
    from groq import Groq
    from constants import DEFAULT_LLM_TEMPERATURE, DEFAULT_LLM_TOP_P, DEFAULT_LLM_MAX_TOKENS
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    MODEL = "openai/gpt-oss-120b"

    def ask(messages):
        for attempt in range(8):
            try:
                r = client.chat.completions.create(model=MODEL, messages=messages, temperature=DEFAULT_LLM_TEMPERATURE,
                                                   top_p=DEFAULT_LLM_TOP_P, max_tokens=DEFAULT_LLM_MAX_TOKENS)
                tokens[0] += r.usage.prompt_tokens; tokens[1] += r.usage.completion_tokens
                return (r.choices[0].message.content or "").strip(), None
            except Exception as e:
                transient = getattr(e, "status_code", None) == 429 or "connection" in str(e).lower() \
                    or "timed out" in str(e).lower()
                if transient and attempt < 7:
                    time.sleep(20 * (attempt + 1)); continue
                return "", str(e)[:160]

if args.method in ("system", "system_v2"):
    from rag_arabert import _SYSTEM_INSTRUCTION, _build_verification_prompt, build_context_block
    sys.path.insert(0, BASE)
    from prompt_v2 import to_v2, read_v2
    from intelligence import _explicit_verdict, _llm_confirms, _llm_rejects, check_factual_consistency
    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer("Omartificial-Intelligence-Space/Arabert-all-nli-triplet-Matryoshka")

    def verdict_to_pred(text):
        e = _explicit_verdict(text)
        if e == "confirm":
            return 1
        if e == "reject":
            return 0
        if _llm_confirms(text):
            return 1
        if _llm_rejects(text):
            return 0
        return 0

    def judge(it):
        prompt = _build_verification_prompt(it["claim"], build_context_block(it["contexts"]))
        if args.method == "system_v2":
            prompt = to_v2(prompt)
        text, err = ask([{"role": "system", "content": _SYSTEM_INSTRUCTION}, {"role": "user", "content": prompt}])
        if not text:
            return dict(answer=None, error=err, pred_prompt=None, pred=None)
        if args.method == "system_v2":
            v3way = read_v2(text)
            p = int(v3way == "supported")
        else:
            v3way, p = None, verdict_to_pred(text)
        out = dict(answer=text[-300:], error=None, pred_prompt=p, pred=p, verdict3=v3way, consistency=None)
        if p == 1:
            ev = ["%s %s" % (c["title"], c["body"]) for c in it["contexts"]]
            e = sbert.encode([it["claim"]] + ev, normalize_embeddings=True)
            best = float(max(e[0] @ e[i] for i in range(1, len(e))))
            ctx = [dict(c, similarity=best) for c in it["contexts"]]
            cons = check_factual_consistency(it["claim"], ctx, best_sim=best)
            out["consistency"] = dict(best_sim=round(best, 4), consistent=cons.get("consistent", True),
                                      conflicts=cons.get("conflicts", []))
            if not cons.get("consistent", True):
                out["pred"] = 0
        return out

elif args.method == "simple":
    import re
    sr = json.load(io.open(os.path.join(BASE, "evaluation_results_v3", "simple_rag_v3.json"), encoding="utf-8"))
    PROMPT = sr["metadata"]["prompt"]                     # verbatim from the V3 run
    LABELS = {"supported": re.compile(r"مدعوم"), "refuted": re.compile(r"مفن[َّ]*د|مفند"), "nei": re.compile(r"غير\s*كاف")}

    def parse(text):
        tail = text.strip().splitlines()[-1] if text.strip() else ""
        for scope in (tail, text):
            hits = [k for k, rx in LABELS.items() if rx.search(scope)]
            if len(hits) == 1:
                return hits[0]
        return None

    def judge(it):
        src = "\n".join("[%d] (%s) %s %s" % (i + 1, c["date"][:10], c["title"], c["body"][:400]) for i, c in enumerate(it["contexts"]))
        text, err = ask([{"role": "user", "content": PROMPT % (src, it["claim"])}])
        lab = parse(text) if text else None
        return dict(answer=text[-200:], error=err, parsed=lab, pred=None if lab is None else int(lab == "supported"))

else:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForSequenceClassification.from_pretrained(NAME).to(dev).eval()
    lab = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    E, C = lab["entailment"], lab["contradiction"]

    def judge(it):
        prem = ["%s %s" % (c["title"], c["body"][:400]) for c in it["contexts"]]
        x = tok(prem, [it["claim"]] * len(prem), return_tensors="pt", padding=True, truncation="only_first", max_length=512).to(dev)
        with torch.no_grad():
            ps = model(**x).logits.softmax(-1).cpu().tolist()
        any_e = int(any(max(range(3), key=lambda j: p[j]) == E for p in ps))
        max_p = int(max(p[E] for p in ps) > max(p[C] for p in ps))
        return dict(pred=any_e, pred_any_entail=any_e, pred_max_prob=max_p, probs=[[round(v, 4) for v in p] for p in ps])


def save(final=False):
    json.dump({"metadata": {"date": str(datetime.datetime.now()), "dataset": args.dataset, "method": args.method,
                            "pilot": args.pilot, "tokens_this_session": tokens, "final": final},
               "per_item": rows}, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


for i, it in enumerate(items, 1):
    if it["id"] in done:
        continue
    rows.append(dict(id=it["id"], label=it["label"], orig_label=it["orig_label"], claim=it["claim"][:200], **judge(it)))
    if i % 25 == 0 or i == len(items):
        ok = [r for r in rows if r["pred"] is not None]
        print("  [%d/%d] scored %d  acc %.1f%%  %.1fs/item" % (i, len(items), len(ok),
              100 * sum(r["pred"] == r["label"] for r in ok) / max(len(ok), 1), (time.time() - t0) / max(i - len(done), 1)), flush=True)
        save()
save(final=True)
print("written:", OUT, "tokens", tokens)
