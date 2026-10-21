"""
run_closedbook_v3.py
====================
Closed-book baseline: the same model the system uses, asked to judge each of the
1,072 claims of Mendeley Data V3 from its own knowledge, with no retrieved
evidence. The claims concern Iraqi news from October 2025 to August 2026, so this
measures how much of the system's accuracy the model could reach without the
retrieval step.

The question forces a choice between true and false, because a model allowed to
say "unknown" would answer that for almost every local claim and the baseline
would say nothing. Answers that name neither are counted and reported, not
guessed. Same model, temperature, top_p and output cap as the pipeline.

    python run_closedbook_v3.py
"""
import datetime, io, json, os, re, sys, time

BASE = os.path.dirname(os.path.abspath(__file__))
CLAIMS = os.path.join(BASE, "paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json")
OUT = os.path.join(BASE, "evaluation_results_v3", "closedbook_v3.json")
sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))
from dotenv import load_dotenv
load_dotenv(os.path.join(BASE, "rag", ".env"))
from groq import Groq
from constants import DEFAULT_LLM_TEMPERATURE, DEFAULT_LLM_TOP_P, DEFAULT_LLM_MAX_TOKENS

MODEL = "openai/gpt-oss-120b"
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
PROMPT = ("أنت مدقق أخبار. اعتماداً على معرفتك وحدها، ودون أي مصادر، هل الادعاء التالي عن خبر عراقي "
          "صحيح أم خاطئ؟ أجب بكلمة واحدة فقط: صحيح أو خاطئ.\n\nالادعاء: %s")
TRUE, FALSE = re.compile(r"صحيح"), re.compile(r"خاطئ|خطأ|كاذب")

pairs = json.load(io.open(CLAIMS, encoding="utf-8"))
items = [{"pair_id": p["pair_id"], "side": s, "label": l, "verified_type": p["verified_type"],
          "claim": p["claim_" + s]} for p in pairs for s, l in (("supported", 1), ("contradicted", 0))]

done = {}
if os.path.exists(OUT):
    done = {(r["pair_id"], r["side"]): r for r in json.load(io.open(OUT, encoding="utf-8"))["per_item"]}
rows, tokens, t0 = list(done.values()), [0, 0], time.time()


def ask(claim):
    for attempt in range(6):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": PROMPT % claim}],
                temperature=DEFAULT_LLM_TEMPERATURE, top_p=DEFAULT_LLM_TOP_P,
                max_tokens=DEFAULT_LLM_MAX_TOKENS)
            tokens[0] += r.usage.prompt_tokens; tokens[1] += r.usage.completion_tokens
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            if getattr(e, "status_code", None) == 429 and attempt < 5:
                time.sleep(20 * (attempt + 1)); continue
            return "ERROR: " + str(e)[:120]


def save():
    json.dump({"metadata": {"date": str(datetime.datetime.now()), "model": MODEL, "prompt": PROMPT,
                            "temperature": DEFAULT_LLM_TEMPERATURE, "top_p": DEFAULT_LLM_TOP_P,
                            "max_tokens": DEFAULT_LLM_MAX_TOKENS, "tokens": tokens},
               "per_item": rows}, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


for i, it in enumerate(items, 1):
    if (it["pair_id"], it["side"]) in done:
        continue
    ans = ask(it["claim"])
    t, f = bool(TRUE.search(ans)), bool(FALSE.search(ans))
    pred = 1 if t and not f else 0 if f and not t else None
    rows.append(dict(it, claim=it["claim"][:120], answer=ans[:80], pred=pred))
    if i % 50 == 0 or i == len(items):
        ok = [r for r in rows if r["pred"] is not None]
        print("  [%d/%d] parsed %d  acc %.1f%%  %.1fs/claim" % (
            i, len(items), len(ok), 100 * sum(r["pred"] == r["label"] for r in ok) / max(len(ok), 1),
            (time.time() - t0) / max(i - len(done), 1)), flush=True)
        save()
save()
ok = [r for r in rows if r["pred"] is not None]
print("closed-book: parsed %d of %d, accuracy %.2f%%, said true %d, said false %d" % (
    len(ok), len(rows), 100 * sum(r["pred"] == r["label"] for r in ok) / max(len(ok), 1),
    sum(r["pred"] == 1 for r in ok), sum(r["pred"] == 0 for r in ok)))
print("written:", OUT)
