"""
run_simple_rag_v3.py
====================
Simple RAG baseline: the same model and the same retrieved evidence as the
system, but a generic fact-checking prompt in place of the system's prompt,
decision policy and post-generation checks.

  evidence   the passages the system handed to its model for each claim
             (evaluation_results_v3/evidence_v3.json), in the same order and
             cut the same way (title + first 400 characters of the body);
  prompt     a standard three-way question (supported / refuted / not enough
             information), fixed before any result was seen;
  model      openai/gpt-oss-120b on Groq, temperature, top_p and max_tokens of
             the main run; no system instruction, no fallback.

Scoring: "supported" counts as verified; "refuted" and "not enough
information" count as not verified. Answers naming none or several labels are
reported and excluded, not guessed.

    python run_simple_rag_v3.py
Writes evaluation_results_v3/simple_rag_v3.json (resumable).
"""
import datetime, io, json, os, re, sys, time

BASE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(BASE, "evaluation_results_v3")
OUT = os.path.join(V3, "simple_rag_v3.json")
sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))
from dotenv import load_dotenv
load_dotenv(os.path.join(BASE, "rag", ".env"))
from groq import Groq
from constants import DEFAULT_LLM_TEMPERATURE, DEFAULT_LLM_TOP_P, DEFAULT_LLM_MAX_TOKENS

MODEL = "openai/gpt-oss-120b"
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
PROMPT = ("فيما يلي مصادر إخبارية وادعاء. اعتماداً على المصادر وحدها، صنّف الادعاء في واحدة من ثلاث فئات:\n"
          "مدعوم: المصادر تؤكد الادعاء.\n"
          "مفنَّد: المصادر تناقض الادعاء.\n"
          "غير كافٍ: المصادر لا تكفي للحكم.\n"
          "أجب بالفئة وحدها في السطر الأخير بالصيغة: الفئة: <مدعوم|مفنَّد|غير كافٍ>\n\n"
          "المصادر:\n%s\n\nالادعاء: %s")
LABELS = {"supported": re.compile(r"مدعوم"), "refuted": re.compile(r"مفن[َّ]*د|مفند"),
          "nei": re.compile(r"غير\s*كاف")}

ev = json.load(io.open(os.path.join(V3, "evidence_v3.json"), encoding="utf-8"))["claims"]
done = {}
if os.path.exists(OUT):
    done = {(r["pair_id"], r["side"]): r for r in json.load(io.open(OUT, encoding="utf-8"))["per_item"]}
rows, tokens, t0 = list(done.values()), [0, 0], time.time()


def sources(ctx):
    return "\n".join("[%d] (%s) %s %s" % (i + 1, str(c.get("date") or "")[:10], c.get("title") or "", (c.get("body") or "")[:400])
                     for i, c in enumerate(ctx))


def parse(text):
    tail = text.strip().splitlines()[-1] if text.strip() else ""
    for scope in (tail, text):
        hits = [k for k, rx in LABELS.items() if rx.search(scope)]
        if len(hits) == 1:
            return hits[0]
    return None


def ask(prompt):
    for attempt in range(8):
        try:
            r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}],
                                               temperature=DEFAULT_LLM_TEMPERATURE, top_p=DEFAULT_LLM_TOP_P,
                                               max_tokens=DEFAULT_LLM_MAX_TOKENS)
            tokens[0] += r.usage.prompt_tokens; tokens[1] += r.usage.completion_tokens
            return (r.choices[0].message.content or "").strip(), None
        except Exception as e:
            if getattr(e, "status_code", None) == 429 and attempt < 7:
                time.sleep(20 * (attempt + 1)); continue
            return "", str(e)[:160]


def save(final=False):
    json.dump({"metadata": {"date": str(datetime.datetime.now()), "model": MODEL, "prompt": PROMPT,
                            "temperature": DEFAULT_LLM_TEMPERATURE, "top_p": DEFAULT_LLM_TOP_P,
                            "max_tokens": DEFAULT_LLM_MAX_TOKENS, "tokens_this_session": tokens, "final": final},
               "per_item": rows}, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


for i, r in enumerate(ev, 1):
    if (r["pair_id"], r["side"]) in done:
        continue
    text, err = ask(PROMPT % (sources(r["contexts"]), r["claim"]))
    lab = parse(text) if text else None
    rows.append(dict(pair_id=r["pair_id"], side=r["side"], label=r["label"], verified_type=r["verified_type"],
                     answer=text[-200:], error=err, parsed=lab,
                     pred=None if lab is None else int(lab == "supported")))
    if i % 50 == 0 or i == len(ev):
        ok = [x for x in rows if x["pred"] is not None]
        print("  [%d/%d] parsed %d  acc %.1f%%  %.1fs/claim" % (
            i, len(ev), len(ok), 100 * sum(x["pred"] == x["label"] for x in ok) / max(len(ok), 1),
            (time.time() - t0) / max(i - len(done), 1)), flush=True)
        save()
save(final=True)
ok = [x for x in rows if x["pred"] is not None]
print("simple RAG: parsed %d of %d, accuracy %.2f%%" % (len(ok), len(rows), 100 * sum(x["pred"] == x["label"] for x in ok) / max(len(ok), 1)))
print("written:", OUT, "tokens", tokens)
