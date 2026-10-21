"""
run_controlled_haiku_prompts.py
===============================
Controlled model comparison. gpt-oss-120b is sent exactly the input Claude
Haiku 4.5 received in the 7 Sep 2026 batch, for the 1,072 claims of
Mendeley Data V3: the same system instruction (checked identical to the
current one) and the same user prompt, byte for byte, from
evaluation_results_dataset_v1/captured.json.

Generation settings are those of the main run (run_eval_v3.py): temperature,
top_p and max_tokens from rag/constants.py, no fallback model.

Both models' answers are read with the same parser (verdict_to_pred, as in
score_from_verdicts.py), so the only difference left is the model.

    python run_controlled_haiku_prompts.py
Writes evaluation_results_v3/controlled_haiku_prompts.json (resumable).
"""
import datetime, io, json, os, sys, time

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "evaluation_results_v3", "controlled_haiku_prompts.json")
sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))
from dotenv import load_dotenv
load_dotenv(os.path.join(BASE, "rag", ".env"))
from groq import Groq
from constants import DEFAULT_LLM_TEMPERATURE, DEFAULT_LLM_TOP_P, DEFAULT_LLM_MAX_TOKENS
from rag_arabert import _SYSTEM_INSTRUCTION
from intelligence import _explicit_verdict, _llm_confirms, _llm_rejects

MODEL = "openai/gpt-oss-120b"
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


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


def load(*p):
    return json.load(io.open(os.path.join(BASE, *p), encoding="utf-8"))


batch0 = json.loads(io.open(os.path.join(BASE, "evaluation_results_dataset_v1", "batch_input.jsonl"), encoding="utf-8").readline())
assert batch0["body"]["messages"][0]["content"] == _SYSTEM_INSTRUCTION, "system instruction changed since 7 Sep"

v3 = {p["pair_id"] for p in load("paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json")}
captured = [c for c in load("evaluation_results_dataset_v1", "captured.json")["captured"] if c["pair_id"] in v3]
assert len(captured) == 1072, len(captured)
haiku = {(r["pair_id"], r["label"]): r["pred"] for r in load("evaluation_results_dataset_v1", "dataset_v1_verdict_scored.json")["per_item"]}

done = {}
if os.path.exists(OUT):
    done = {(r["pair_id"], r["label"]): r for r in json.load(io.open(OUT, encoding="utf-8"))["per_item"]}
rows, tokens, t0 = list(done.values()), [0, 0], time.time()


def ask(prompt):
    for attempt in range(8):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=[{"role": "system", "content": _SYSTEM_INSTRUCTION},
                                       {"role": "user", "content": prompt}],
                temperature=DEFAULT_LLM_TEMPERATURE, top_p=DEFAULT_LLM_TOP_P, max_tokens=DEFAULT_LLM_MAX_TOKENS)
            tokens[0] += r.usage.prompt_tokens; tokens[1] += r.usage.completion_tokens
            text = (r.choices[0].message.content or "").strip()
            if text:
                return text, None
            return None, "empty response"
        except Exception as e:
            if getattr(e, "status_code", None) == 429 and attempt < 7:
                time.sleep(20 * (attempt + 1)); continue
            return None, str(e)[:160]


def save(final=False):
    json.dump({"metadata": {"date": str(datetime.datetime.now()), "model": MODEL, "input": "Haiku 7 Sep 2026 prompts, byte-identical",
                            "temperature": DEFAULT_LLM_TEMPERATURE, "top_p": DEFAULT_LLM_TOP_P,
                            "max_tokens": DEFAULT_LLM_MAX_TOKENS, "tokens_this_session": tokens, "final": final},
               "per_item": rows}, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


for i, c in enumerate(captured, 1):
    key = (c["pair_id"], c["label"])
    if key in done:
        continue
    text, err = ask(c["prompt"])
    rows.append(dict(pair_id=c["pair_id"], label=c["label"], type=c["type"], verdict=text, error=err,
                     pred=None if text is None else verdict_to_pred(text), haiku_pred=haiku.get(key)))
    if i % 50 == 0 or i == len(captured):
        ok = [r for r in rows if r["pred"] is not None]
        acc = 100 * sum(r["pred"] == r["label"] for r in ok) / max(len(ok), 1)
        hacc = 100 * sum(r["haiku_pred"] == r["label"] for r in ok) / max(len(ok), 1)
        print("  [%d/%d] errors %d  gpt-oss %.1f%%  haiku %.1f%% (same claims)  %.1fs/claim" % (
            i, len(captured), len(rows) - len(ok), acc, hacc, (time.time() - t0) / max(i - len(done), 1)), flush=True)
        save()
save(final=True)
print("written:", OUT, "tokens", tokens)
