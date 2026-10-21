"""
run_dev_variants.py
===================
Development of prompt changes on EXTERNAL DEVELOPMENT SPLITS ONLY. The
production prompt in rag/rag_arabert.py is not modified here; variants are
built on top of it and compared on the same inputs. Test splits and the V3
claims are not touched by this script.

Data (development splits):
  AraStance dev  claim-article pairs labelled agree / disagree / discuss
                 (unrelated pairs left out to save cost; checked on test later)
  ANS dev        all 755 items (agree / disagree / other)
Evidence: article title + first 400 characters, as in the system.

Variants:
  v0  the production verification prompt, unchanged (baseline)
  v1  v0 plus a rule on reported versus endorsed statements: a source that
      repeats the claim as a rumour, a circulating claim, or in order to check
      or refute it does not confirm it. Motivated by the 9 of 9 AraStance test
      pairs the system wrongly verified (debunking articles quoting the rumour)
  v2  v1 plus a three-way verdict line: موثوق / متناقض / غير مؤكد

Reading: the final verdict line; only موثوق counts as verified. Model,
temperature, top_p and max_tokens as in the main run.

    python run_dev_variants.py --variant v1 --dataset arastance
Writes evaluation_results_v3/dev_variants/<dataset>_<variant>.json (resumable).
"""
import argparse, csv, datetime, io, json, os, re, sys, time

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "evaluation_results_v3", "dev_variants")
os.makedirs(OUT_DIR, exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, choices=["v0", "v1", "v2"])
ap.add_argument("--dataset", required=True, choices=["arastance", "ans"])
args = ap.parse_args()
OUT = os.path.join(OUT_DIR, "%s_%s.json" % (args.dataset, args.variant))

sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))
from dotenv import load_dotenv
load_dotenv(os.path.join(BASE, "rag", ".env"))
from groq import Groq
from constants import DEFAULT_LLM_TEMPERATURE, DEFAULT_LLM_TOP_P, DEFAULT_LLM_MAX_TOKENS
from rag_arabert import _SYSTEM_INSTRUCTION, _build_verification_prompt, build_context_block

# ---------------------------------------------------------------- prompt variants
STEP5 = "5) هل توجد أداة نفي (لم، لا، لن، ليس، مو، ماكو، نفى) تعكس المعنى في أحدهما دون الآخر؟"
STEP6 = ("6) هل يؤكد المصدر الواقعة بنفسه، أم ينقلها بوصفها شائعة أو ادعاءً متداولاً أو كلاماً منسوباً لغيره "
         "ليتحقق منه أو يفنّده (مثل: حقيقة...، شائعة، تداولت مواقع، انتشر، لا صحة، نفى)؟")
RULE_ATTR = ("- المصدر الذي يكرر الادعاء ليفنّده أو ينقله بوصفه شائعة أو كلاماً متداولاً دون أن يؤكده لا يُعدّ تأكيداً، "
             "حتى لو طابقت ألفاظه ألفاظ الادعاء.")
OLD_CRIT_BAD = "- الادعاء غير مؤكد إذا اختلفت تفاصيل جوهرية، أو عكست أداة نفي المعنى، أو لم يذكر أي مصدر الواقعة."
NEW_CRIT_3 = ("- الادعاء متناقض إذا ذكر المصدر الواقعة نفسها لكنه ينفيها أو يفنّدها، أو يذكر تفصيلاً جوهرياً مخالفاً "
              "(الجهة، أو المكان، أو الرقم، أو التاريخ، أو اتجاه الفعل).\n"
              "- الادعاء غير مؤكد إذا لم يذكر أي مصدر الواقعة، أو كانت المصادر لا تكفي للحكم.")
OLD_END = "الحكم النهائي: موثوق\nأو\nالحكم النهائي: غير مؤكد"
NEW_END_3 = "الحكم النهائي: موثوق\nأو\nالحكم النهائي: متناقض\nأو\nالحكم النهائي: غير مؤكد"


def build(claim, ctx):
    p = _build_verification_prompt(claim, build_context_block(ctx))
    if args.variant in ("v1", "v2"):
        assert STEP5 in p and OLD_CRIT_BAD in p
        p = p.replace(STEP5, STEP5 + "\n" + STEP6).replace(OLD_CRIT_BAD, OLD_CRIT_BAD + "\n" + RULE_ATTR)
    if args.variant == "v2":
        assert OLD_END in p
        p = p.replace(OLD_CRIT_BAD, NEW_CRIT_3).replace(OLD_END, NEW_END_3)
    return p


FINAL = re.compile(r"الحكم\s*النهائي\s*[:：]\s*\**\s*(موثوق|متناقض|غير\s*مؤكد)")


def read(text):
    m = FINAL.findall(text or "")
    if not m:
        return None
    v = re.sub(r"\s+", " ", m[-1]).strip()
    return {"موثوق": "supported", "متناقض": "contradicted", "غير مؤكد": "unconfirmed"}[v]


# ---------------------------------------------------------------- data (dev splits)
def load_arastance():
    m = {"Agree": 1, "Disagree": 0, "Discuss": 0}
    out = []
    for i, line in enumerate(io.open(os.path.join(BASE, "external_data", "arastance", "dev.jsonl"), encoding="utf-8")):
        if not line.strip():
            continue
        d = json.loads(line)
        for j, st in enumerate(d["stance"]):
            if st in m:
                out.append(dict(id="aradev-%d-%d" % (i, j), claim=d["claim"], label=m[st], orig_label=st,
                                contexts=[dict(title=d["article_title"][j] or "", body=d["article"][j] or "", url="", date="")]))
    return out


def load_ans():
    rows = list(csv.DictReader(io.open(os.path.join(BASE, "external_data", "ans", "stance_dev.csv"), encoding="utf-8")))
    m = {"agree": 1, "disagree": 0, "other": 0}
    return [dict(id="ansdev-%d" % i, claim=r["s2"], label=m[r["stance"]], orig_label=r["stance"],
                 contexts=[dict(title=r["s1"], body="", url="", date="")]) for i, r in enumerate(rows)]


items = {"arastance": load_arastance, "ans": load_ans}[args.dataset]()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
done = {}
if os.path.exists(OUT):
    done = {r["id"]: r for r in json.load(io.open(OUT, encoding="utf-8"))["per_item"] if r.get("verdict") is not None or not r.get("error")}
rows, tokens, t0 = list(done.values()), [0, 0], time.time()


def ask(prompt):
    for attempt in range(8):
        try:
            r = client.chat.completions.create(model="openai/gpt-oss-120b",
                                               messages=[{"role": "system", "content": _SYSTEM_INSTRUCTION},
                                                         {"role": "user", "content": prompt}],
                                               temperature=DEFAULT_LLM_TEMPERATURE, top_p=DEFAULT_LLM_TOP_P,
                                               max_tokens=DEFAULT_LLM_MAX_TOKENS)
            tokens[0] += r.usage.prompt_tokens; tokens[1] += r.usage.completion_tokens
            return (r.choices[0].message.content or "").strip(), None
        except Exception as e:
            if (getattr(e, "status_code", None) == 429 or "connection" in str(e).lower() or "timed out" in str(e).lower()) and attempt < 7:
                time.sleep(20 * (attempt + 1)); continue
            return None, str(e)[:160]


def save(final=False):
    json.dump({"metadata": {"date": str(datetime.datetime.now()), "variant": args.variant, "dataset": args.dataset,
                            "split": "dev", "tokens_this_session": tokens, "final": final,
                            "example_prompt": build(items[0]["claim"], items[0]["contexts"])},
               "per_item": rows}, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


for i, it in enumerate(items, 1):
    if it["id"] in done:
        continue
    text, err = ask(build(it["claim"], it["contexts"]))
    v = read(text) if text else None
    rows.append(dict(id=it["id"], label=it["label"], orig_label=it["orig_label"], verdict=v, error=err,
                     pred=None if v is None else int(v == "supported"), answer=(text or "")[-300:]))
    if i % 50 == 0 or i == len(items):
        ok = [r for r in rows if r["pred"] is not None]
        print("  [%d/%d] read %d  acc %.1f%%" % (i, len(items), len(ok), 100 * sum(r["pred"] == r["label"] for r in ok) / max(len(ok), 1)), flush=True)
        save()
save(final=True)
print("written:", OUT, "tokens", tokens)
