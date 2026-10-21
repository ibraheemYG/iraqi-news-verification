"""
build_dashboard_data_v2.py
==========================
Second version of the experiments dashboard tables, after review notes:
supported/contradicted wording, closed-book compared on the claims both sides
scored, pair-level intervals and paired tests, a like-for-like Haiku
comparison, the TF-IDF factorial, and a reading of the date errors.

Reads result files only. Writes evaluation_results_v3/dashboard_data_v2/*.json
"""
import collections, csv, io, json, os, sys

BASE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(BASE, "evaluation_results_v3")
OUT = os.path.join(V3, "dashboard_data_v2")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))
from intelligence import _llm_confirms, _llm_rejects
os.chdir(BASE)


def load(*p):
    return json.load(io.open(os.path.join(BASE, *p), encoding="utf-8"))


def write(name, rows):
    json.dump(rows, io.open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(name, len(rows))


stats = load("evaluation_results_v3", "stats_v3.json")
I = stats["intervals"]


def row(key, run, label, note):
    m = I[key]
    r = dict(run=run, label=label, note=note, claims=m["n"], TP=m["TP"], TN=m["TN"], FP=m["FP"], FN=m["FN"])
    for k in ("accuracy", "precision", "recall", "f1", "contradicted_not_verified"):
        r[k] = m[k]["value"]; r[k + "_lo"], r[k + "_hi"] = m[k]["ci95"]
    return r


write("runs", [
    row("system_main", "main", "النظام الكامل", "gpt-oss-120b، التشغيل الرئيسي"),
    row("system_rerun", "rerun", "إعادة تشغيل النظام", "التشغيل نفسه مرة ثانية"),
    row("gptoss_evidence_no_postprocessing", "evidence_only", "حكم النموذج مع الأدلة، دون المعالجة اللاحقة", "إجابات إعادة التشغيل المحفوظة"),
])

write("closedbook", [
    row("system_main_on_closedbook_scorable", "system", "النظام الكامل", "على الادعاءات التي أمكن تقييمها في الجهتين"),
    row("closedbook", "closedbook", "النموذج نفسه دون أدلة", "سؤال مباشر: صحيح أم خاطئ"),
])
cb = load("evaluation_results_v3", "closedbook_v3.json")["per_item"]
ans = {(r["pair_id"], r["side"]): r["answer"] for r in cb}
write("closedbook_excluded", [dict(key="%s|%s" % (e["pair_id"], e["side"]), pair_id=e["pair_id"], side=e["side"],
                                   answer=ans[(e["pair_id"], e["side"])]) for e in stats["closedbook_excluded"]])

names = {"main run vs rerun (same system)": ("rerun", "التشغيل الرئيسي مقابل إعادة التشغيل"),
         "rerun: full system vs evidence verdict without post-processing": ("postproc", "مع المعالجة اللاحقة مقابل دونها"),
         "full system (main) vs same model without evidence": ("closedbook", "النظام الكامل مقابل النموذج دون أدلة"),
         "gpt-oss-120b vs Claude Haiku 4.5, verdict line, same parser": ("haiku", "gpt-oss-120b مقابل Haiku 4.5 (حكم النموذج، المحلّل نفسه)"),
         "gpt-oss-120b vs Claude Haiku 4.5, claims with the same retrieved sources": ("haiku_same_sources", "gpt-oss-120b مقابل Haiku 4.5، الادعاءات ذات المصادر نفسها"),
         "CONTROLLED gpt-oss-120b vs Claude Haiku 4.5, byte-identical prompts": ("controlled", "gpt-oss-120b مقابل Haiku 4.5، المطالبات نفسها حرفياً (مضبوطة)"),
         "gpt-oss-120b: Sep 7 prompts vs today's prompts (same model, verdict line)": ("template", "gpt-oss-120b: مطالبات 7 أيلول مقابل مطالبات اليوم"),
         "full system (main) vs NLI sys_any_entail": ("nli_sys", "النظام الكامل مقابل NLI على أدلة النظام"),
         "full system (main) vs NLI oracle_max_prob": ("nli_oracle", "النظام الكامل مقابل NLI على المصدر الأصلي"),
         "full system (main) vs simple RAG (same model, same evidence, generic prompt)": ("simple_rag", "النظام الكامل مقابل RAG بسيط"),
         "evidence verdict without post-processing (rerun) vs simple RAG": ("prompt_vs_simple", "مطالبة النظام دون المعالجة اللاحقة مقابل RAG بسيط")}
write("tests", [dict(id=names[c["comparison"]][0], label=names[c["comparison"]][1], claims=c["claims"], pairs=c["pairs"],
                     accuracy_a=c["accuracy_a"], accuracy_b=c["accuracy_b"], diff=c["diff_points"],
                     diff_lo=c["diff_ci95"][0], diff_hi=c["diff_ci95"][1], p=c["p_pair_permutation"],
                     only_a=c["only_a_correct"], only_b=c["only_b_correct"])
                for c in stats["comparisons"] if c["comparison"] in names])

write("haiku", [row("gptoss_verdict_line", "gptoss", "gpt-oss-120b", "كل الادعاءات"),
                row("haiku_verdict_line", "haiku", "Claude Haiku 4.5", "كل الادعاءات"),
                row("gptoss_verdict_line_same_sources", "gptoss_same", "gpt-oss-120b", "المصادر نفسها فقط"),
                row("haiku_verdict_line_same_sources", "haiku_same", "Claude Haiku 4.5", "المصادر نفسها فقط")])
par = load("evaluation_results_v3", "prompt_parity.json")
sp = stats["source_parity"]
write("parity", [dict(identical_prompts=par["identical"], same_source_set=sp["same_source_set"],
                      same_top_source=sp["same_top_source"], of=par["of"])])

a = load("evaluation_results_v3", "ablation_results.json")["results"]
labels = {"full": "النظام الكامل", "no_grounding": "دون فحص الاستناد (grounding)",
          "no_consistency": "دون فحص الاتساق الوقائعي",
          "llm_only": "حكم النموذج مع الأدلة، دون المعالجة اللاحقة",
          "retrieval_only_at_0.40": "الاسترجاع وحده، عتبة 0.40",
          "retrieval_only_best_threshold": "الاسترجاع وحده، أفضل عتبة"}
write("ablation", [dict(config=k, label=v, threshold=a[k].get("threshold"),
                        **{m: a[k][m] for m in ("accuracy", "precision", "recall", "f1", "FP", "FN", "TN", "TP")},
                        contradicted_not_verified=a[k]["false_claim_detection"]) for k, v in labels.items()])

summ = load("evaluation_results_v3", "summary_gptoss_full.json")
haiku_t = load("evaluation_results_v3", "haiku_on_v3.json")["verdict_line_on_system_evidence"]["by_verified_type"]
write("by_type", sorted([dict(type=t, claims=m["claims"], accuracy=m["accuracy"], recall=m["recall"],
                              contradicted_not_verified=m["false_claim_detection"], haiku_accuracy=haiku_t[t]["accuracy"])
                         for t, m in summ["gpt_oss_120b_full_pipeline"]["by_verified_type"].items()],
                        key=lambda r: -r["accuracy"]))

# date errors: supported date claims the rerun did not verify
claims = {p["pair_id"]: p for p in load("paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json")}
cap = load("evaluation_results_v3", "ablation_capture.json")["answers"]
reading = load("evaluation_results_v3", "date_fn_reading.json")["categories"]
cat_of = {pid: c for c, d in reading.items() for pid in d["pair_ids"]}
counts = collections.Counter()
for k, v in cap.items():
    pid, side = k.split("|"); pid = int(pid)
    if claims[pid]["verified_type"] != "date" or side != "supported" or v["row"]["pred"] != 0:
        continue
    if _llm_confirms(v["verdict"]) and not _llm_rejects(v["verdict"]):
        counts["model_affirmed_postprocessing_rejected"] += 1
    else:
        counts[cat_of.get(pid, "unread")] += 1
cl = {"model_affirmed_postprocessing_rejected": "النموذج وثّقه ثم رفضته المعالجة اللاحقة",
      "date_in_claim_absent_or_different_in_source": "النموذج: تاريخ الادعاء غائب عن المصدر أو مختلف فيه",
      "other_detail_not_in_source": "النموذج: تفصيل آخر غير التاريخ غائب عن المصدر",
      "unread": "لم تُقرأ بعد"}
write("date_errors", [dict(cause=c, label=cl[c], claims=n) for c, n in counts.most_common()])

agree = load("evaluation_results_v3", "dashboard_data", "agreement.json")
write("agreement", agree)
write("usage", load("evaluation_results_v3", "dashboard_data", "usage.json"))

sb = load("evaluation_results_claims", "sbert_retrieval_results.json")["results"]
pe = load("evaluation_results_claims", "paraphrase_eval_results.json")["results"]
rn = {"AraBERT raw": "AraBERT خام (تضمين وحده)", "Arabic SBERT": "SBERT عربي (تضمين وحده)", "TF-IDF": "TF-IDF وحده",
      "minmax 0.5 SBERT + 0.5 TF-IDF": "الهجين الجديد: 0.5 SBERT + 0.5 TF-IDF"}
retr = []
for lvl in ("original", "light", "deep"):
    for r in sb[lvl]:
        if r["retriever"] in rn:
            retr.append(dict(key=r["retriever"] + "|" + lvl, retriever=rn[r["retriever"]], level=lvl, r1=r["R@1"], r5=r["R@5"], mrr=r["MRR"]))
    old = [r for r in pe[lvl] if r["retriever"].startswith("hybrid 0.8cos")][0]
    retr.append(dict(key="old|" + lvl, retriever="الهجين القديم: 0.8 AraBERT + 0.2 Jaccard", level=lvl, r1=old["R@1"], r5=old["R@5"], mrr=old["MRR"]))
write("retrieval", retr)

fx = load("evaluation_results_tfidf_factorial", "tfidf_factorial_results.json")
write("tfidf_factorial", [dict(key="%s|%s|%s" % (c["test_set"], c["idf_fit"], c["max_features"]), test_set=c["test_set"],
                               idf_fit=c["idf_fit"], max_features=c["max_features"], f1=c["f1"], accuracy=c["accuracy"])
                          for c in fx["cells"]])
leak = []
with io.open(os.path.join(BASE, "evaluation_results_clean", "before_after_comparison.csv"), encoding="utf-8-sig") as fh:
    for r in csv.DictReader(fh):
        leak.append(dict(method=r["method"], f1_before=float(r["f1_before"]), f1_after=float(r["f1_after"])))
write("leakage", leak)


# ---------------------------------------------------------------- added after the baselines (10 Oct 2026)
def brow(key, rid, label, note):
    r = row(key, rid, label, note); return r

write("baselines", [
    brow("system_main", "system", "النظام الكامل", "gpt-oss-120b، مطالبة النظام وسياسته وفحوصه"),
    brow("simple_rag", "simple_rag", "RAG بسيط", "النموذج والأدلة نفسها، مطالبة عامة ثلاثية"),
    brow("nli_oracle_max_prob", "nli_oracle", "NLI على المصدر الأصلي", "mDeBERTa-v3، القاعدة الثانوية، حدّ أعلى للأدلة"),
    brow("nli_oracle_any_entail", "nli_oracle_any", "NLI على المصدر الأصلي (القاعدة الأساسية)", "mDeBERTa-v3"),
    brow("nli_sys_any_entail", "nli_sys", "NLI على أدلة النظام", "mDeBERTa-v3، القاعدة الأساسية المعلنة مسبقاً"),
    brow("closedbook", "closedbook", "النموذج دون أدلة", "على 1,066 ادعاءً أمكن تقييمها"),
])

main_items = {(r["pair_id"], r["side"]): r["pred"] for r in load("evaluation_results_v3", "eval_v3_full.json")["per_item"]}
srag_items = {(r["pair_id"], r["side"]): r["pred"] for r in load("evaluation_results_v3", "simple_rag_v3.json")["per_item"]}
import math
side_rows = []
for side, lab, name in (("contradicted", 0, "متناقض وثّقه خطأً"), ("supported", 1, "مدعوم لم يوثّقه")):
    ks = [k for k in main_items if k[1] == side]
    b = sum(main_items[k] == lab and srag_items[k] != lab for k in ks); c = sum(srag_items[k] == lab and main_items[k] != lab for k in ks)
    p = min(1.0, 2 * sum(math.comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c))
    side_rows.append(dict(side=side, label=name, system=sum(main_items[k] != lab for k in ks),
                          simple_rag=sum(srag_items[k] != lab for k in ks), p=float("%.2g" % p)))
write("side_errors", side_rows)

write("controlled", [row("gptoss_on_haiku_prompts", "gptoss", "gpt-oss-120b", "مطالبات Haiku نفسها حرفياً"),
                     row("haiku_on_own_prompts", "haiku", "Claude Haiku 4.5", "دفعة 7 أيلول")])

ri = load("evaluation_results_v3", "retrieval_independent_v3.json")
rname = {"TF-IDF": "TF-IDF وحده", "AraBERT raw": "AraBERT خام", "Arabic SBERT": "SBERT عربي",
         "old hybrid 0.8 AraBERT + 0.2 Jaccard (raw sum)": "الهجين القديم 0.8/0.2",
         "minmax 0.5 SBERT + 0.5 TF-IDF (deployed)": "الهجين المستعمل 0.5/0.5",
         "minmax 0.3 SBERT + 0.7 TF-IDF (alternative considered)": "بديل 0.3/0.7"}
write("retrieval_indep", [dict(key=m["retriever"], retriever=rname[m["retriever"]], n=m["n"], r1=m["R@1"], r5=m["R@5"],
                               r20=m["R@20"], mrr=m["MRR"]) for m in ri["results"]["all"]])
sp = ri["system_passages"]
write("system_passages", [dict(source_in_passages=sp["source_in_passages"], of=sp["of"], pct=sp["pct"], source_first=sp["source_first"])])

write("steps", [
 dict(step=1, area="التقييم الرئيسي", what="تشغيل النظام كاملاً على 1,072 ادعاءً بقاعدة مجمّدة وساعة مثبّتة ونموذج واحد", files="run_eval_v3.py → eval_v3_full.json", status="منجز"),
 dict(step=2, area="إصلاح خلل", what="رفع حد الإخراج من 700 إلى 2000 لأن تفكير gpt-oss كان يُقطع، وإعادة التشغيل من الصفر", files="rag/constants.py (نسخة احتياطية في codex_audit)", status="منجز"),
 dict(step=3, area="إعادة التشغيل والمكوّنات", what="تشغيل ثانٍ يحفظ إجابات النموذج، ثم إطفاء كل مكوّن بعد النموذج دون استدعاءات", files="run_ablation_v3.py → ablation_results.json", status="منجز"),
 dict(step=4, area="النموذج دون أدلة", what="سؤال النموذج نفسه عن كل ادعاء من معرفته وحدها", files="run_closedbook_v3.py → closedbook_v3.json", status="منجز"),
 dict(step=5, area="الإحصاء", what="فترات ثقة واختبارات فروق على مستوى الزوج", files="analyze_v3_stats.py → stats_v3.json", status="منجز"),
 dict(step=6, area="تطابق المدخلات", what="إعادة بناء مطالبات اليوم دون استدعاء ومقارنتها بمطالبات Haiku", files="check_prompt_parity.py → prompt_parity.json", status="منجز"),
 dict(step=7, area="تصحيح تفسير TF-IDF", what="الاعتماد على التجربة المضبوطة: إزالة التسرب وحدها لا تفسّر الانهيار", files="tfidf_factorial_results.json", status="منجز"),
 dict(step=8, area="تجميد التقييم", what="بصمات SHA-256 للبيانات والقاعدة والكود والمطالبات والإعدادات", files="make_eval_manifest.py → EVAL_MANIFEST.json", status="منجز"),
 dict(step=9, area="مقارنة نماذج مضبوطة", what="gpt-oss على مطالبات Haiku نفسها حرفياً", files="run_controlled_haiku_prompts.py", status="منجز"),
 dict(step=10, area="أدلة النظام", what="حفظ المقاطع التي سلّمها النظام للنموذج لكل ادعاء، والمصدر الأصلي", files="capture_evidence_v3.py → evidence_v3.json", status="منجز"),
 dict(step=11, area="خط أساس NLI", what="نموذج NLI جاهز على أدلة النظام وعلى المصدر الأصلي، بقواعد قرار معلنة مسبقاً", files="run_nli_baseline_v3.py", status="منجز"),
 dict(step=12, area="خط أساس RAG بسيط", what="النموذج والأدلة نفسها بمطالبة عامة ثلاثية", files="run_simple_rag_v3.py", status="منجز"),
 dict(step=13, area="اختبار استرجاع مستقل", what="1,072 استعلاماً لم تُستعمل في اختيار الأوزان", files="run_retrieval_independent_v3.py", status="منجز"),
 dict(step=14, area="أخطاء التواريخ", what="قراءة أولية لأسباب عدم توثيق ادعاءات التاريخ المدعومة", files="date_fn_reading.json", status="بانتظار مراجعة الباحث"),
 dict(step=15, area="اختبار خارجي", what="مرحلة التحقق وحدها على مجموعة عربية خارجية بأدلتها", files="—", status="لم يبدأ"),
 dict(step=16, area="ادعاءات واقعية", what="جمع ادعاءات حقيقية من منصة تدقيق عراقية وتعليقها", files="—", status="لم يبدأ"),
])


# ---------------------------------------------------------------- external test and error causes (13 Oct 2026)
ext = load("evaluation_results_v3", "external", "external_summary.json")["datasets"]
DSN = {"ans": "ANS", "arastance": "AraStance"}
erows, etests = [], []
for ds, d in ext.items():
    for key, m in d["methods"].items():
        if key == "system:pred_prompt":
            continue
        erows.append(dict(key="%s|%s" % (ds, key), dataset=DSN[ds], method=m["label"], n=m["n"], accuracy=m["accuracy"],
                          accuracy_lo=m["accuracy_ci95"][0], accuracy_hi=m["accuracy_ci95"][1], recall=m["recall"],
                          precision=m["precision"], contra_verified=m["contradicted_wrongly_verified"],
                          contra_total=m["contradicted_total"], unrelated_verified=m.get("unrelated_wrongly_verified"),
                          unrelated_total=m.get("unrelated_total")))
    for key, p in d["paired"].items():
        other = "RAG بسيط" if "simple" in key else "NLI"
        etests.append(dict(key="%s|%s" % (ds, key), dataset=DSN[ds], label="النظام مقابل " + other, n=p["n"],
                           clusters=p["clusters"], diff=p["diff"], diff_lo=p["ci95"][0], diff_hi=p["ci95"][1], p=p["p"]))
write("external", erows)
write("external_tests", etests)

rr = load("evaluation_results_v3", "rejection_reasons_v3.json")
RN = {"conflict": "يذكر اختلافاً أو تناقضاً", "absent": "يقول إن المصدر لا يذكره", "both": "الاثنان معاً", "neither": "لا هذا ولا ذاك"}
write("rejection_reasons", [dict(key=r["reason"], reason=RN[r["reason"]], claims=r["n"])
                            for r in rr["unconfirmed_reason_by_side"] if r["side"] == "contradicted"])

mr = load("evaluation_results_v3", "external", "arastance_manual_reading.json")
MN = {"evidence_beyond_400_chars": "الدليل بعد أول 400 حرف", "strict_on_peripheral_detail": "تشدد في تفصيل ثانوي",
      "strict_on_actor_or_attribution": "تشدد في الجهة أو النسبة", "ambiguous_claim_or_label": "ادعاء أو تسمية تحتمل قراءتين",
      "model_misread": "خطأ قراءة من النموذج", "reported_not_endorsed": "مقال تفنيد يكرّر الشائعة فعُدّ تأكيداً"}
reading = []
for grp, kind in (("agree_not_verified_sample", "مدعوم لم يوثّقه (عينة)"), ("disagree_verified_all", "متناقض وثّقه (كلها)")):
    for cat, v in mr[grp].items():
        reading.append(dict(key=cat, group=kind, cause=MN[cat], cases=len(v["ids"])))
write("arastance_reading", reading)

steps = load("evaluation_results_v3", "dashboard_data_v2", "steps.json")
for s in steps:
    if s["step"] == 15:
        s.update(status="منجز", files="run_external_v3.py → external/*.json")
steps += [dict(step=17, area="تجميع AraStance بالنص", what="12 ادعاءً مكرراً جُمعت بنصها في فترات الثقة", files="analyze_external_v3.py", status="منجز"),
          dict(step=18, area="أسباب الرفض", what="هل يرفض النظام المتناقض لأنه رأى تناقضاً أم لأنه لم يجد تأكيداً؟", files="analyze_rejection_reasons_v3.py", status="منجز"),
          dict(step=19, area="مراجعة أخطاء AraStance", what="فرز آلي لموقع الدليل ثم قراءة يدوية لـ24 حالة", files="analyze_arastance_errors.py، arastance_manual_reading.json", status="بانتظار مراجعة الباحث")]
write("steps", steps)
