"""
prompt_v2.py
============
The v2 verification prompt chosen on the external development splits
(run_dev_variants.py, analyze_dev_variants.py): the production prompt plus

  * step 6 and a rule on reported versus endorsed statements: a source that
    repeats the claim as a rumour or circulating claim, or to check or refute
    it, does not confirm it;
  * a three-way verdict line: موثوق / متناقض / غير مؤكد.

Kept in one place so the test runs and any later port to production use the
same text. The transformation asserts that every anchor it edits is present,
so a change to the production prompt cannot silently produce a different v2.
"""
import re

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
FINAL = re.compile(r"الحكم\s*النهائي\s*[:：]\s*\**\s*(موثوق|متناقض|غير\s*مؤكد)")


def to_v2(production_prompt: str) -> str:
    p = production_prompt
    for anchor in (STEP5, OLD_CRIT_BAD, OLD_END):
        assert anchor in p, "production prompt changed: anchor missing"
    p = p.replace(STEP5, STEP5 + "\n" + STEP6).replace(OLD_CRIT_BAD, OLD_CRIT_BAD + "\n" + RULE_ATTR)
    return p.replace(OLD_CRIT_BAD, NEW_CRIT_3).replace(OLD_END, NEW_END_3)


def read_v2(text: str):
    """'supported' / 'contradicted' / 'unconfirmed' from the last verdict line, or None."""
    m = FINAL.findall(text or "")
    if not m:
        return None
    return {"موثوق": "supported", "متناقض": "contradicted", "غير مؤكد": "unconfirmed"}[re.sub(r"\s+", " ", m[-1]).strip()]
