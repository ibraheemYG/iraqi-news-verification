"""
make_date_review_sheet.py
=========================
Builds a review sheet for the 8 source-supported date claims whose model
answer says the claim's date is absent from or different in its source
(evaluation_results_v3/date_fn_reading.json). For each: the claim pair, where
it sits in the annotation sheets (sheet and row #), the source post from the
frozen knowledge base, and the model's full explanation from the rerun, with
a column for the author's decision.

Writes evaluation_results_v3/date_review_8.xlsx (new file).
"""
import io, json, os
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

BASE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(BASE, "evaluation_results_v3")
OUT = os.path.join(V3, "date_review_8.xlsx")
assert not os.path.exists(OUT), "will not overwrite " + OUT

reading = json.load(io.open(os.path.join(V3, "date_fn_reading.json"), encoding="utf-8"))
ids = reading["categories"]["date_in_claim_absent_or_different_in_source"]["pair_ids"]
claims = {p["pair_id"]: p for p in json.load(io.open(os.path.join(
    BASE, "paper_data", "submission_2026-09-18", "mendeley_v3_upload", "claims.json"), encoding="utf-8"))}
ev = {(r["pair_id"], r["side"]): r for r in json.load(io.open(os.path.join(V3, "evidence_v3.json"), encoding="utf-8"))["claims"]}
cap = json.load(io.open(os.path.join(V3, "ablation_capture.json"), encoding="utf-8"))["answers"]
SHEET = {"single": "verify_core_390.xlsx", "A": "verify_blind_A_200.xlsx", "B": "verify_blind_B_200.xlsx"}

wb = Workbook(); ws = wb.active; ws.title = "مراجعة التواريخ"; ws.sheet_view.rightToLeft = True
head = ["#", "رقم الزوج", "ورقة التعليق", "الصف # فيها", "تاريخ نشر المصدر", "الادعاء المدعوم", "الادعاء المتناقض",
        "المنشور المصدر (العنوان والنص)", "تفسير النموذج", "قرارك", "ملاحظات"]
ws.append(head)
for i, pid in enumerate(ids, 1):
    p = claims[pid]; src = ev[(pid, "supported")]["source"] or {}
    text = ("%s\n\n%s" % (src.get("title") or "", src.get("body") or "")).strip()
    ws.append([i, pid, SHEET.get(p["annotation_sheet"], p["annotation_sheet"]), p["annotation_row"], p["source_date"][:16],
               p["claim_supported"], p["claim_contradicted"], text[:3000], (cap["%d|supported" % pid].get("verdict") or ""), "", ""])

dv = DataValidation(type="list", allow_blank=True, formula1='"التسمية صحيحة: المصدر يدعم الادعاء,خطأ: التاريخ في الادعاء يخالف المصدر,خطأ: التاريخ غير مذكور في المصدر,غير متأكد"')
ws.add_data_validation(dv); dv.add("J2:J%d" % (len(ids) + 1))
widths = [4, 9, 22, 9, 16, 45, 45, 70, 60, 34, 30]
for col, w in zip("ABCDEFGHIJK", widths):
    ws.column_dimensions[col].width = w
for c in ws[1]:
    c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="DDE6F0")
for row in ws.iter_rows(min_row=2):
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top")
    row[9].fill = PatternFill("solid", fgColor="FFF4CC")
ws.freeze_panes = "F2"
wb.save(OUT)
print("written:", OUT, "rows", len(ids))
