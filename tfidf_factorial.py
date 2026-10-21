"""
tfidf_factorial.py
==================
Isolates WHY the TF-IDF baseline collapsed from 92.08% F1 (original held-out
evaluation) to 27.88% F1 (clean re-evaluation).

Three things changed at once between evaluate_heldout.py and reeval_clean.py:
  (A) test set:      original 2,290 (contains near-duplicate leakage)
                     -> clean 2,234 (leaked items removed)
  (B) IDF fitting:   KB only (correct, inductive)
                     -> KB+test combined (transductive; uses test statistics)
  (C) max_features:  50,000 -> 30,000

This script runs a 2x2 factorial over (A) x (B) with max_features held fixed,
so each effect can be attributed separately. A third check varies (C).

Everything uses sklearn TfidfVectorizer (matching the ORIGINAL implementation)
so the comparison is not confounded by the hand-rolled TF-IDF in reeval_clean.py.

Writes evaluation_results_tfidf_factorial/. Touches no existing results.
"""
import os, sys, json, time, datetime
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

CANDIDATE_PATHS = [
    "<path-to-local-file>",
    "<path-to-local-file>",
    "<path-to-local-file>",
]
OUTPUT_DIR  = "evaluation_results_tfidf_factorial"
CLEAN_DIR   = "evaluation_results_clean"
RANDOM_SEED = 42
TRAIN_RATIO = 0.80

os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASET_PATH = next((p for p in CANDIDATE_PATHS if os.path.exists(p)), None)
if DATASET_PATH is None:
    sys.exit("ERROR: dataset not found")


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    TP = int(((y_pred == 1) & (y_true == 1)).sum())
    TN = int(((y_pred == 0) & (y_true == 0)).sum())
    FP = int(((y_pred == 1) & (y_true == 0)).sum())
    FN = int(((y_pred == 0) & (y_true == 1)).sum())
    acc  = (TP + TN) / max(len(y_true), 1)
    prec = TP / max(TP + FP, 1)
    rec  = TP / max(TP + FN, 1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"TP": TP, "TN": TN, "FP": FP, "FN": FN,
            "accuracy": round(acc*100, 2), "precision": round(prec*100, 2),
            "recall": round(rec*100, 2), "f1": round(f1*100, 2)}


def find_best_threshold(y_true, scores, lo=0.05, hi=0.99, step=0.01):
    y_true = np.asarray(y_true, dtype=int)
    best_f1, best_t = 0.0, 0.0
    for t in np.arange(lo, hi, step):
        y_pred = (scores >= t).astype(int)
        TP = int(((y_pred == 1) & (y_true == 1)).sum())
        FP = int(((y_pred == 1) & (y_true == 0)).sum())
        FN = int(((y_pred == 0) & (y_true == 1)).sum())
        prec = TP / max(TP + FP, 1)
        rec  = TP / max(TP + FN, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-12)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return round(best_t, 2)


def make_text(row):
    return f"{str(row.get('title','') or '')} {str(row.get('content','') or '')[:512]}"


def run_cell(kb_texts, test_texts, y_true, fit_on, max_features):
    """fit_on: 'kb' (inductive) or 'kb+test' (transductive)."""
    vec = TfidfVectorizer(max_features=max_features, sublinear_tf=True)
    if fit_on == "kb":
        kb_m = vec.fit_transform(kb_texts)
        test_m = vec.transform(test_texts)
    else:
        vec.fit(kb_texts + test_texts)
        kb_m = vec.transform(kb_texts)
        test_m = vec.transform(test_texts)

    kb_n = normalize(kb_m, norm="l2")
    test_n = normalize(test_m, norm="l2")

    # chunked max-similarity against KB
    sims = np.zeros(test_n.shape[0], dtype=np.float32)
    CHUNK = 256
    for s in range(0, test_n.shape[0], CHUNK):
        e = min(s + CHUNK, test_n.shape[0])
        block = (test_n[s:e] @ kb_n.T).toarray()
        sims[s:e] = block.max(axis=1)

    t = find_best_threshold(y_true, sims)
    res = compute_metrics(y_true, (sims >= t).astype(int))
    res["threshold"] = t
    return res


def main():
    t0 = time.time()
    print("=" * 70)
    print("  TF-IDF FACTORIAL: isolating leakage-removal vs IDF-fitting effects")
    print("=" * 70)

    df = pd.read_csv(DATASET_PATH)
    df_real = df[df["label"] == 1].reset_index(drop=True)
    df_fake = df[df["label"] == 0].reset_index(drop=True)

    np.random.seed(RANDOM_SEED)
    real_idx = np.random.permutation(len(df_real))
    split_point = int(len(df_real) * TRAIN_RATIO)
    df_kb = df_real.iloc[real_idx[:split_point]].reset_index(drop=True)
    df_test_real = df_real.iloc[real_idx[split_point:]].reset_index(drop=True)

    # ORIGINAL test set (as in evaluate_heldout.py): held-out real + all fake
    df_test_orig = pd.concat([df_test_real, df_fake], ignore_index=True)
    df_test_orig = df_test_orig.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    # CLEAN test set (as produced by clean_split.py)
    clean_test = pd.read_json(os.path.join(CLEAN_DIR, "clean_test_set.json"))

    kb_texts = [make_text(r) for _, r in df_kb.iterrows()]
    orig_texts = [make_text(r) for _, r in df_test_orig.iterrows()]
    clean_texts = [make_text(r) for _, r in clean_test.iterrows()]

    y_orig = df_test_orig["label"].values
    y_clean = clean_test["label"].values

    print(f"\n  KB:            {len(kb_texts)}")
    print(f"  Test ORIGINAL: {len(orig_texts)} (leaked)")
    print(f"  Test CLEAN:    {len(clean_texts)}")

    cells = []
    for test_name, texts, y in [("original", orig_texts, y_orig),
                                 ("clean", clean_texts, y_clean)]:
        for fit_on in ["kb", "kb+test"]:
            print(f"\n  -> test={test_name:<9} idf_fit={fit_on:<8} max_features=50000 ...")
            r = run_cell(kb_texts, texts, y, fit_on, 50000)
            r.update({"test_set": test_name, "idf_fit": fit_on, "max_features": 50000})
            cells.append(r)
            print(f"     theta={r['threshold']}  Acc={r['accuracy']}%  "
                  f"Prec={r['precision']}%  Rec={r['recall']}%  F1={r['f1']}%")

    # extra: does max_features matter? (clean + kb-only, 30k vs 50k)
    print(f"\n  -> [check] test=clean idf_fit=kb max_features=30000 ...")
    r30 = run_cell(kb_texts, clean_texts, y_clean, "kb", 30000)
    r30.update({"test_set": "clean", "idf_fit": "kb", "max_features": 30000})
    cells.append(r30)
    print(f"     theta={r30['threshold']}  Acc={r30['accuracy']}%  F1={r30['f1']}%")

    # ── summary ──
    def get(test_set, fit_on, mf=50000):
        return next(c for c in cells if c["test_set"] == test_set
                    and c["idf_fit"] == fit_on and c["max_features"] == mf)

    a = get("original", "kb")      # baseline: what the paper originally reported
    b = get("clean", "kb")         # leakage removed only
    c = get("original", "kb+test") # idf change only
    d = get("clean", "kb+test")    # both (what reeval_clean.py effectively did)

    print("\n" + "=" * 70)
    print("  FACTORIAL SUMMARY (F1 %)")
    print("=" * 70)
    print(f"  {'':<26}{'IDF on KB only':>18}{'IDF on KB+test':>18}")
    print(f"  {'ORIGINAL test (leaked)':<26}{a['f1']:>18}{c['f1']:>18}")
    print(f"  {'CLEAN test':<26}{b['f1']:>18}{d['f1']:>18}")
    print()
    print(f"  Effect of leakage removal alone : {a['f1']} -> {b['f1']}  "
          f"({b['f1']-a['f1']:+.2f} pp)")
    print(f"  Effect of IDF fitting alone     : {a['f1']} -> {c['f1']}  "
          f"({c['f1']-a['f1']:+.2f} pp)")
    print(f"  Both combined                   : {a['f1']} -> {d['f1']}  "
          f"({d['f1']-a['f1']:+.2f} pp)")
    print(f"  max_features 50k -> 30k (clean, kb-only): {b['f1']} -> {r30['f1']}  "
          f"({r30['f1']-b['f1']:+.2f} pp)")

    out = {
        "metadata": {
            "date": str(datetime.datetime.now()),
            "dataset": DATASET_PATH,
            "kb_size": len(kb_texts),
            "test_original_size": len(orig_texts),
            "test_clean_size": len(clean_texts),
            "implementation": "sklearn TfidfVectorizer (matches evaluate_heldout.py)",
            "purpose": "separate leakage-removal effect from IDF-fitting effect",
            "runtime_seconds": round(time.time() - t0, 1),
        },
        "cells": cells,
        "effects_f1": {
            "baseline_original_kbonly": a["f1"],
            "leakage_removal_only": b["f1"],
            "idf_fitting_only": c["f1"],
            "both": d["f1"],
            "delta_leakage_only_pp": round(b["f1"] - a["f1"], 2),
            "delta_idf_only_pp": round(c["f1"] - a["f1"], 2),
            "delta_both_pp": round(d["f1"] - a["f1"], 2),
        },
    }
    path = os.path.join(OUTPUT_DIR, "tfidf_factorial_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    pd.DataFrame(cells).to_csv(
        os.path.join(OUTPUT_DIR, "tfidf_factorial_cells.csv"),
        index=False, encoding="utf-8-sig")
    print(f"\n  Saved: {path}")
    print(f"  Total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
