"""
make_eval_manifest.py
=====================
Freezes a record of what the final V3 evaluation ran on: data, knowledge base,
code, prompts, model and settings, with SHA-256 of every file, and separates
the final evaluation from the development experiments that preceded it.

Reads files only. Writes evaluation_results_v3/EVAL_MANIFEST.json
"""
import datetime, glob, hashlib, io, json, os, sys

BASE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(BASE, "evaluation_results_v3")
OUT = os.path.join(V3, "EVAL_MANIFEST_%s.json" % datetime.date.today().isoformat())


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def entry(rel):
    p = os.path.join(BASE, rel)
    if not os.path.exists(p):
        return {"path": rel, "sha256": "unrecorded (file missing)"}
    st = os.stat(p)
    return {"path": rel, "sha256": sha(p), "bytes": st.st_size,
            "modified": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")}


sys.path.insert(0, os.path.join(BASE, "rag"))
os.chdir(os.path.join(BASE, "rag"))
import constants
import rag_arabert
os.chdir(BASE)

summ = json.load(io.open(os.path.join(V3, "summary_gptoss_full.json"), encoding="utf-8"))["setting"]
manifest = {
    "created": datetime.datetime.now().isoformat(timespec="seconds"),
    "final_evaluation": {
        "claims": entry("paper_data/submission_2026-09-18/mendeley_v3_upload/claims.json"),
        "claims_release": "Mendeley Data V3, doi:10.17632/5yyzvbwvj9.3 (536 pairs, 1,072 claims)",
        "knowledge_base": entry("rag/vectors_sbert_evalfreeze.db"),
        "clock_pinned_to": summ["clock_pinned_to"],
        "clock_source": "mtime of evaluation_results_dataset_v1/captured.json",
        "model": summ["model"], "provider": summ["provider"], "fallback_models": summ["fallback_models"],
        "self_verification": summ["self_verification"],
        "temperature": constants.DEFAULT_LLM_TEMPERATURE, "top_p": constants.DEFAULT_LLM_TOP_P,
        "max_output_tokens": constants.DEFAULT_LLM_MAX_TOKENS,
        "embedding_max_length": constants.EMBEDDING_MAX_LENGTH,
        "retrieval_threshold": constants.DEFAULT_SIM_THRESHOLD, "top_k": constants.DEFAULT_TOP_K,
        "system_instruction_sha256": hashlib.sha256(rag_arabert._SYSTEM_INSTRUCTION.encode()).hexdigest(),
        "memory": "throwaway database per run; cached verdicts never served",
        "runs": {
            "main": {"script": entry("run_eval_v3.py"), "result": entry("evaluation_results_v3/eval_v3_full.json"),
                     "date": summ["date"]},
            "rerun_and_ablation_capture": {"script": entry("run_ablation_v3.py"),
                                           "result": entry("evaluation_results_v3/ablation_capture.json")},
            "ablation_replay": {"result": entry("evaluation_results_v3/ablation_results.json"), "api_calls": 0},
            "closed_book": {"script": entry("run_closedbook_v3.py"), "result": entry("evaluation_results_v3/closedbook_v3.json")},
            "statistics": {"script": entry("analyze_v3_stats.py"), "result": entry("evaluation_results_v3/stats_v3.json")},
            "prompt_parity": {"script": entry("check_prompt_parity.py"), "result": entry("evaluation_results_v3/prompt_parity.json")},
        },
        "reused_results": {
            "claude_haiku_4_5": {"result": entry("evaluation_results_dataset_v1/dataset_v1_verdict_scored.json"),
                                 "prompts": entry("evaluation_results_dataset_v1/captured.json"),
                                 "date": "2026-09-07", "note": "batch run on V1, restricted to the 536 V3 pairs; texts identical"},
        },
        "code": [entry(os.path.relpath(p, BASE).replace("\\", "/")) for p in sorted(glob.glob(os.path.join(BASE, "rag", "*.py")))],
        "code_changes_before_final_run": [
            "rag/constants.py: DEFAULT_LLM_MAX_TOKENS 700 -> 2000 on 2026-10-10 (backup codex_audit/backup/rag/constants.py); "
            "the aborted run at 700 is kept as evaluation_results_v3/eval_v3_full_ABORTED_maxtokens700.json"],
    },
    "added_after_first_freeze": {
        "baselines": {"nli": entry("run_nli_baseline_v3.py"), "nli_result": entry("evaluation_results_v3/nli_baseline_v3.json"),
                      "simple_rag": entry("run_simple_rag_v3.py"), "simple_rag_result": entry("evaluation_results_v3/simple_rag_v3.json"),
                      "evidence": entry("capture_evidence_v3.py"), "evidence_result": entry("evaluation_results_v3/evidence_v3.json"),
                      "controlled_models": entry("run_controlled_haiku_prompts.py"),
                      "controlled_result": entry("evaluation_results_v3/controlled_haiku_prompts.json"),
                      "retrieval_independent": entry("run_retrieval_independent_v3.py"),
                      "retrieval_independent_result": entry("evaluation_results_v3/retrieval_independent_v3.json")},
        "external_test": {"script": entry("run_external_v3.py"), "analysis": entry("analyze_external_v3.py"),
                          "ans_test": entry("external_data/ans/stance_test.csv"), "ans_source": "github.com/latynt/ans, Apache-2.0",
                          "arastance_test": entry("external_data/arastance/test.jsonl"),
                          "arastance_source": "github.com/Tariq60/arastance, no license file (evaluation only, not redistributed)",
                          "results": [entry(os.path.relpath(f, BASE).replace("\\", "/")) for f in sorted(glob.glob(os.path.join(V3, "external", "*.json")))]},
        "error_analysis": [entry("analyze_rejection_reasons_v3.py"), entry("analyze_arastance_errors.py"),
                           entry("evaluation_results_v3/date_fn_reading.json")],
    },
    "development_experiments_not_final": {
        "note": "Used to design the system. Their claims overlap the development of thresholds and weights, so they are "
                "reported as development results, not as the final evaluation.",
        "retrieval_study": [entry("evaluation_results_claims/sbert_retrieval_results.json"),
                            entry("evaluation_results_claims/paraphrase_eval_results.json"),
                            entry("evaluation_results_claims/fusion_sweep_results.json")],
        "retrieval_study_caveat": "49-50 queries; fusion weights chosen by fusion_sweep on the same queries",
        "leakage_study": [entry("evaluation_results_clean/before_after_comparison.csv"),
                          entry("evaluation_results_tfidf_factorial/tfidf_factorial_results.json")],
        "grounding_calibration": entry("evaluation_results_claims/grounding_calibration.json"),
    },
}
json.dump(manifest, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("written:", OUT, "| code files:", len(manifest["final_evaluation"]["code"]))
