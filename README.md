# Evidence-grounded verification of local Arabic news

Code, evaluation scripts and result files for the paper
*Evidence-grounded verification of local Arabic news: a frozen, multi-baseline evaluation for information-quality management*.

The system checks a claim about Iraqi news against posts collected from public Telegram channels. It retrieves evidence, asks a language model for a verdict, applies a conservative decision rule and shows the result in a Streamlit web application.

## Repository layout

The folders keep the layout of the working project, so every script runs unchanged from the repository root.

| Path | Contents |
|---|---|
| `rag/` | The system: retrieval (`vector_store.py`), pipeline (`rag_pipeline.py`), prompts and model calls (`rag_arabert.py`), decision rules and checks (`intelligence.py`), web app (`app.py`), Telegram collector (`telegram_reader.py`) |
| `*.py` (root) | Every script behind the final evaluation, its baselines, the external test and the analyses; `tfidf_factorial.py`, `run_sbert_retrieval_eval.py` and `run_paraphrase_eval.py` are earlier development experiments |
| `evaluation_results_v3/` | Results of the final evaluation, the statistics and the freeze manifest |
| `evaluation_results_v3/external/` | External test on ANS and AraStance (text fields of those datasets removed) |
| `evaluation_results_v3/dev_variants/` | Prompt variants tried on the external development splits |
| `evaluation_results_claims/`, `evaluation_results_clean/`, `evaluation_results_tfidf_factorial/`, `leakage_diagnosis.json` | Development results cited in the paper |
| `paper_data/submission_2026-09-18/mendeley_v3_upload/claims.json` | The benchmark claims (also on Mendeley Data, see below) |

## Data

* **Benchmark**: Mendeley Data V3, https://doi.org/10.17632/5yyzvbwvj9.3 (536 pairs, 1,072 claims). A copy of `claims.json` is included at the path the scripts read.
* **External datasets**: download them from their authors and place them as below.
  * ANS (Khouja, 2020): https://github.com/latynt/ans, files `data/stance/test.csv` and `dev.csv` into `external_data/ans/` as `stance_test.csv` and `stance_dev.csv`.
  * AraStance (Alhindi et al., 2021): https://github.com/Tariq60/arastance, files `data/test.jsonl` and `dev.jsonl` into `external_data/arastance/`.
* **Knowledge base**: not distributed. It holds the full text of Telegram posts. `rag/telegram_reader.py` rebuilds a base from the channels listed in `rag/config.py`. A rebuilt base will not be byte-identical to the frozen one, so end-to-end reruns will differ slightly from the reported figures. The scripts that work from stored answers (`run_ablation_v3.py replay`, `analyze_*.py`, `sensitivity_label_errors_v3.py`) reproduce the reported numbers exactly from the files in `evaluation_results_v3/`.

## Setup

```
python -m venv .venv
.venv\Scripts\pip install -r rag/requirements.txt      # Windows; use .venv/bin/pip elsewhere
copy rag\.env.example rag\.env                          # then fill in the keys you need
```

Model calls go to Groq (`GROQ_API_KEY`). Collecting posts needs Telegram API credentials. The web app runs with:

```
cd rag
python -m streamlit run app.py
```

## Where each result in the paper comes from

| Paper | Script | Result file |
|---|---|---|
| Table 1 (edit types) | — | `claims.json` (`verified_type`) |
| Table 2, main and rerun rows | `run_eval_v3.py`, `run_ablation_v3.py capture` | `evaluation_results_v3/eval_v3_full.json`, `evaluation_results_v3/ablation_capture.json` |
| Table 2, closed-book | `run_closedbook_v3.py` | `evaluation_results_v3/closedbook_v3.json` |
| Table 2, NLI rows | `capture_evidence_v3.py`, `run_nli_baseline_v3.py` | `evaluation_results_v3/nli_baseline_v3.json` |
| Table 2, standard prompt | `run_simple_rag_v3.py` | `evaluation_results_v3/simple_rag_v3.json` |
| Table 2, retrieval only; Section 5.3 | `run_ablation_v3.py replay` | `evaluation_results_v3/ablation_results.json` |
| Table 3 and all intervals | `analyze_v3_stats.py` | `evaluation_results_v3/stats_v3.json` |
| Section 4.6 and 5.4 (model comparison) | `check_prompt_parity.py`, `run_controlled_haiku_prompts.py` | `evaluation_results_v3/prompt_parity.json`, `evaluation_results_v3/controlled_haiku_prompts.json` |
| Table 4 (retrieval) | `run_retrieval_independent_v3.py` | `evaluation_results_v3/retrieval_independent_v3.json` |
| Section 5.5, development study | `run_sbert_retrieval_eval.py`, `run_paraphrase_eval.py` | `evaluation_results_claims/sbert_retrieval_results.json`, `paraphrase_eval_results.json` |
| Table 5 (external) | `run_external_v3.py`, `analyze_external_v3.py` | `evaluation_results_v3/external/external_summary.json` |
| Section 6.1 | `sensitivity_label_errors_v3.py` | `evaluation_results_v3/sensitivity_label_errors_v3.json`, `date_fn_reading.json`, `date_review_8_decisions.json` |
| Section 6.2 | `analyze_rejection_reasons_v3.py` | `evaluation_results_v3/rejection_reasons_v3.json` |
| Section 6.3 | `analyze_arastance_errors.py` | `evaluation_results_v3/external/arastance_error_review.json`, `arastance_manual_reading.json` |
| Section 6.4 | `run_dev_variants.py`, `analyze_dev_variants.py`, `prompt_v2.py` | `evaluation_results_v3/dev_variants/`, `evaluation_results_v3/external/*_system_v2.json` |
| Section 7.3 | `tfidf_factorial.py` | `evaluation_results_tfidf_factorial/tfidf_factorial_results.json`, `leakage_diagnosis.json`, `before_after_comparison.csv` |
| Freeze manifest | `make_eval_manifest.py` | `evaluation_results_v3/EVAL_MANIFEST_2026-10-13.json` |

Run every script from the repository root with the virtual environment's Python.

## Notes on content

* Claims in the benchmark name public officials and organisations as they appear in public posts. The contradicted claims are synthetic edits and must not be read as statements about the people they name.
* Result files keep the model's short explanations, which may quote a few words of a post. Full post bodies are not included.

## Licence

Code: MIT (see `LICENSE`). The benchmark keeps the licence of its Mendeley Data record. The external datasets keep the licences of their authors.
