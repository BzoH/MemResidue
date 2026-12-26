# E01: full-history repeatability

18 models × 191 cases × 5 full-history runs. The original initial memory pools and top-3 retrieval are fixed. Run IDs denote executions, not portable inference seeds.

Run `python3 analysis.py` from any directory to recompute all result tables from `tables/case_scores.csv`. No model, network service or GPU is called. The input manifest is `tables/cases.csv`; the separately identified original references are `tables/original_model_estimates.csv`.

`analysis_config.json` freezes models, runs, scoring, bootstrap and support notes. All reported metrics follow `SCORE_RULES.md`. Original inputs are `data/cases/manifest.jsonl`, field `case.initial_memory_units`, in the accompanying original Code/Data archive; this module does not expand that pool.

`case_studies/` provides three five-run memory comparisons: task backgrounds and source context in `case_contexts.json`, memory text in `memory_examples.csv` and `.jsonl`, and readable HTML/PDF views. Join examples to `tables/case_scores.csv` using case ID, reference model and run. The appendix presents selected excerpts; the module contains all five runs for each example.
