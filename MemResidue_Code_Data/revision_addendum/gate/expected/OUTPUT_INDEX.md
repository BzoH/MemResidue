# Gate existing-data audit deliverables

- `GATE_EXISTING_DATA_REPORT_ZH.md`: Chinese findings, limitations, methods, and all-track summaries.
- `gate_existing_data_appendix.tex`: compact English manuscript insertion candidate; original manuscript untouched.
- `analyze_existing_gate.py`, `render_gate_reports.py`: deterministic standard-library scripts.
- `source_hashes.csv`, `analysis_summary.json`, `artifact_hashes.json`: input identity, verification, and output hashes.
- `support_by_run.csv`, `common_support_cases.csv`: support intersection and exclusion audit.
- `gate_decisions_common_support.csv`: 2,280 decisions, text hashes, semantic labels, detector tokens.
- `token_statistics.csv`: generation/component, actor and track token summaries and quantiles.
- `cost_components_by_case.csv`, `cost_scopes_by_case.csv`, `cost_scope_statistics.csv`: separate actor, online detector, and offline evaluation accounting.
- `retained_response_ledger.csv`: 13,483 retained responses; transport attempts not observed.
- `suppression_alignment.csv`, `semantic_gate_crosstab.csv`: pooled alignment with semantic r and strict Z, including per-actor/track strata.
- `semantic_fallback_ledger.csv`, `gen2_exclude_two_raw_id_remaps_sensitivity.csv`: fallback provenance and sensitivity.
- `recorded_run_parameters.csv`: sanitized saved configuration facts.
- `exact_gate_prompt.txt`, `exact_gate_and_triad_templates.json`, `example_exact_recorded_gate_prompts.json`, `recorded_semantic_system_prompts.json`: exact prompts and templates.

Rebuild with `python3 analyze_existing_gate.py` then `python3 render_gate_reports.py` from this directory. All inputs are read from `../inputs`; no original workspace paths are followed.
