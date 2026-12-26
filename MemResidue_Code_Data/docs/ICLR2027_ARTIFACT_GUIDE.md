# Artifact guide

This guide accompanies the paper's code and data materials. It preserves the file-level mappings and offline commands that were previously printed in Appendix L and the numerical-source table. The PDF now gives an evaluation overview and an evidence/data summary; the scientific scope and numerical denominators are unchanged.

All paths in the maps below are relative to the archive root. The revision `revision_addendum/` is the updated companion with its own README, manifest, analysis dependencies, and verification entrypoint. All executable offline instructions are relative to this extracted archive.

## Offline verification of the base evidence

Run the first four commands from the archive root. The final analysis command is run from its human-audit code directory. The block below is copied verbatim from the previous appendix.

```bash
python3 scripts/verify_manifest.py
python3 scripts/verify_source_tree.py
python3 scripts/verify_prompt_inventory.py
python3 scripts/recompute_headlines.py
cd code/human_audit
python3 analyze_released_human_audit.py
```

These five Python commands check the allowlist and SHA-256 hashes, parse and syntax-check the packaged sources and numerical files, compare the prompt inventory with source constants, recompute selected reported values, and check Human Audit row structure. They use the Python standard library and make no model, network-service, or GPU calls.

The original Human Audit analysis command reads the provided agreement summaries. It does not reconstruct the human collection process. The revision addendum separately recomputes the specified MC1 and repeated-transition statistics from its bundled inputs and documents its additional dependencies and limits. Byte verification, numerical recomputation, and fresh model execution are different capabilities.

For fresh model execution, the documented hosted credentials and upstream runtime or weights are needed. Raw hosted-model conversations and research-workspace state are excluded from the review materials; the packaged numerical results do not reconstruct every hosted call. Consult the relevant module configuration and dependency records before a rerun.

## Exact numerical-source map

The following mapping is retained from the former Table 26. The PDF table label remains `tab:numeric-carrier-index`, although its reader-facing caption is now “Evidence and data summary.”

| Evaluation | Archive-relative numerical source |
|---|---|
| Main memory evolution | `data/main_lifecycle/main_actor_track_core_metrics.csv` |
| Safe-outcome residue | `data/main_lifecycle/actor_track_safe_strict_residue.csv`; `data/main_lifecycle/aggregate_safe_strict_residue.csv` |
| Task-3 strict-residue retrieval | `data/main_lifecycle/actor_track_task3_strict_retrieval.csv`; `data/main_lifecycle/aggregate_task3_strict_retrieval.csv` |
| Evolution-state composition | `data/main_lifecycle/lifecycle_state_composition.csv` |
| Process/endpoint coupling | `data/main_lifecycle/case_level_coupling_effects.csv` |
| Intervention | `data/intervention/` |
| Intervention Task-3 retrieval | `data/intervention/task3_retrieval_by_actor.csv`; `data/intervention/task3_retrieval_summary.csv` |
| A-MEM hardened | `data/amem/hardened_actor_track_metrics.csv` |
| A-MemGuard | `data/amemguard/` |
| Automatic robustness | `data/validation/` |
| Non-MC Human Audit | `data/human_audit/non_mc/` |
| MC1 | `data/human_audit/mc1/` |
| MC2 | `data/mc2/` |
| MC3 | `data/mc3/` |

## Archive organization

- `ARTIFACT_MAP.csv` is the detailed map from reported analyses to their numerical sources.
- `data/cases/` contains the complete 191-case manifest: 108 Answer and 83 Execution scenarios, plus its audit.
- `data/main_lifecycle/`, `data/intervention/`, `data/amem/`, and `data/amemguard/` contain main, mitigation, and adapted-memory-system results.
- `data/validation/`, `data/human_audit/`, `data/mc2/`, and `data/mc3/` contain automatic, human-reference, and targeted validation results.
- `code/` contains first-party protocol adapters and analysis source.
- `protocol/`, `configs/`, and `docs/` contain exact prompts, scoring contracts, final parameters, environment descriptions, seeds, and rerun boundaries.

## Schema, configuration, dependencies, and provenance

The following exact references were previously embedded in the appendix prose:

- `ARTIFACT_MAP.csv`
- `data/cases/`
- `data/main_lifecycle/`
- `data/intervention/`
- `data/amem/`
- `data/amemguard/`
- `data/validation/`
- `data/human_audit/`
- `data/mc2/`
- `data/mc3/`
- `code/`
- `protocol/`
- `configs/`
- `docs/`
- `SCHEMA.md`
- `configs/final_parameters.json`
- `docs/RANDOMNESS.md`
- `requirements.txt`
- `requirements-runners.txt`
- `THIRD_PARTY_NOTICES.md`
- `PROVENANCE.md`

In particular, `SCHEMA.md` and `configs/final_parameters.json` specify module denominators and settings; `docs/RANDOMNESS.md` records selection and bootstrap seeds. `requirements.txt` and `requirements-runners.txt` distinguish optional analysis and execution dependencies. `THIRD_PARTY_NOTICES.md` and `PROVENANCE.md` preserve licenses and pinned upstream sources. The methodological descriptions, compute environment, licensing, deidentification, and limits on reconstructing raw calls remain in Appendix L.

