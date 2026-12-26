# Code and data map

This module contains local copies of all data and tables used by its manuscript fragments. All paths below are relative to this directory.

| Location | Contents |
| --- | --- |
| data/E2_history.csv | A-MEM and A-MemGuard model-case histories, paired stage readouts and status |
| data/E2_artifact.csv; E2_semantic.csv; E2_behavior.csv | Artifact identities, ordinal semantic labels and behavioral scores |
| data/E2_retrieval.csv; E2_retrieval_items.csv; E2_memory_updates.csv | Retrieved candidates, exposure masks and metadata changes |
| data/expanded_cases.jsonl; pool_membership.csv; pool_composition.csv | Full case pools, memory texts, memberships and counts |
| data/background_scores.csv | Existing later-stage background relevance values; A-MEM Task-1 content scores are indexed separately below |
| data/amem_initial_content_diagnostics.csv | A-MEM initial-pool content scores, content ranks, and selected ranks |
| data/amem_initial_note_links.csv | Initial content-neighbor links used by A-MEM Task-1 selection |
| data/mem0/history.csv | 3,438 Mem0 model-case histories |
| data/mem0/record_scores.csv; semantic.csv | Every changed record's labels and derived set scores |
| data/mem0/events.csv; operations.csv | Record IDs, operation types, version identifiers and transaction summaries |
| data/mem0/retrieval.csv; retrieval_items.csv | Visible pool counts, ordered retrieved records and versions |
| summary.csv; by_model.csv | Model-equal aggregate estimates, intervals, denominators and model results |
| case_readouts.csv | Derived per-case endpoints for all systems and the expanded reference |
| mem0_operation_case_readouts.csv | Per-case UPDATE activity and strict residue derived from UPDATE-record scores |
| reference/ | Frozen expanded-reference histories and summary |
| recompute_endpoints.py | Recompute primary endpoint means and paired case-cluster intervals |

Run `python3 recompute_endpoints.py` from any working directory. It reads the case table and reports the three extension systems; it does not generate or overwrite input records. All rates use equal model weights, with endpoint-specific missingness. A-MemGuard Formation shares the expanded-reference G1, and reuses the exact frozen reference interval after checking the point estimate. Original source transcripts are excluded from later retrieval by protocol. Mem0 retrieval uses a numerical ranking proxy; operation types and version identifiers in events.csv link to ordinal labels in record_scores.csv.

Task-1 selection visits content-ranked candidates and their visible linked neighbors within the three-item budget. `rank` denotes selection order; `dense_rank` denotes content rank. `target_rank` lists the selected items first, followed by the remaining content order. Linked selections need not have monotonically decreasing content scores. `retrieval_source`, `via_memory_id`, and `dense_rank` are populated for the Task-1 A-MEM rows; later-stage rows retain their existing numerical ranking records. `E2_fixed_carrier_diagnostics.csv` reports the same fixed initial content/link state with and without background items. Source ingestion precedes Task 1; `task1_source_exposed` specifically records source-text retrieval, not absence of source-related information from every metadata field.

For flat-reference metrics shared with E02, `summary.csv` reuses the estimates, denominators and intervals in `../E02_expanded_memory/tables/joint_metrics.csv`. System-extension estimates remain in this module.
