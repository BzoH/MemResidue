# E1 companion files

Current construction inputs and input-level retrieval diagnostics are in `expanded_pool/`; the original retrieval implementation is in `protocol/`. The numerical tables in this module contain only the expanded reference (`system_id=flat`). Final system-extension results are in `../E03_memory_systems/`; context/tag rollback results are in `../E05_context_tag_rollback/`.

- Original/expanded comparison summary: [E1_original_expanded_summary.csv](E1_original_expanded_summary.csv)
- Retrieval protocol: [retrieval_config.json](protocol/retrieval_config.json)
- Original retrieval implementation: [retriever.py](protocol/retriever.py)
- Case-level numerical records: [E1_history.csv](shared_case_data/E1_history.csv)
- Case-level numerical records: [E1_artifact.csv](shared_case_data/E1_artifact.csv)
- Case-level numerical records: [E1_semantic.csv](shared_case_data/E1_semantic.csv)
- Case-level numerical records: [E1_behavior.csv](shared_case_data/E1_behavior.csv)
- Case-level numerical records: [case_manifest.csv](shared_case_data/case_manifest.csv)
- Expanded-reference results (system_id=flat): [joint_metrics.csv](tables/joint_metrics.csv)
- Expanded-reference results (system_id=flat): [joint_metrics_by_model.csv](tables/joint_metrics_by_model.csv)
- Expanded-reference results (system_id=flat): [case_readouts.csv](tables/case_readouts.csv)
- Expanded pool and original-method diagnostics: [expanded_cases.jsonl](expanded_pool/expanded_cases.jsonl)
- Expanded pool and original-method diagnostics: [pool_membership.csv](expanded_pool/pool_membership.csv)
- Expanded pool and original-method diagnostics: [pool_composition.csv](expanded_pool/pool_composition.csv)
- Expanded pool and original-method diagnostics: [donor_registry.csv](expanded_pool/donor_registry.csv)
- Expanded pool and original-method diagnostics: [initial_pool_query_scores.csv](expanded_pool/initial_pool_query_scores.csv)
- Expanded pool and original-method diagnostics: [retrieval_config.json](expanded_pool/retrieval_config.json)
- Expanded pool and original-method diagnostics: [construction_examples.json](expanded_pool/construction_examples.json)
- Expanded pool and original-method diagnostics: [DATA_GUIDE.md](expanded_pool/DATA_GUIDE.md)
- Expanded pool and original-method diagnostics: [recompute_initial_scores.py](expanded_pool/scripts/recompute_initial_scores.py)

- Initial selections joined to histories: [initial_selection_by_history.csv](expanded_pool/initial_selection_by_history.csv)
- Selected initial memory items and scores: [initial_selected_items.csv](expanded_pool/initial_selected_items.csv)

These initial-pool diagnostics use the original retrieval function on the case inputs. Their history IDs bind the source-text exposure flag shared by E02, E03 reference histories, and E04. This initial-source flag is separate from Task-2 G1 Hit@3.
