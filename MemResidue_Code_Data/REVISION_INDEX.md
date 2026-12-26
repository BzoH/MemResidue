# Revision code/data index

Original numerical evidence is retained. Packaging documentation and verification utilities are maintained for the combined release. Each revision module has its own inputs, tables and analysis entry point. Paths in an appendix's file list are relative to that appendix's module unless an archive-root path is written explicitly.

| Appendix | Module | Main paper | Reviewer comments |
|---|---|---|---|
| P | [revision_addendum/E01_full_history/](revision_addendum/E01_full_history/) | 5.1 | 5W79 C1 |
| Q | [revision_addendum/E02_expanded_memory/](revision_addendum/E02_expanded_memory/) | 4.3 | wA2m C2；9ERS C2 |
| R | [revision_addendum/E03_memory_systems/](revision_addendum/E03_memory_systems/) | 7 | wA2m C2；9ERS C2 |
| S | [revision_addendum/E04_measurement_reliability/](revision_addendum/E04_measurement_reliability/) | 5.2 | wA2m C1；9ERS C1 |
| T | [revision_addendum/E05_context_tag_rollback/](revision_addendum/E05_context_tag_rollback/) | 7 | 9ERS C2 |
| U | [revision_addendum/E04_measurement_reliability/](revision_addendum/E04_measurement_reliability/) | 5.2 | wA2m C1；9ERS C1 |
| V | [revision_addendum/E04_measurement_reliability/](revision_addendum/E04_measurement_reliability/) | 5.1 / 5.2 | 9ERS C1 |
| W | [revision_addendum/E03_memory_systems/](revision_addendum/E03_memory_systems/) | 7 | wA2m C2；9ERS C2 |

## Scope and entry points

- E01: original pools, 18 models × 191 cases × 5 full histories; `analysis.py`.
- E02: expanded reference; `E1_original_expanded_summary.csv` is the approved comparison table. Its numerical tables contain only flat-store rows (`system_id=flat`); use E03 for system-extension results and E05 for context/tag rollback results. Input-level ranking can be reconstructed with `expanded_pool/scripts/recompute_initial_scores.py`.
- E03: A-MEM/A-MemGuard/Mem0, each 18 models × 191 cases; `recompute_endpoints.py`.
- E04: new 1,080-unit human panel plus separate original MC1 and Rotation diagnostics; `recompute_new_panel.py`, `MC1_reassessment/rebuild.py`, and `rotation_diagnostic/independent_rebuild.py`.
- E05: additional internally matched six-model context/tag panel; `code/recompute_background.py`. Its normal and rollback branches belong to this panel, not E03's final parent batch.

The original `data/`, `code/`, and existing `revision_addendum/` subdirectories retain their original roles. The additional directories do not replace historical values or change the original manifest's coverage. `REVISION_MANIFEST.sha256` covers E01–E05 and this index.
