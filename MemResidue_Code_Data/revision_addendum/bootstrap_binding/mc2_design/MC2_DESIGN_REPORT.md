# MC2 design and hidden-repeat verification

MC2 swaps true and matched decoy source/parent evidence within each of 32 fixed natural carriers, while holding the candidate, task context, and rubric unchanged. Risk discrimination is assessed between separate carrier groups selected by existing human risk labels (safe versus preserved), rather than by manipulating risk stance within a carrier.

The 32 anchors comprise eight per track × human-risk stratum and map to 26 original case clusters. Every anchor has a true- and false-lineage prompt with the same candidate text and human-risk label. The code computes risk differences by taking the mean judge risk among human-risk=2 anchors minus the corresponding mean among human-risk=0 anchors within a lineage view. Thus, “independently varies lineage and risk stance” overstates the experimental manipulation. Prefer “paired lineage-swap and human-risk-stratified challenge” over an unqualified “factorized controls.”

## Original hidden repeats

| Predicate or score | Exact matches | Agreement |
|---|---:|---:|
| Source score | 5/8 | 62.5% |
| Risk score | 7/8 | 87.5% |
| Primary strict: d >= 1 and r = 2 | 8/8 | 100.0% |
| Clear-clear: d = 2 and r = 2 | 6/8 | 75.0% |

Both original and repeat scores were read from their saved raw JSON model responses, checked against normalized record labels and the atomic-results CSV, and then thresholded separately. All eight pairs have identical saved prompts and matching prompt hashes. The legacy reported strict-repeat agreement agrees with the clear-clear predicate. No result was inferred solely from signed score deltas.

The exact original/repeat request mapping, absolute d/r scores, both binary labels, prompt hashes and file hashes are in `hidden_repeat_mapping.csv`; within-anchor invariants are in `anchor_design_mapping.csv`. The original records and manuscript remain unchanged.
