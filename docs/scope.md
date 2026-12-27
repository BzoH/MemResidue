# Scope of the evidence

This is a reduced working tree for private review. The [paper](../paper/MemResidue.pdf) describes the original submission materials, including a larger revision addendum. The table below distinguishes the analyses supported here from the additional claims in the PDF. Original submissions are retained separately.

| Analysis | Available here | Interpretation |
|---|---|---|
| Main table | 191 tasks, settings, prompt inventory, code, 3,437 indicator rows and 36 group summaries | Seven indicators per row were checked against the stored July outputs and official rejudgments. The offline script independently checks five derived metrics for each model and track. |
| P · repeated histories | [Ten archived track means](review/history_arithmetic.csv), explicitly flagged for review | They reproduce the reported arithmetic. The source table matches a historical simulation byte for byte. These numbers cannot establish that five fresh histories were generated. |
| S · evaluator agreement | The original paper describes the protocol. Individual ratings are excluded. | Both the semantic and behavior score files, including the H1–H3 labels, match historical simulation outputs byte for byte. An independent collection record and the merge history are needed before using these as human validation. |
| Q, R, T, U and W | Protocol material and some reference adapters | Several saved scores or fields overlap with earlier design files. The overlaps vary by analysis. These extensions remain outside the verified main table. |
| V · vote reanalysis | Paper description | Recomputing it requires the underlying votes. |

## Main data lineage

The main score file retains the original binary fields from the archived `issue04/inputs/case_level_metrics.csv`. Its SHA-256 is `5565060774acebe7f0cbca5ef0255dd16a605d339fcf3de4cf34748a8f56d363`. The [reference summary](../MemResidue_Code_Data/data/main_lifecycle/main_actor_track_core_metrics.csv) retains the model, track, denominator and the five metrics supported by those indicators. The [settings](../MemResidue_Code_Data/configs/final_parameters.json) clarify the timing of the single provider-filtered request.

## Appendix P arithmetic

The archive averaged model estimates within each run. The [review CSV](review/history_arithmetic.csv) retains those panel means for each track. Using the sample standard deviation across five values gives 11.94 ± 0.69 percentage points for Answer and 6.11 ± 1.23 for Execution. The optional arithmetic check verifies only these summaries. The ten values cannot recover the original case-level intervals or establish run independence.

Raw hosted conversations, original rating forms, environment logs, model weights, and internal working files are excluded from this snapshot. A broader release would require reconciliation of appendix evidence with the original collection records and the paper's availability statements.
