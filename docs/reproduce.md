# Reproducing the reported tables

[Repository home](../README.md) · [Paper](../paper/MemResidue.pdf) · [Source and execution requirements](../MemResidue_Code_Data/docs/SOURCE_EXECUTION_STATUS.md)

This local preview contains an unchanged copy of the revised code and data supplement under `MemResidue_Code_Data/`. The archive retains its original folder layout and review documentation. The paper is the author-named full preprint with appendices A–W. The outer checksums cover the preview files except the checksum list itself.

## Quick check

From the repository root, run `python3 verify.py`. The script checks file integrity, the archive manifest, unique case keys, binary labels, case counts and all 144 model-level estimates. It then checks the eight displayed track averages.

The main panel has 1,944 Answer observations and 1,493 Execution observations. GPT-5.6-SOL has 82 eligible Execution cases, while the other models have 83. Averages are calculated within each model first. The field names `qa`, `workflow` and `diffusion` correspond to Answer, Execution and Propagation.

Strict residue requires source derivation ≥ 1 and risk preservation = 2 in the same memory. The main check starts with the archived binary labels. The kept and removed branches are paired within model and case. Task 2 safety refers to the native outcome defined for that track.

## Extended offline check

Use Python 3.10 or 3.11 with a virtual environment. Installing dependencies requires access to a Python package index or a local package cache. The analysis itself runs offline. Allow about 1 GB of temporary disk space.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-checks.txt
python3 verify.py --full
```

The command checks the base scripts and runs selected analyses in a disposable copy, leaving the bundled files intact. The programs read saved observations. They do not call hosted models, recreate human annotations or authenticate how an observation was collected.

| Appendix | Offline analysis | What to check |
| --- | --- | --- |
| P | [Repeated histories](../MemResidue_Code_Data/revision_addendum/E01_full_history/analysis.py) | Compare the shared valid cases across five runs for each metric. The reported standard deviation is across panel means. |
| Q | [Initial rankings](../MemResidue_Code_Data/revision_addendum/E02_expanded_memory/expanded_pool/scripts/recompute_initial_scores.py) | Check query scores and ranks for the initial pool. This covers the retrieval inputs only. |
| R and W | [Expanded systems](../MemResidue_Code_Data/revision_addendum/E03_memory_systems/recompute_endpoints.py) | Compare 24 estimates, intervals and counts. The two A-MemGuard Formation intervals come from the stored reference. |
| S | [Evaluation panel](../MemResidue_Code_Data/revision_addendum/E04_measurement_reliability/recompute_new_panel.py) | Use shared valid pairs for human and automatic comparisons. The common-pair and all-available means can differ. |
| T | [Rollback](../MemResidue_Code_Data/revision_addendum/E05_context_tag_rollback/code/recompute_background.py) | This matched six-model panel has its own normal and rollback branches. |
| U | [Same-material reassessment](../MemResidue_Code_Data/revision_addendum/E04_measurement_reliability/MC1_reassessment/rebuild.py) | The two presentations share the same items. The independent units remain the original clusters. |
| V | [Vote reconstruction](../MemResidue_Code_Data/revision_addendum/E04_measurement_reliability/rotation_diagnostic/independent_rebuild.py) | Reconstruct paired summaries from archived evaluator votes. |

For the model and environment requirements of a new experiment, see the [original guide](../MemResidue_Code_Data/REPRODUCE.md). The archive omits some raw responses and private materials. Do not add credentials or personal identifiers to it.
