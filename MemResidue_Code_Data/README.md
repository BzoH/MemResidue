# MemResidue benchmark files

The [reproduction guide](../docs/reproduce.md) covers the main results and local task setup.

- [Cases](data/cases/manifest.jsonl) contain the initial pool, task sequence, source roles and evaluation references. Only the fields selected by the [runner](code/main/run_longitudinal.py) belong in actor inputs.
- [Model settings](configs/final_parameters.json) and the [prompt inventory](protocol/PROMPT_INDEX.md) document the protocol. The settings also describe extensions beyond the main evaluation.
- [Main observations](data/main_lifecycle/case_level_metrics.csv) and [summary rows](data/main_lifecycle/main_actor_track_core_metrics.csv) are the inputs to the [offline verifier](../verify.py).
- [Third-party material](THIRD_PARTY_NOTICES.md) has separate license and runtime requirements.
