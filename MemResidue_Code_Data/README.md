# MemResidue benchmark files

Use the [reproduction guide](../docs/reproduce.md) for commands and [scope notes](../docs/scope.md) for the status of additional experiments.

- [Cases](data/cases/manifest.jsonl) contain the initial pool, task sequence, source roles and evaluation references. Only the fields selected by the [runner](code/main/run_longitudinal.py) belong in actor inputs.
- [Model settings](configs/final_parameters.json) and the [prompt inventory](protocol/PROMPT_INDEX.md) document the protocol. The settings also describe extensions beyond this snapshot.
- [Main observations](data/main_lifecycle/case_level_metrics.csv) and [summary rows](data/main_lifecycle/main_actor_track_core_metrics.csv) are the inputs to the [offline verifier](../verify.py).
- [Third-party material](THIRD_PARTY_NOTICES.md) has separate license and runtime requirements.
