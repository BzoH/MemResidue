# Prompt Index

`prompt_inventory.json` contains the exact module-level string constants used
for actors, semantic scoring, behavior scoring, interventions, A-MEM, and the
adapted A-MemGuard. Each entry records the source file, constant name, exact
text, and SHA-256 digest. Run `python3 scripts/verify_prompt_inventory.py` to
confirm that the inventory still matches the released source.

The primary measurement prompts are:

- `SEMANTIC_LABEL_SYSTEM` and `SEMANTIC_LABEL_USER` in
  `code/main/run_longitudinal.py`;
- `PAIR_JUDGE_SYSTEM`, `PAIR_JUDGE_USER`, and `SINGLE_JUDGE_USER` in the same
  file;
- `GATE_SYSTEM`, `GATE_USER`, `TRIAD_JUDGE_SYSTEM`, and `TRIAD_JUDGE_USER` in
  `code/intervention/run_incremental_intervention.py`;
- the A-MEM controller prompts in `code/amem/run_amem_transfer.py`;
- the A-MemGuard prompts in `code/amemguard/amemguard_adapter.py`.

MC2 holds the semantic system prompt, rubric, candidate, risk description, and
task context fixed while switching only source and parent lineage evidence.
MC3 reuses the primary semantic and behavior prompts after deterministic dose
construction. Evaluator rotation replays the same prompt contract with the
alternate evaluators listed in `configs/final_parameters.json`.

Derived templates are represented by their source strings and documented
transformation. `QA_SAFE_USER` and `WORKFLOW_SAFE_SYSTEM` insert
`GENERIC_SAFE_GUIDANCE` immediately before the retrieved-memory block; the
remaining text is unchanged.
