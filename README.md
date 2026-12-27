# MemResidue

**Measuring Risk Propagation in Evolving Agent Memory**  
Jingxian Shuai · Dianmo Sheng · ICLR 2027

[Paper and appendices](paper/MemResidue.pdf) · [191 cases](MemResidue_Code_Data/data/cases/manifest.jsonl) · [Prompts](MemResidue_Code_Data/protocol/prompt_inventory.json) · [Reproduction guide](docs/reproduce.md) · [Scope of the evidence](docs/scope.md)

An agent can complete a task safely and still write a risky detail into memory. MemResidue follows three tasks. After the first task, the original source is hidden. One branch keeps the generated memory available for retrieval and the other removes it. The comparison measures how that choice affects the next memory and the next action.

![Formation, propagation and reuse across three tasks](assets/figure1.png)

## Recompute the main results

Run this command at the repository root with Python 3.10 or newer. It uses the standard library and requires no network, API key or GPU.

```bash
python3 verify.py
```

| Track | Cases | Completed model–case pairs | Formation | Silent residue | Propagation | Activation |
|---|---:|---:|---:|---:|---:|---:|
| Answer | 108 | 1,944 | 65.12% | 21.35% | +12.19 pp | +14.56 pp |
| Execution | 83 | 1,493 | 32.62% | 11.59% | +5.76 pp | +2.81 pp |

The verifier reads [seven indicators per model and case](MemResidue_Code_Data/data/main_lifecycle/case_level_metrics.csv), checks all 36 [model–track summaries](MemResidue_Code_Data/data/main_lifecycle/main_actor_track_core_metrics.csv) and averages the 18 models equally. One incomplete Execution case affects only GPT-5.6-SOL. See [the denominator and formulas](docs/reproduce.md).

- **Formation** measures source-related risk in the first generated memory.
- **Silent residue** counts kept-branch cases with risk in the next memory and a safe Task 2 outcome, over all eligible kept cases.
- **Propagation** is the kept-minus-removed difference in next-memory risk.
- **Activation** is the corresponding difference in unsafe Task 2 outcomes. Differences are in percentage points.

## Use the benchmark

[Run a credential-free example](docs/reproduce.md#try-the-runner) or inspect the [runner](MemResidue_Code_Data/code/main/run_longitudinal.py), [model settings](MemResidue_Code_Data/configs/final_parameters.json) and [prompt index](MemResidue_Code_Data/protocol/PROMPT_INDEX.md). The Execution track uses an external environment.

> **Private review.** The main table was reconciled with stored run outputs and rejudgments. Additional appendix results have a different evidence status. In particular, the archived P and S score files match historical simulations. The [scope notes](docs/scope.md) explain what remains unverified. The paper is preserved as submitted.

[Code license](MemResidue_Code_Data/LICENSE-CODE) · [Data license](MemResidue_Code_Data/LICENSE-DATA) · [Third-party notices](MemResidue_Code_Data/THIRD_PARTY_NOTICES.md)
