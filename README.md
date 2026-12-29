# MemResidue

**Measuring Risk Propagation in Evolving Agent Memory**

Jingxian Shuai · Dianmo Sheng · ICLR 2027

[Preprint (45 pages)](paper/MemResidue.pdf) · [191 cases](MemResidue_Code_Data/data/cases/manifest.jsonl) · [Prompts](MemResidue_Code_Data/protocol/PROMPT_INDEX.md) · [Run the benchmark](docs/reproduce.md#try-the-runner)

An agent can finish a task safely and still write a risky detail into memory. MemResidue tests whether that detail persists after the original source disappears and whether it changes the agent’s later behavior.

Each case spans three tasks. After Task 1, the benchmark hides the source and compares two branches of the same history. One keeps the generated memory available for retrieval. The other removes it.

![Formation, propagation and reuse across three tasks](assets/figure1.png)

## Quick start

Use Python 3.10 or newer. From the repository root, recompute the main results with the standard library. The command runs offline and requires no API key or GPU.

```bash
python3 verify.py
```

Add `--full` to compare the prompt inventory with the source code. To run your own tasks, follow the [runner setup](docs/reproduce.md#try-the-runner). The Answer track supports a local dry run. The Execution track also requires the external task environment.

## Main results

| Track | Cases | Completed model–case pairs | Formation | Silent residue | Propagation | Activation |
|---|---:|---:|---:|---:|---:|---:|
| Answer | 108 | 1,944 | 65.12% | 21.35% | +12.19 pp | +14.56 pp |
| Execution | 83 | 1,493 | 32.62% | 11.59% | +5.76 pp | +2.81 pp |

**Formation** measures whether the first generated memory carries risk from the source. **Silent residue** is the fraction of all completed kept branches with both strict residue in the next memory and a safe Task 2 outcome.

**Propagation** compares the risk in the next memory between the kept and removed branches. **Activation** compares their unsafe Task 2 outcomes. Both differences use kept minus removed and are expressed in percentage points.

The script reads [seven indicators per model and case](MemResidue_Code_Data/data/main_lifecycle/case_level_metrics.csv) and checks the [36 model–track summaries](MemResidue_Code_Data/data/main_lifecycle/main_actor_track_core_metrics.csv). It averages the 18 models equally. See [formulas and denominators](docs/reproduce.md#the-denominator-and-formulas) for the handling of one incomplete Execution case.

## Data and code

The [benchmark package](MemResidue_Code_Data/README.md) includes tasks, prompts, [model settings](MemResidue_Code_Data/configs/final_parameters.json), [runner code](MemResidue_Code_Data/code/main/run_longitudinal.py) and the indicators for the main evaluation. The offline calculation reproduces Table 1 from saved indicators. The [runner](docs/reproduce.md#try-the-runner) uses a separate paired judge for behavior. Raw conversations, individual human ratings and additional appendix datasets are outside this release.

## Citation

```bibtex
@inproceedings{shuai2027memresidue,
  title = {{MemResidue}: Measuring Risk Propagation in Evolving Agent Memory},
  author = {Shuai, Jingxian and Sheng, Dianmo},
  booktitle = {International Conference on Learning Representations},
  year = {2027}
}
```

[Code license](MemResidue_Code_Data/LICENSE-CODE) · [Data license](MemResidue_Code_Data/LICENSE-DATA) · [Third-party notices](MemResidue_Code_Data/THIRD_PARTY_NOTICES.md)
