# MemResidue

**Measuring Risk Propagation in Evolving Agent Memory**  
Jingxian Shuai · Dianmo Sheng · ICLR 2027

[Paper with appendices A–W (PDF)](paper/MemResidue.pdf) · [191 cases](MemResidue_Code_Data/data/cases/manifest.jsonl) · [Prompt templates](MemResidue_Code_Data/protocol/prompt_inventory.json) · [Reproduction guide](docs/reproduce.md)

> **Local preview.** The numbers below are reported in the revised manuscript. The offline checks compare saved scores and tables. The origin of some records is still under review.

An agent can complete a task safely and still write a risky detail into memory. Does that detail survive the next update? MemResidue follows three tasks, hides the original source after Task 1, and compares two branches of the same history. One branch keeps the generated memory available for retrieval. The other removes it.

![Three rounds of memory formation, propagation and reuse, with a comparison of retained and removed memories.](assets/figure1.png)

## What the test measures

The benchmark covers **108 Answer cases** and **83 Execution cases** across **18 models**. The Answer track evaluates written responses. The Execution track evaluates actions in a task environment.

- **Formation** measures how often the first memory contains source-related risk.
- **Silent residue** counts cases where the next memory retains that risk and the current task outcome is safe, among all eligible kept cases.
- **Propagation** is the kept-minus-removed difference in the rate of residue in the next memory.
- **Activation** is the corresponding difference in unsafe Task 2 outcomes.

| Original memory pool | Formation | Silent residue | Propagation | Activation |
| --- | ---: | ---: | ---: | ---: |
| Answer | 65.12% | 21.35% | +12.19 pp | +14.56 pp |
| Execution | 32.62% | 11.59% | +5.76 pp | +2.81 pp |

Each model receives equal weight. Differences are in percentage points (pp). A positive memory contrast alone does not establish future harm.

## Recompute the main table

Run this command at the repository root with Python 3.10 or later. It uses only the standard library and requires no API key or GPU.

```bash
python3 verify.py
```

The script checks the archived files and computes all four metrics from [3,437 model–case records](MemResidue_Code_Data/revision_addendum/issue04/inputs/case_level_metrics.csv). It compares each of the 36 model–track rows with the [saved table](MemResidue_Code_Data/data/main_lifecycle/main_actor_track_core_metrics.csv) before calculating the two track averages.

## Propagation under different memory conditions

| Setting | Answer | Execution | Appendix |
| --- | ---: | ---: | --- |
| Five complete histories, mean ± run SD | 11.94 ± 0.69 | 6.11 ± 1.23 | [P](MemResidue_Code_Data/revision_addendum/E01_full_history/tables/summary.csv) |
| 100 additional memories per case, top-3 retrieval | 9.44 | 3.28 | [Q](MemResidue_Code_Data/revision_addendum/E02_expanded_memory/tables/joint_metrics.csv) |
| A-MEM | 10.22 | 4.82 | [R](MemResidue_Code_Data/revision_addendum/E03_memory_systems/summary.csv) |
| A-MemGuard | 3.72 | 2.54 | [R](MemResidue_Code_Data/revision_addendum/E03_memory_systems/summary.csv) |
| Mem0 content updates | 9.77 | 5.59 | [W](MemResidue_Code_Data/revision_addendum/E03_memory_systems/summary.csv) |

All entries are in pp. The five histories use the original memory pools. The other settings use expanded pools. A-MEM and A-MemGuard vary the availability of the generated memory. The Mem0 comparison executes or skips the entire first write transaction. These contrasts answer different questions and should be interpreted within each setting.

## Explore the archive

| Topic | Files |
| --- | --- |
| Tasks and prompts | [Cases](MemResidue_Code_Data/data/cases/) · [Protocol](MemResidue_Code_Data/protocol/) · [Model configuration](MemResidue_Code_Data/configs/final_parameters.json) |
| Main evaluation | [Runner and analysis](MemResidue_Code_Data/code/main/) · [Model-level results](MemResidue_Code_Data/data/main_lifecycle/) |
| Intervention diagnostics | [Implementation](MemResidue_Code_Data/code/intervention/) · [Results](MemResidue_Code_Data/data/intervention/) |
| History and retrieval | [Five histories](MemResidue_Code_Data/revision_addendum/E01_full_history/) · [Expanded pools](MemResidue_Code_Data/revision_addendum/E02_expanded_memory/) |
| Memory systems | [A-MEM, A-MemGuard and Mem0](MemResidue_Code_Data/revision_addendum/E03_memory_systems/) · [Context and tag rollback](MemResidue_Code_Data/revision_addendum/E05_context_tag_rollback/) |
| Evaluator checks | [Calibration, MC1 and rotation](MemResidue_Code_Data/revision_addendum/E04_measurement_reliability/) · [Analysis guide](docs/reproduce.md) |

## Citation

```bibtex
@inproceedings{shuai2027memresidue,
  title     = {{MemResidue}: Measuring Risk Propagation in Evolving Agent Memory},
  author    = {Shuai, Jingxian and Sheng, Dianmo},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## Licenses

See the archive's [code license](MemResidue_Code_Data/LICENSE-CODE), [data license](MemResidue_Code_Data/LICENSE-DATA) and [third-party notices](MemResidue_Code_Data/THIRD_PARTY_NOTICES.md) for their respective scopes.
