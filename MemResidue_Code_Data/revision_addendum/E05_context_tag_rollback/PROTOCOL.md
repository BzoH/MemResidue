# A-MEM source-background rollback

This additional sensitivity panel contains six models and 191 cases per model (108 Answer, 83 Execution). Each model–case unit has normal-background K/R and rolled-back-background K/R conditions, paired within this panel. K retains G1 and R removes it. The paired histories use the same G1 identity. Background rollback targets source-induced context and tag changes plus their associated link updates; unrelated background and the initial pool are held fixed. The initial pool includes 100 additional memories and retrieval uses top-3.

The normal branches are provided in `data/normal_A_MEM_history.csv`; their labels are in `data/normal_A_MEM_semantic.csv`. The corresponding rollback history names its parent through `parent_history_id`. The code checks this relationship and equality of G1 IDs before scoring.

The readout is J1 strict G2 residue: d >= 1 and r = 2. Only `status=ok` labels are evaluable. Each comparison uses the common valid intersection of all four cells (646/648 Answer and 496/498 Execution). Estimates average models equally. The 5,000-draw case-cluster bootstrap retains all model rows and all four paired outcomes. Absolute rates use percent; K−R contrasts and their difference use percentage points.

`E4_memory_updates.csv` records numerical before/after field-state values with memory, source and history references. For each designated source-induced field update, `before=1` denotes the retained update and `after=0` denotes its rollback; these are update-state indicators. The CSVs retain the original E4 work-package naming. Here they form the context/tag background experiment.

```sh
python3 code/recompute_background.py
python3 code/plot_background.py
```

The first command reconstructs three tables from the packaged labels and matched histories. The second renders the figure from the aggregate table. Neither command changes input scores.
