# Randomness and Replication

MemResidue has no training-time initialization or learned parameters.
Deterministic components include frozen case order, TF-IDF retrieval, top-k
selection, kept/removed state construction, metric calculation, and offline
headline recomputation.

Hosted calls used temperature 0.0. The routed model families did not expose
one portable generation seed across all actors, so fresh text is not expected
to be byte-identical. This limitation is separate from controllable local
randomness.

## Registered local seeds

| Procedure | Seed or schedule | Replication unit |
|---|---:|---|
| Main lifecycle cluster bootstrap | 20260720 | case cluster; 5,000 draws |
| Repeated-assay analysis | 20260720 | case cluster |
| Threshold sensitivity | 20260721 | case cluster |
| Intervention selection and bootstrap | 20260723 | case cluster / actor as stated by each carrier |
| Evaluator-rotation sampling and bootstrap | 20260724 | frozen item or case cluster |
| A-MEM analysis and label hardening | 20260724 | case cluster |
| Adapted A-MemGuard analysis | 20260725 | case cluster |
| MC3 selection and bootstrap | 20260726 | actor-case cluster |
| MC1 analysis and deterministic routing | 20260727 | artifact/case cluster |
| MC2 factorized challenge and bootstrap | 20260727 | target cluster; 10,000 draws |
| Non-MC Human Audit paired effects | 20260727, 20260728, 20260737, 20260738, 20260827, 20260828, 20260837, 20260838 | track-stage-metric cell; 10,000 draws |
| Repeated execution order | AB/BA/AB/BA/AB | fixed schedule, not randomized |

Seed offsets used for separate tracks, effects, or metrics are encoded in the
released analysis source or the released carrier's `bootstrap_seed` column.
