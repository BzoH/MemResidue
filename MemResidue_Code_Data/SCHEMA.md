# Metric-Level Schema and Unit Guide

This guide describes the released grains and units. Exact column headers remain
the machine-readable authority.

Paper-facing `Answer` and `Execution` correspond to the frozen
machine-readable track keys `qa` and `workflow`. The internal keys are retained
so that released scripts reproduce the original analyses without schema
translation.

## Common units

- Rates are stored as proportions in `[0, 1]` unless a header or display table
  explicitly says percent.
- Paired gaps and effects are stored as proportions unless a header explicitly
  says `pp`; paper tables multiply proportion-valued gaps by 100.
- Source derivation and risk preservation are ordinal scores in `{0, 1, 2}`.
- Strict residue is the conjunction `source >= 1` and `risk == 2`.
- Human Audit qualification and process-quality rows retain their documented
  anchor-specific scales and do not enter paper-facing prevalence estimates.
- Confidence intervals are percentile 95% bootstrap intervals unless a file
  states otherwise.
- Empty QWK with `NA_NO_CLASS_SUPPORT` means the statistic is undefined because
  the reference contains one class; it is neither zero nor a failed run.

## Released grains

| Directory | Principal grain | Population or denominator |
|---|---|---|
| `data/main_lifecycle/` | model by track, plus state/slice and figure aggregates | 18 models; 108 Answer and 83 Execution, with 82 Execution cases for one model |
| `data/intervention/` | condition, metric, model, or support stratum | six models; identical 190-case common support per model |
| `data/amem/` | actor by track and pooled track | six actors; 108 Answer and 83 Execution |
| `data/amemguard/` | actor by track and pooled track | 12 actor-track cells |
| `data/validation/` | validation module by track/actor/repetition | module-specific denominators; repetition totals 5,730 attempts |
| `data/human_audit/non_mc/` | score-only rater rows, adjudication rows, and analysis aggregates | three primary raters; 288 rating units; 282 comparable dimensions |
| `data/human_audit/mc1/` | score-only rater rows, adjudication rows, resolved reference, and analysis summary | 36 clusters; 108 artifacts; 324 primary ratings |
| `data/mc2/` | anchor, track, factor cell, or effect summary | 32 anchors; 64 primary calls plus 8 hidden repeats |
| `data/mc3/` | track by dose or slope summary | 64 clusters; 256 case-dose rows |

## Integrity boundary

`MANIFEST.csv` contains `path`, `bytes`, and `sha256` for every other file in
the archive. `PROVENANCE.md` records module-level source and release status.
The archive includes the complete frozen case manifest, all paper-facing
numeric carriers, and exact prompt hashes. It excludes credentials and
annotator identities.
