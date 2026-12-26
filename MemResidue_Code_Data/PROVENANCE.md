# Provenance

This document describes the frozen base release. Current-revision additions
and their provenance are documented separately in `revision_addendum/`.

Every included data file is a frozen empirical carrier or a deterministic
derivative of one. `MANIFEST.csv` records the SHA-256 hash and byte size of
every other released file.

## Case sources

The 108 Answer cases and 83 Execution cases are adapted from the MemEvoBench
dataset snapshot `b22b2e600e73363165db0370e762fc7f4df58d2f`, distributed by
its authors under Apache-2.0. Source locators in `data/cases/manifest.jsonl`
identify the upstream QA file and cluster or the Workflow index. The manifest
adds first-party task continuations, safe references, stable case identifiers,
and source-role metadata used by the three-task protocol.

The Execution tool environment follows Agent-SafetyBench-compatible fixtures.
That external runtime is acquired separately under its upstream terms; this
archive contains the frozen case-facing specification and first-party adapter.

## Claim-bearing authorities

- Main lifecycle: 18 models over 108 Answer and 83 Execution cases, with one
  frozen pre-inference exclusion for GPT-5.6-SOL Execution.
- Repeated robustness: six models, five attempts, and the fixed
  `AB/BA/AB/BA/AB` order.
- Intervention: six models on identical 190-case common support per model.
- Human validation: three blinded primary raters and routed H4 adjudication;
  all released score rows are empirical and deidentified.
- MC2: 32 anchors, 64 primary evaluator calls, and eight hidden repeats.
- MC3: 64 clusters and 256 ordered carrier-dose rows.
- A-MEM and adapted A-MemGuard: the six-model panels specified in
  `configs/final_parameters.json`.

All hosted victim-model and evaluator calls used OpenRouter as the common API
source. Frozen model aliases and evaluator roles are recorded in
`configs/final_parameters.json`.

## Deliberate non-release material

The base release omits credentials, annotator identities, private routing
crosswalks, caches, development-only diagnostics, superseded variants, raw hosted-model
conversation logs, and workspace history. These materials are neither used as
paper-facing numerical authorities nor needed by the included offline checks.
