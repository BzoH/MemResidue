# Concern-scoped bootstrap and temporal-evidence binding

The current Figure 3 is exactly bound to the recovered v8 rendering chain and its frozen numerical inputs. This follow-up leaves the original E2 review unchanged and makes no general scientific-clearance claim. All new files are confined to this audit directory; paper sources and old reports were not edited. No network, model API, or additional reviewer was used.

## Figure and interval binding

The candidate PDF and historical `main_lifecycle_evidence_v8.pdf` share SHA-256 `b43a1ee1a4b3cf0a229bf97ce1c779d1e863751bd8a8a67f6657b83c88643f9c`. The renderer is `make_main_lifecycle_figure_v8.py`, which invokes v7, which draws the panels through v5. v5 reads the numerical carriers; the rendering functions do not estimate confidence intervals.

| Object | Resampled quantity | Draws | Initial seed | Generator |
|---|---|---:|---:|---|
| Fig. 3a | 18 per-model strict-Gen2 rates conditional on a safe Task-2 kept outcome | 200,000 | 20260728 | `derive_safe_outcome_strict_residue.py::aggregate_rows` |
| Fig. 3b | 18 per-model Task-3 retrieval rates conditional on strict Gen2 | 200,000 | 20260728 | `derive_task3_strict_retrieval.py::aggregate_rows` |
| Fig. 3c | 18 per-model paired Propagation or Activation contrasts | 10,000 | 20260723 | `run_existing_results_analysis.py::aggregate_actor_bootstrap` |
| New Table 2 summary intervals | 18 per-model primary metric estimates | 10,000 | 20260723 | The same aggregate-actor routine and carrier as Fig. 3c |
| Old `docs/RANDOMNESS.md` main-lifecycle entry | `inference_cluster_id` within a single actor run, preserving rows in each sampled cluster | 5,000 | 20260720 plus track/metric offsets | `code/main/analyze_results.py::clustered_estimate` |

All figure summary intervals are percentile intervals over actor means. The two conditional panels use a mean of model-specific conditional rates, not the ratio of pooled counts. The code uses NumPy `default_rng`/PCG64. Each aggregation function seeds once and advances through Answer then Execution. The 10,000-draw routine also advances through the metric order Formation, Propagation, Silent Residue, Activation, Task-3 Activation. Resetting the generator independently for a selected row would not replay its stored endpoints. Figure jitter has its own seed and is not inferential randomness.

The older 5,000-draw routine uses Python `random.Random`, resamples case-cluster identifiers within an actor run, and is a different analysis object. A separate later per-actor depth table uses Wilson intervals for binary state rates and 5,000-draw NumPy case bootstraps with base seed 20260723 plus model/track/metric offsets for paired effects. Neither is the generator of Fig. 3's actor-summary whiskers. The old registry should list these objects separately rather than letting its generic main-lifecycle label stand for every interval.

## What was replayed

- Reconstructed per-model safe-outcome rates from `case_level_lifecycle_long.csv` and recomputed Fig. 3a intervals.
- Recomputed Fig. 3b intervals from frozen per-model retrieval counts/rates. This step does not independently reread all hosted case-output JSONs or verify their judgments.
- Recomputed all ten model-summary intervals from the frozen actor CSV and independently regenerated the actor effects from the case-level table.
- Traced `main_track_intervals_existing.csv` through `analyze_existing_evidence.py::main_intervals`: it copies the older `aggregate_actor_bootstrap_intervals.csv` and exports with 12 significant digits. It does not use the supplementary analysis script's seed 20260926 for those copied intervals.
- Re-rendered the exact v8/v7/v5 chain into this directory. Page drawing contents and 144-dpi rendered pixels match exactly. Full PDF bytes become identical after replacing only the creation-date string. No plot element or numerical input was changed.

Maximum numerical discrepancy is `2.23e-16` for reproduced figure intervals. The Table 2 carrier differs from its upstream carrier by at most `4.98e-13` because of export precision, with no displayed-value change. The full numerical checks are in `replay_checks.json`; row-level definitions, seeds, generator hashes, input hashes, and interval endpoints are in `bootstrap_binding.csv`. Exact file hashes are in `input_hashes.json`.

This closes the narrow question of which code/data/bootstrap object generated current Fig. 3. It does not retrospectively turn the frozen-view E2 report into a passing report, certify model-population inference, or validate the original model judgments.

## Temporal wording

`temporal_evidence_audit.json` records the local evidence and hashes, and `temporal_claims.csv` gives candidate wording recommendations. Candidate files were being revised concurrently by the parent; exact scanned hashes and occurrences are preserved in that JSON.

1. **MC2 0.25 criterion.** The current experiment lock says it was created at `2026-07-27T14:08:20.744642+00:00`. Sixteen of the 72 FCC calls have completion times before that stamp; the earliest is `14:07:31.863545+00:00`. The lock specifies the factors, primary estimands, and bootstrap design but does not state the numerical 0.25 threshold. That threshold is present in analysis code. The runner calls `prepare()` for every mode, and `prepare()` rewrites the lock timestamp, so resumed/full execution can explain the date reversal. These facts neither prove post hoc threshold selection nor prove pre-execution registration of the threshold. Recommend “factor-isolation criterion” and “Factor-coupling caveat,” while retaining the failed criterion and the .313 estimate.

2. **Frozen before the confirmatory census.** Dated local plans document the direct-writeback protocol, and execution configurations pin the final manifest and top-k. However, the dated broad protocol plan concerns QA116/Workflow81, while the final aligned census is QA108/Workflow83. The matching aligned pilot plan documents the design but no immutable dated pre-census record binding all final settings and the strict rule was recovered in this bounded search. Recommend stating the recorded settings directly: “The census used retrieval depth k=3, the three-task protocol, one episode per writeback, fixed evaluator roles, and the primary strict mapping specified in the recorded configuration.” This preserves the method and removes an unverified blanket timing assertion.

3. **Backend preregistration.** The dated A-MEM and A-MemGuard plans contain the exact six actors and selection logic from existing main-table profiles. Their current versions also contain completed-pilot amendments. They support the documented, behavior-stratified panel; they do not independently establish the exact pre-output timing of the current text. Prefer “documented six-model panel” unless an earlier exact-version commitment is recovered. A filename/date heading alone is not an immutable registration timestamp.

The suggested English methods insertion is in `methods_snippet.tex`. It is supplied for the parent's candidate revision and has not been inserted into the paper.
