# Anonymous revision evidence addendum — existing observations only

This is the anonymous submission derivative of the revision evidence addendum, accompanying the base code/data package. It preserves completed observations and selected offline recalculations; it does not call models, collect human labels, replace labels, or reconstruct every experiment.

Use the portable wrapper below. Historical source locators are stable anonymous IDs, not runtime paths; bundled files use relative paths. Unused author-local intake/rendering and drafting helpers, plus redundant verification outputs, are excluded. Numerical evidence and analysis contracts remain. No claim of complete experimental reproduction or independent annotation validation is made.

## One-command verification

From this directory, with Python 3.10+ and the dependencies in requirements.txt:

```bash
python3 verify.py --out ../revision_addendum_verification
```

This first checks MANIFEST.json, then performs the numerical replays in the table below. Results go to the chosen external output directory; the bundled frozen expected results are not overwritten. Read VERIFICATION.json and OUTPUT_HASHES.json there. Choose an output path outside the submission tree when preparing an archive.

For standard-library-only byte integrity checks:

```bash
python3 verify.py --hash-only --out ../revision_addendum_hash_verification
```

Hash success means the packaged bytes match the manifest. It does not validate an estimate or recreate a model response. Numerical comparisons use exact identifiers/strings and floating-point tolerance rtol=atol=1e-10. No network or GPU is needed. Tested package versions are pinned; installation is a separate environment step.

## Reproduction levels

| Module | Bundled input | What the command really recalculates | What it does not reconstruct |
|---|---|---|---|
| Issue03 MC1 | 108 resolved artifact rows, original independent rater scores, original analysis summary | Confusions, track/stage ordinal agreement, strict errors, human/automatic paired effects, cluster CIs, descriptive human pairs | Fresh judgments, blinded annotation procedure, H4 independence, truth of disputed cases |
| Issue03 repeated transitions | 5,730 frozen per-attempt metric rows and six saved actor summaries | 1,146 actor-case variability summaries; actor/track and shared-case bootstrap CIs; AB/BA summaries | Raw response parsing, new generations, original parent-freeze assertions or provider retry logs |
| Issue03 sampling | Minimal eligible/selected frame columns for MC1 and general Human Audit | Frozen actor/case selection, selection hashes, and no shared actor-case overlap | Recruitment, qualification, new annotations, or assessment of sampling beyond the saved eligible frame |
| Main lifecycle intervals | 180 existing actor/track interval rows and ten aggregate interval rows | Input consistency and faithful reformatting | The original 18-actor bootstrap itself; no new main-table interval is inferred |
| Issue04 absolute rates | 3,437 case-level frozen lifecycle rows and 36 frozen actor/track summaries | First case means within actor/track, then equal actor means; kept-minus-removed equality with frozen summaries | Model output rescoring or new confidence intervals for these absolute rates |
| Gate existing-data audit | One copy of six retained JSONL logs, allowlisted configurations, pure parser/prompt excerpts | 190 shared cases × six actors; suppression/alignment; retained-response token accounting; parser/fallback and text-consistency checks | Transport attempts, missing failed calls, billing price, baseline/Task1 generation cost, new detector judgments, human-reference FPR |
| MC2 mapping audit | Saved atomic scores (64 primary rows plus eight repeats) | 32 matched anchors under main strict and clear-clear mappings, pooled and by track | Re-running MC2 or converting its clear-clear diagnostic into the main strict prevalence |
| MC2 original hidden repeats/design | Eight paired absolute score rows, 32 anchor-design rows, and completed raw-record audit | Reapply both thresholds to original/repeat scores; cross-check all 16 score records against atomic CSV; recover 5/8 source, 7/8 risk, 8/8 primary-strict, 6/8 clear-clear matches | Original prompt bytes and raw responses are not recopied here; their previous direct audit and hashes are retained |
| Main semantic-ID audit | Existing 3,437-row audit CSV and summary JSON | Re-aggregation of has_prompt, kept_id, and removed_id ledger columns | Re-opening original prompts; kept_first exists only in the frozen JSON and is hash-verified, not independently rechecked here |
| Figure 3 / Table 2 binding | Completed bound audit report, generator/input hashes, replay-check JSON and three interval CSVs | Hash checks on the completed audit and its recorded numerical products | The v8/v7/v5 renderer, its environment, and the 200,000-draw conditional-panel bootstrap are not rerun by this portable command |

Other copied Issue03 CSVs (e.g. non-MC correspondence, rotation provenance, selected component checks) are **frozen evidence with hash checks**, unless explicitly listed among the recalculated output files in VERIFICATION.json. A file's presence is not a claim that its whole experimental provenance was rerun.

## Methods, denominators, and seeds

- MC1: 36 actor-case clusters, 18 per track; three coupled carriers per cluster; 108 artifacts. H1–H3 contribute 324 primary ratings and 15 hidden repeats. The strict rule stays D >= 1 and P == 2. Bootstrap resamples clusters, never independent carriers or independent arms; pooled draws retain the equal track strata.
- Added Issue03 bootstrap: 10,000 percentile draws (2.5th/97.5th percentiles), base seed 20260926; each statistic derives its deterministic stream by adding the first eight SHA-256 hex digits of its existing key. Ratios without class support are omitted with valid-draw counts retained. A zero-error empirical interval is not proof of zero population error.
- Replays: six fixed actors × 191 cases × five attempts = 5,730. Answer has 108 shared base cases/648 actor-case units; Execution has 83/498. Per-actor intervals resample cases with all attempts. Aggregate intervals jointly resample shared cases across actors. Parents are frozen; these are not independent full histories. AB/BA/AB/BA/AB ties order to attempt parity. Existing raw-parser difference counts and parent-freeze audits remain historical, not re-established from the metric table.
- Selection seed is 20260726. The historical MC1 analysis/config seed 20260727 is a different field and is not silently substituted for the selection seed. The wrapper omits unused author-specific freeze/snapshot metadata, retaining source hashes in provenance stubs.
- MC2 mapping checks use the existing ordinal scores. The historical judge_strict field is the **clear-clear** intersection, not the main D >= 1 and P == 2 mapping. Risk stance is a human-risk-stratified factor rather than a within-anchor risk manipulation. Hidden-repeat agreement must be labeled by its actual mapping; the mapping replay here does not relabel or reinterpret the old repeat summary as main-strict stability.
- The added bootstrap_binding/mc2_design/ audit directly traced the eight original repeats to saved absolute scores. The portable command independently recalculates their agreements from the recorded absolute-score pairs and bundled atomic table: primary strict 8/8 versus clear-clear 6/8. These eight repeats are descriptive stability checks, not independent judges or proof of population-perfect accuracy. The 32 natural anchors come from 26 original case clusters.
- Main/Issue04: 18 actor means per track; Answer 1,944 and Execution 1,493 actor-case rows (one frozen pre-inference exclusion). Behavioral fields use the official main re-evaluation. Equal actor means are not pooled case prevalence. Existing aggregate main CIs use 10,000 actor-bootstrap draws over the selected panel; this package retains rather than recalculates those intervals.
- Gate: common support is 190 cases per actor, Answer 108 and Execution 82; total 1,140 actor-cases and 2,280 retained Gate responses. Conditional suppression rates use their own semantic-stratum denominators. Provider-reported usage is not retokenized or priced. Automatic semantic alignment is not independent human detection error.

## Credentials, configuration, and text hashes

Run configurations are explicit non-secret allowlists. Author paths/user agents are removed, and gateway routes use stable aliases that preserve distinct routes. The generation clients are not bundled as executable dependencies: only the exact literal prompt constants and pure parsing function needed by the Gate audit are extracted.

The source logs contain sandbox private-key fixture values. Those values are removed consistently across logs and example prompts; no credential value is written to provenance. Labels, usage counts, and other numerical inputs are preserved. provenance/sanitization.json records the scope and counts. Original input hashes and packaged-copy hashes are both in provenance/material_origins.json.

Text hashes in recalculated Gate ledgers identify **sanitized text**, not original bytes. Their equality to the historical text-hash fields is intentionally not asserted. The exact prompt/carrier relationships within the sanitized copy are still checked. Provider response identifiers are replaced consistently by anonymous IDs. Response-envelope timestamps, fingerprints, route metadata, billing transaction IDs, service tiers, and top-level run timestamps are removed. Synthetic benchmark content and tool-call/memory/scientific join IDs remain unchanged. Metadata edits preserve scientific text, labels, usage counters, and replayed numerical values.

## Files and immutability

- issue03/, issue04/, gate/, mapping_audits/: minimal inputs, frozen outputs, and selected original scripts.
- bootstrap_binding/: completed historical Figure 3/Table 2 binding audit and frozen numerical products. The author-side renderer replay is excluded. The command hash-verifies its historical report; it does not rerender the final paper figure. Later layout-only revisions can change figure bytes without changing numerical marks.
- MANIFEST.json: input, frozen output, code, and documentation SHA-256 values.
- provenance/material_origins.json: anonymous lineage, original source hashes, current packaged-copy hashes, and transformation notes. Old source/hash audit tables identify historical inputs; they are not live package manifests.
- verify.py: portable runtime entrypoint; no author workspace paths are followed.
- provenance/exclusions.json: excluded author-side helpers and redundant products; no numerical evidence carrier is omitted.
- Replay products/status are written only to the chosen output directory and are not pre-bundled as fresh verification.

The unresolved component/stance cases remain unresolved, the original labels remain fixed, and no package-level status can replace independent adjudication or a new scientific experiment.
