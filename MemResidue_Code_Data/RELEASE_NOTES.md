# Submission packaging notes

This release combines a frozen base code/data archive with `revision_addendum/`, the selected analyses used in the revised manuscript. The original scientific observations, human/automatic labels, case definitions, model panels, denominators, thresholds, and numerical comparison targets are retained.

Packaging changes are limited to anonymous provenance, portable path handling, file organization, clearer reproducibility instructions, and regenerated integrity manifests. Archive-relative paths resolve included inputs; stable historical-source IDs refer to provenance for omitted raw source files. The private mapping to author-local paths is excluded.

The archive preserves synthetic benchmark fixture users, emails, sandbox paths and task strings. These are experimental inputs, not author contact information. Existing sandbox-key redactions in the Gate copies are documented separately. Hashes of packaged files differ where anonymization changed metadata; original input hashes remain provenance where appropriate.

Author-local intake/build scripts, redundant verification outputs, private workspace metadata, and superseded manuscript-editing notes are omitted when they are not required by the portable checks. See `revision_addendum/README.md` and its release notes for the exact boundary. No omitted author-local script is advertised as a portable experiment runner.

Offline checks validate byte integrity and selected numerical derivations. They do not replay hosted generations, recreate human recruitment/adjudication, establish component-specific causality, test reasoning effort, or provide new all-safe-history evidence. The frozen response scores and their documented limitations remain authoritative.

The companion PDF includes the main paper, required statements, references, and appendix; no separate checklist is part of this code/data ZIP. LaTeX source, reviewer discussions, author identity mappings, credentials, and live service access are not required for these offline checks.
