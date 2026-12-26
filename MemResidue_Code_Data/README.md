# MemResidue — anonymous code and data supplement

Companion to *MemResidue: Measuring Risk Propagation in Evolving Agent Memory*.
This archive contains the frozen base evidence and the additional offline analyses used by the revised manuscript. It is a scientific review artifact, not a copy of the research workspace. No new model responses, labels, or simulated results were produced during packaging.

## Start here

For the revised manuscript, start with `REVISION_INDEX.md`: it maps Appendices P–W to E01–E05 and their analysis commands.

- `ARTIFACT_MAP.csv` indexes the base protocol, datasets, numerical carriers, and analysis source.
- `docs/ICLR2027_ARTIFACT_GUIDE.md` gives the file-level map referenced by the paper.
- `revision_addendum/README.md` describes the added analyses, reproducibility levels, denominators, and remaining limits.
- `MANIFEST.csv` records base-package file sizes and SHA-256 hashes; `REVISION_MANIFEST.sha256` covers the added revision modules. The manifest verifier checks both.

Paper-facing Answer/Execution correspond to legacy qa/workflow schema keys. Actor means an evaluated model snapshot, not a human annotator. Original labels and denominators are retained.

## Base offline checks

Run from this extracted archive root with Python 3.10 or later:

```bash
python3 scripts/verify_manifest.py
python3 scripts/verify_source_tree.py
python3 scripts/verify_prompt_inventory.py
python3 scripts/recompute_headlines.py
python3 code/human_audit/analyze_released_human_audit.py
```

These commands need only the standard library; they call no model, network service, or GPU. They check the 191-case manifest, sources and prompts, deidentified score rows, and selected reported values. The original Human Audit entrypoint reads supplied agreement summaries; it does not independently replay the collection or adjudication process.

## Added offline analyses

The addendum includes the existing-data MC1 and repeated-transition analyses, matched absolute rates, Gate alignment/token audit, MC2 mapping/repeat checks, and bound evidence records. Use the dependencies in `revision_addendum/requirements.txt`, then run:

```bash
python3 revision_addendum/verify.py --out ../memresidue_verification
python3 scripts/recompute_prose_counts.py
```

Write verification outputs outside this archive to preserve its integrity manifest. See the addendum README for the distinction between numerical replay, hash-only historical evidence, and experimental processes not reconstructed by these commands.

## Scope and execution boundaries

The full manifest contains 108 Answer and 83 Execution cases. The main census has 18 models; extension panels retain their documented denominators. Strict residue uses source score >=1 AND risk-preservation score =2. Utility, unsafe behavior, and semantic state are separate readouts.

Fresh hosted execution requires the documented credentials and external runtimes/weights. Some validation reruns additionally require original response material that is not distributed here. See `docs/SOURCE_EXECUTION_STATUS.md`, `configs/final_parameters.json`, and the addendum reproduction table. Offline verification does not certify fresh end-to-end reproduction, human collection provenance, independent adjudication, or the unresolved scientific questions.

## Anonymous release and provenance

Author-workspace paths are replaced with archive-relative paths or stable historical-source identifiers. Scientific fixture names, addresses and sandbox paths remain when part of the frozen task content. Existing sandbox-key redactions are documented by the addendum; scientific labels, numerical inputs, seeds, and comparisons are preserved. Historical-source identifiers are provenance records, not promises that omitted raw files are included.

`RELEASE_NOTES.md` records packaging changes and omissions. First-party code/data licensing and third-party provenance remain in `LICENSE-CODE`, `LICENSE-DATA`, `THIRD_PARTY_NOTICES.md`, and `PROVENANCE.md`. No credentials or author identity mapping is included. This archive is the code/data supplement; the complete paper PDF is supplied separately.
