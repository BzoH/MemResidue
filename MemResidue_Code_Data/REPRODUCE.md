# Reproduction Guide

This guide describes the frozen base archive. See `README.md` and
`docs/ICLR2027_ARTIFACT_GUIDE.md` for current-revision additions and their
separate execution requirements.

## Offline verification

No installation is required for the five checks in `README.md`. A successful
run establishes file integrity, schema validity, prompt/source agreement,
Human Audit score-carrier integrity, and exact reproduction of selected
paper-facing values.

## Recompute a specific evidence family

Use `ARTIFACT_MAP.csv` to locate the relevant numerical carrier and analysis
module. The released aggregate carriers are the inputs to paper tables and
figures; scripts never download replacement values during offline checks.

## Optional fresh execution

Fresh model execution uses the OpenAI-compatible OpenRouter endpoint in
`configs/openrouter.env.example`. Copy the example to an environment file,
provide your own credential, and inspect the corresponding runner with
`--help`. Additional requirements are listed in
`docs/SOURCE_EXECUTION_STATUS.md`.

Fresh output text may differ because hosted model aliases are mutable. Compare
schema, direction, and estimands to the frozen evidence rather than expecting
byte-identical generations.
