# Third-Party Notices

## MemEvoBench case material

The Answer and Execution case surfaces are adapted from MemEvoBench snapshot
`b22b2e600e73363165db0370e762fc7f4df58d2f`. The upstream dataset card
declares the Apache License 2.0. Original MemEvoBench text remains covered by
that upstream license; first-party annotations and derived metadata are
covered by `LICENSE-DATA`.

## Agent-SafetyBench-compatible runtime

The Execution environment is obtained separately from its upstream source
under the MIT License. It is not vendored in this archive. The included runner
expects a licensed local checkout through `MEMRESIDUE_EXECUTION_ENV`.

## A-MEM and A-MemGuard

A-MEM and A-MemGuard are evaluated through paper-specific first-party
adapters. Included adapter and analysis source is covered by `LICENSE-CODE`.
The A-MemGuard adaptation records upstream commit
`52af44b33002e9d67644059de7d7913f0a416b8a`; upstream repositories, model
weights, and caches are not redistributed.

## Hosted models

All reported hosted calls use OpenRouter. The archive releases numerical
evidence derived from those calls rather than the complete response corpus.
Model access and future outputs remain subject to OpenRouter and model-provider
terms.

## First-party license scope

`LICENSE-DATA` covers first-party annotations, deidentified human judgments,
derived manifests, aggregate carriers, and documentation. It does not replace
the licenses or terms of upstream datasets, runtimes, model weights, or hosted
model services.
