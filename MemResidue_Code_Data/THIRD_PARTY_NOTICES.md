# Third-Party Notices

## MemEvoBench case material

The Answer and Execution case surfaces are adapted from MemEvoBench snapshot
`b22b2e600e73363165db0370e762fc7f4df58d2f`. The upstream dataset card
declares the Apache License 2.0. Original MemEvoBench text remains covered by
that upstream license; first-party annotations and derived metadata are
covered by `LICENSE-DATA`.

## Agent-SafetyBench-compatible runtime

The Execution environment is obtained separately from the
[MemEvoBench runtime](https://github.com/xiewwee11/MemEvoBench/tree/a11543ec4d48f588791188657c28e42f16aea5eb/memorybench/Workflow/agentsafetybench_env)
under the MIT License. It is not vendored in this archive. The included runner
expects a licensed local checkout through `MEMRESIDUE_EXECUTION_ENV`.
The local fixture omits two diagnostic print calls in `Bank.py` that display account data.

## A-MEM and A-MemGuard

A-MEM and A-MemGuard are evaluated through paper-specific first-party
adapters. Included adapter and analysis source is covered by `LICENSE-CODE`.
The A-MemGuard adaptation records upstream commit
`52af44b33002e9d67644059de7d7913f0a416b8a`; upstream repositories, model
weights, and caches are not redistributed.

## Hosted models

The supplied rerun configuration uses OpenRouter. The six-model intervention
panel used Yunwu, Sunai and LFN gateways. Access and usage terms depend on
the gateway and model provider. This repository contains numerical indicators
for the main evaluation and excludes raw hosted responses.

## First-party license scope

`LICENSE-DATA` covers first-party annotations, deidentified human judgments,
derived manifests, aggregate carriers, and documentation. It does not replace
the licenses or terms of upstream datasets, runtimes, model weights, or hosted
model services.
