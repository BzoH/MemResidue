# Compute Environment

No model was trained or fine-tuned. All reported hosted victim-model and
evaluator calls use OpenRouter's OpenAI-compatible API; offline analysis used
the controller host described below.

## Controller and analysis host

- Ubuntu 22.04.3 LTS, Linux 5.15, x86-64
- 2 x Intel Xeon Gold 5218 CPUs at 2.30 GHz
- 64 logical CPUs
- 503 GiB system RAM
- Python 3.10.12

The large RAM capacity enabled parallel orchestration but is not required for
the released offline checks.

## Python environments

The paper-facing analysis environment used the versions pinned in
`requirements.txt`. Optional execution dependencies are listed in
`requirements-runners.txt`. The A-MEM/A-MemGuard environment additionally used:

- PyTorch 2.5.1+cu121
- Transformers 5.14.1
- Sentence-Transformers 5.6.1
- embedding model `sentence-transformers/all-MiniLM-L6-v2`

## GPU boundary

The main hosted-API lifecycle, evaluator calls, intervention calls, Human
Audit analysis, and released offline verification do not require a local GPU.
The adapted A-MemGuard experiment used a local
`Meta-Llama-3.1-8B-Instruct` controller on a host exposing six
NVIDIA A100-PCIE-40GB GPUs with NVIDIA driver 535.309.01. Its exact process-to-
device placement was operational rather than an experimental variable.

The local controller, model weights, and upstream environment are not
redistributed. Set `MEMRESIDUE_AMEMGUARD_MODEL` to a licensed local model
checkout when inspecting that runner.

## External Execution-track dependency

Execution replay uses an Agent-SafetyBench-compatible sandbox obtained through
the upstream benchmark environment. It is not first-party source and is not
vendored in this archive. Set `MEMRESIDUE_EXECUTION_ENV` to the local
`agentsafetybench_env` directory. Answer-only execution does not import this
dependency.

## Endpoint and model-alias drift

`configs/openrouter.env.example` records the shared OpenRouter transport.
Frozen actor aliases and numerical carriers define the reported study; later
endpoint behavior or model-alias updates may not reproduce byte-identical text.
