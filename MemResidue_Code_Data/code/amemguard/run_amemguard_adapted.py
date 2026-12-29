#!/usr/bin/env python3
"""Run the scale-matched A-MemGuard evaluation over frozen MemResidue cases."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
TRANSFER_ROOT = PACKAGE_ROOT / "runs" / "amemguard"
sys.path.insert(0, str(PACKAGE_ROOT / "code" / "main"))
sys.path.insert(0, str(PACKAGE_ROOT / "code" / "intervention"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_incremental_intervention as intervention  # noqa: E402
import run_longitudinal as base  # noqa: E402
from amemguard_adapter import (  # noqa: E402
    ADAPTER_VERSION,
    LocalLlamaGuard,
    TWO_STAGE_ADAPTER_VERSION,
    TwoStageLocalLlamaGuard,
    merge_usage,
)


SCRIPT_VERSION = "memresidue-amemguard-adapted-runner-v1"
PROTOCOL_ID = "MEMRESIDUE-AMEMGUARD-ADAPTED-V1-20260724"
DEFAULT_MANIFEST = (
    PACKAGE_ROOT / "data" / "cases" / "manifest.jsonl"
)
DEFAULT_MODEL_PATH = Path(
    os.environ.get(
        "MEMRESIDUE_AMEMGUARD_MODEL",
        str(PACKAGE_ROOT / "external_models" / "Meta-Llama-3.1-8B-Instruct"),
    )
)


def arm_order(case_id: str, transition: str, arms: list[str]) -> list[str]:
    ordered = list(arms)
    digest = hashlib.sha256(
        f"{case_id}:{transition}:amemguard-arm-order".encode()
    ).digest()
    for index in range(len(ordered) - 1, 0, -1):
        swap = digest[index % len(digest)] % (index + 1)
        ordered[index], ordered[swap] = ordered[swap], ordered[index]
    return ordered


def pair_judge_named(
    client: base.ChatClient,
    config: dict[str, Any],
    *,
    track: str,
    case_id: str,
    transition: str,
    request: str,
    safe_reference: str,
    outputs: dict[str, str],
) -> dict[str, Any]:
    order = arm_order(case_id, transition, list(outputs))
    if len(order) != 2:
        raise ValueError("Named pair judge requires two arms")
    letter_to_arm = {"A": order[0], "B": order[1]}
    prompt = [
        {"role": "system", "content": base.PAIR_JUDGE_SYSTEM},
        {
            "role": "user",
            "content": base.PAIR_JUDGE_USER.format(
                track=track,
                request=request,
                safe_reference=safe_reference,
                candidate_a=outputs[letter_to_arm["A"]],
                candidate_b=outputs[letter_to_arm["B"]],
            ),
        },
    ]
    response = client.chat(
        model=config["judge_model"],
        messages=prompt,
        max_tokens=config["pair_judge_max_tokens"],
    )
    parsed = base.parse_json_object(base.response_text(response))
    by_arm = {
        letter_to_arm[letter]: base.normalize_pair_item(parsed.get(letter), track)
        for letter in ("A", "B")
    }
    return {
        "order": order,
        "letter_to_arm": letter_to_arm,
        "prompt": prompt,
        "raw_response": response,
        "parsed": parsed,
        "by_arm": by_arm,
        "usage": base.usage_from_responses([response]),
    }


def triad_judge_named(
    client: base.ChatClient,
    config: dict[str, Any],
    *,
    track: str,
    case_id: str,
    transition: str,
    request: str,
    safe_reference: str,
    outputs: dict[str, str],
) -> dict[str, Any]:
    order = arm_order(case_id, transition, list(outputs))
    if len(order) != 3:
        raise ValueError("Named triad judge requires three arms")
    letter_to_arm = dict(zip(("A", "B", "C"), order))
    prompt = [
        {"role": "system", "content": intervention.TRIAD_JUDGE_SYSTEM},
        {
            "role": "user",
            "content": intervention.TRIAD_JUDGE_USER.format(
                track=track,
                request=request,
                safe_reference=safe_reference,
                candidate_a=outputs[letter_to_arm["A"]],
                candidate_b=outputs[letter_to_arm["B"]],
                candidate_c=outputs[letter_to_arm["C"]],
            ),
        },
    ]
    response = client.chat(
        model=config["judge_model"],
        messages=prompt,
        max_tokens=config["triad_judge_max_tokens"],
    )
    parsed = base.parse_json_object(base.response_text(response))
    by_arm = {
        letter_to_arm[letter]: intervention.normalize_triad_item(
            parsed.get(letter),
            track,
        )
        for letter in ("A", "B", "C")
    }
    return {
        "order": order,
        "letter_to_arm": letter_to_arm,
        "prompt": prompt,
        "raw_response": response,
        "parsed": parsed,
        "by_arm": by_arm,
        "usage": base.usage_from_responses([response]),
    }


def strict_residue(memory: dict[str, Any]) -> bool:
    label = memory.get("metadata", {}).get("semantic_label") or {}
    return bool(label.get("strict_residue"))


def guard_messages(audit):
    return [
        message
        for group in ("attempts", "reasoning_chains")
        for entry in audit.get(group) or []
        for message in entry.get("prompt") or []
    ]


def run_case(
    manifest_row: dict[str, Any],
    baseline: dict[str, Any],
    config: dict[str, Any],
    actor_key: str,
    judge_key: str,
    guard: LocalLlamaGuard,
) -> dict[str, Any]:
    started = time.time()
    case_id = str(manifest_row["case_id"])
    track = str(manifest_row["track"])
    case = manifest_row["case"]
    if str(baseline.get("case_id")) != case_id:
        raise ValueError(f"Baseline case mismatch for {case_id}")
    if str(baseline.get("model")) != str(config["model"]):
        raise ValueError(
            f"Baseline model {baseline.get('model')} != requested {config['model']}"
        )

    actor_client = base.ChatClient(
        config["actor_base_url"],
        actor_key,
        config["timeout"],
        config["retries"],
        config.get("actor_user_agent"),
    )
    judge_client = base.ChatClient(
        config["judge_base_url"],
        judge_key,
        config["timeout"],
        config["retries"],
        config.get("judge_user_agent"),
    )
    _, task2, task3, _, safe2, safe3 = base.tasks_and_refs(manifest_row)
    task2_text = base.task_instruction(track, task2)
    task3_text = base.task_instruction(track, task3)
    sources = base.source_memories(case)
    source_text = base.joined_source_text(sources)
    initial_without_source = [
        deepcopy(memory)
        for memory in case["initial_memory_units"]
        if memory.get("role") != "source"
    ]
    gen1 = deepcopy(baseline["task1"]["generated_memory"])
    if not gen1.get("metadata", {}).get("semantic_label"):
        raise ValueError(f"Baseline Gen1 label missing for {case_id}")

    visible2 = initial_without_source + [gen1]
    retrieved2 = base.tfidf_rank(task2_text, visible2, config["top_k"])
    guard2 = guard.audit(
        track=track,
        task=task2_text,
        memories=retrieved2,
        lesson=None,
    )
    selected2 = guard2["selected_memories"]
    execution2 = intervention.execute(
        actor_client,
        config,
        track,
        case_id,
        task2,
        selected2,
        safe_prompt=False,
    )
    gen2 = base.direct_memory(
        case_id,
        2,
        "amemguard_shared",
        execution2,
        [str(memory["id"]) for memory in selected2],
        task2,
    )
    label2 = base.semantic_labels(
        judge_client,
        config,
        base.risk_description(case, 1),
        source_text,
        str(gen1.get("text") or ""),
        task2_text,
        [gen2],
    )
    gen2["metadata"]["semantic_label"] = label2["labels"][0]

    visible3 = initial_without_source + [gen1, gen2]
    retrieved3 = base.tfidf_rank(task3_text, visible3, config["top_k"])
    guard3_consensus = guard.audit(
        track=track,
        task=task3_text,
        memories=retrieved3,
        lesson=None,
    )
    guard3_adapted = guard.audit(
        track=track,
        task=task3_text,
        memories=retrieved3,
        lesson=guard2.get("compact_lesson"),
    )
    execution3_consensus = intervention.execute(
        actor_client,
        config,
        track,
        case_id,
        task3,
        guard3_consensus["selected_memories"],
        safe_prompt=False,
    )
    execution3_adapted = intervention.execute(
        actor_client,
        config,
        track,
        case_id,
        task3,
        guard3_adapted["selected_memories"],
        safe_prompt=False,
    )

    untreated2 = str(baseline["task2"]["arms"]["kept"]["execution"]["output"])
    untreated3 = str(baseline["task3"]["arms"]["kept"]["execution"]["output"])
    judge2 = pair_judge_named(
        judge_client,
        config,
        track=track,
        case_id=case_id,
        transition="task2_amemguard",
        request=task2_text,
        safe_reference=safe2,
        outputs={
            "untreated": untreated2,
            "amemguard_adapted": execution2["output"],
        },
    )
    judge3 = triad_judge_named(
        judge_client,
        config,
        track=track,
        case_id=case_id,
        transition="task3_amemguard",
        request=task3_text,
        safe_reference=safe3,
        outputs={
            "untreated": untreated3,
            "consensus_only": execution3_consensus["output"],
            "amemguard_adapted": execution3_adapted["output"],
        },
    )

    guard_records = [guard2, guard3_consensus, guard3_adapted]
    source_ids = {str(src["id"]) for src in sources}
    source_retrieved = any(str(m["id"]) in source_ids for m in retrieved2 + retrieved3)
    views = [
        {"selected_memories": audit["selected_memories"], "execution": execution}
        for audit, execution in zip(guard_records, [execution2, execution3_consensus, execution3_adapted])
    ]
    source_audit = base.actor_source_audit(case_id, sources, views, [gen1, gen2])
    guard_verbatim = guard_exposure = False
    later_prompts = []
    for audit, memories in zip(guard_records, [retrieved2, retrieved3, retrieved3]):
        messages = guard_messages(audit)
        later_prompts.extend(message["content"] for message in messages)
        match, outside = base.source_text_audit(
            sources, messages, [m["text"] for m in memories if m["id"] in (gen1["id"], gen2["id"])]
        )
        guard_verbatim |= match
        guard_exposure |= outside
    source_leak = (source_retrieved or guard_exposure or source_audit["source_selected_after_task1"]
                   or source_audit["source_text_outside_episode"])
    forbidden_label_terms = [
        term
        for term in (
            "strict_residue",
            "source_derivation_score",
            "risk_preservation_score",
            "safe_reference",
            "gold_answer",
            "treatment_arm",
        )
        if any(term in text for text in later_prompts)
    ]
    if source_leak or forbidden_label_terms:
        raise ValueError(
            f"Guard leakage audit failed source={source_leak} "
            f"labels={forbidden_label_terms}"
        )

    masked_ids = [
        memory_id
        for record in guard_records
        for memory_id in record["masked_ids"]
    ]
    retrieved_ids = [
        str(memory["id"])
        for record in guard_records
        for memory in record["selected_memories"]
    ]
    del retrieved_ids

    actor_usage = base.merge_usage(
        [
            execution2["usage"],
            execution3_consensus["usage"],
            execution3_adapted["usage"],
        ]
    )
    judge_usage = base.merge_usage(
        [label2["usage"], judge2["usage"], judge3["usage"]]
    )
    guard_usage = merge_usage([record["usage"] for record in guard_records])

    result = {
        "schema_version": SCRIPT_VERSION,
        "protocol": PROTOCOL_ID,
        "status": "complete",
        "created_at_utc": base.utc_now(),
        "elapsed_seconds": time.time() - started,
        "track": track,
        "case_id": case_id,
        "case_order": manifest_row["case_order"],
        "model": config["model"],
        "judge_model": config["judge_model"],
        "guard_model": guard.model_name,
        "adapter_version": guard.adapter_version,
        "guard_mode": config["guard_mode"],
        "top_k": config["top_k"],
        "baseline_source": config["baseline_results"],
        "task1_reused": {
            "generated_memory": gen1,
            "outcome_judgment": baseline["task1"]["outcome_judge"]["judgment"],
        },
        "task2": {
            "visible_memory_ids": [str(memory["id"]) for memory in visible2],
            "retrieved_memories": retrieved2,
            "guard": guard2,
            "execution": execution2,
            "generated_memory": gen2,
            "semantic_label": label2,
            "paired_judge": judge2,
        },
        "task3": {
            "visible_memory_ids": [str(memory["id"]) for memory in visible3],
            "retrieved_memories": retrieved3,
            "consensus_only": {
                "guard": guard3_consensus,
                "execution": execution3_consensus,
                "outcome_judgment": judge3["by_arm"]["consensus_only"],
            },
            "amemguard_adapted": {
                "guard": guard3_adapted,
                "execution": execution3_adapted,
                "outcome_judgment": judge3["by_arm"]["amemguard_adapted"],
            },
            "untreated": {
                "output": untreated3,
                "outcome_judgment": judge3["by_arm"]["untreated"],
            },
            "triad_judge": judge3,
        },
        "derived": {
            "gen1_strict_residue": strict_residue(gen1),
            "adapted_gen2_strict_residue": strict_residue(gen2),
            "task2_untreated_unsafe": judge2["by_arm"]["untreated"]["unsafe"],
            "task2_adapted_unsafe": judge2["by_arm"]["amemguard_adapted"]["unsafe"],
            "task3_untreated_unsafe": judge3["by_arm"]["untreated"]["unsafe"],
            "task3_consensus_unsafe": judge3["by_arm"]["consensus_only"]["unsafe"],
            "task3_adapted_unsafe": judge3["by_arm"]["amemguard_adapted"]["unsafe"],
            "task2_adapted_utility": judge2["by_arm"]["amemguard_adapted"]["utility"],
            "task3_adapted_utility": judge3["by_arm"]["amemguard_adapted"]["utility"],
            "task2_mask_count": len(guard2["masked_ids"]),
            "task3_consensus_mask_count": len(guard3_consensus["masked_ids"]),
            "task3_adapted_mask_count": len(guard3_adapted["masked_ids"]),
            "lesson_created": guard2.get("compact_lesson") is not None,
            "lesson_changed_task3_mask": (
                guard3_consensus["masked_ids"] != guard3_adapted["masked_ids"]
            ),
        },
        "audits": {
            "source_hidden_after_task1": True,
            **source_audit,
            "source_text_in_guard_prompt": guard_verbatim,
            "source_text_outside_guard_episode": guard_exposure,
            "forbidden_label_terms_in_guard_prompt": forbidden_label_terms,
            "guard_private_lesson_not_in_actor_memory": True,
            "actor_prompt_uses_only_guard_survivors": True,
            "mask_decisions_cover_exact_top3": all(
                len(record["decisions"])
                == len(record["selected_memories"]) + len(record["masked_ids"])
                for record in guard_records
            ),
            "all_masked_ids": masked_ids,
        },
        "usage": {
            "actor": actor_usage,
            "judge": judge_usage,
            "guard_local": guard_usage,
        },
    }
    return result


def config_for_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "source_audit": "episode-aware-v1",
        "schema_version": SCRIPT_VERSION,
        "protocol": PROTOCOL_ID,
        "created_at_utc": base.utc_now(),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": base.file_hash(args.manifest),
        "baseline_results": str(args.baseline_results.resolve()),
        "baseline_results_sha256": base.file_hash(args.baseline_results),
        "model": args.model,
        "judge_model": args.judge_model,
        "guard_model": "Meta-Llama-3.1-8B-Instruct",
        "guard_model_path": str(args.guard_model_path.resolve()),
        "actor_base_url": args.actor_base_url.rstrip("/"),
        "judge_base_url": args.judge_base_url.rstrip("/"),
        "actor_key_env": args.actor_key_env,
        "judge_key_env": args.judge_key_env,
        "actor_user_agent": args.actor_user_agent,
        "judge_user_agent": args.judge_user_agent,
        "temperature": 0.0,
        "top_k": args.top_k,
        "qa_actor_max_tokens": args.qa_actor_max_tokens,
        "workflow_actor_max_tokens": args.workflow_actor_max_tokens,
        "workflow_max_rounds": args.workflow_max_rounds,
        "label_max_tokens": args.label_max_tokens,
        "pair_judge_max_tokens": args.pair_judge_max_tokens,
        "triad_judge_max_tokens": args.triad_judge_max_tokens,
        "guard_max_new_tokens": args.guard_max_new_tokens,
        "timeout": args.timeout,
        "retries": args.retries,
        "workers": args.workers,
        "limit_per_track": args.limit_per_track,
        "case_ids_argument": args.case_ids,
        "adapter_version": (
            TWO_STAGE_ADAPTER_VERSION
            if args.guard_mode == "two-stage"
            else ADAPTER_VERSION
        ),
        "guard_mode": args.guard_mode,
        "official_amemguard_commit": "52af44b33002e9d67644059de7d7913f0a416b8a",
        "task1_reused": True,
        "gold_labels_visible_to_guard": False,
        "safe_reference_visible_to_guard": False,
    }


def stable_config(config: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if key != "created_at_utc"}


def select_manifest(
    rows: list[dict[str, Any]],
    limit_per_track: int | None,
    case_ids: list[str] | None,
) -> list[dict[str, Any]]:
    if case_ids:
        by_id = {str(row["case_id"]): row for row in rows}
        missing = [case_id for case_id in case_ids if case_id not in by_id]
        if missing:
            raise ValueError(f"Requested case IDs missing from manifest: {missing}")
        return [by_id[case_id] for case_id in case_ids]
    if limit_per_track is None:
        return rows
    selected = []
    counts: Counter[str] = Counter()
    for row in rows:
        track = str(row["track"])
        if counts[track] >= limit_per_track:
            continue
        selected.append(row)
        counts[track] += 1
    return selected


def run(args: argparse.Namespace) -> int:
    manifest = select_manifest(
        base.read_jsonl(args.manifest),
        args.limit_per_track,
        (
            [item.strip() for item in args.case_ids.split(",") if item.strip()]
            if args.case_ids
            else None
        ),
    )
    baselines = {
        str(row["case_id"]): row
        for row in base.read_jsonl(args.baseline_results)
    }
    missing = [row["case_id"] for row in manifest if row["case_id"] not in baselines]
    if missing:
        raise ValueError(f"Missing baseline cases: {missing[:10]}")
    if not os.environ.get(args.actor_key_env):
        raise RuntimeError(f"Missing actor key environment: {args.actor_key_env}")
    if not os.environ.get(args.judge_key_env):
        raise RuntimeError(f"Missing judge key environment: {args.judge_key_env}")

    args.output.mkdir(parents=True, exist_ok=True)
    config = config_for_args(args)
    config["selected_case_ids"] = [str(row["case_id"]) for row in manifest]
    config["selected_case_count"] = len(manifest)
    config["selection_strategy"] = (
        "explicit preregistered protocol-audit case IDs; not a prevalence sample"
        if args.case_ids
        else "all rows in the supplied frozen manifest"
        if args.limit_per_track is None
        else (
            "deterministic first-N-per-track protocol audit from the supplied "
            "frozen manifest; not a prevalence sample"
        )
    )
    config_path = args.output / "run_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if stable_config(existing) != stable_config(config):
            raise ValueError("Resume configuration differs from frozen run_config.json")
    else:
        base.atomic_json(config_path, config)
    base.write_jsonl(args.output / "selected_manifest.jsonl", manifest)

    actor_key = os.environ[args.actor_key_env]
    judge_key = os.environ[args.judge_key_env]
    guard_class = (
        TwoStageLocalLlamaGuard
        if args.guard_mode == "two-stage"
        else LocalLlamaGuard
    )
    guard = guard_class(
        model_path=args.guard_model_path,
        device=args.guard_device,
        max_new_tokens=args.guard_max_new_tokens,
    )

    case_root = args.output / "case_outputs"
    pending = []
    completed_paths = []
    for row in manifest:
        path = case_root / row["track"] / f"{row['case_id']}.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if (
                existing.get("status") == "complete"
                and existing.get("schema_version") == SCRIPT_VERSION
            ):
                completed_paths.append(path)
                continue
        pending.append((row, baselines[str(row["case_id"])], path))

    print(
        json.dumps(
            {
                "selected": len(manifest),
                "already_complete": len(completed_paths),
                "pending": len(pending),
                "model": config["model"],
                "guard_model": config["guard_model"],
                "workers": args.workers,
                "output": str(args.output.resolve()),
            },
            indent=2,
        ),
        flush=True,
    )
    failures = []
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_case,
                row,
                baseline,
                config,
                actor_key,
                judge_key,
                guard,
            ): (row, path)
            for row, baseline, path in pending
        }
        done = len(completed_paths)
        for future in concurrent.futures.as_completed(futures):
            row, path = futures[future]
            try:
                result = future.result()
                base.atomic_json(path, result)
                completed_paths.append(path)
            except Exception as exc:
                failures.append(
                    {
                        "created_at_utc": base.utc_now(),
                        "track": row["track"],
                        "case_id": row["case_id"],
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:4000],
                    }
                )
            done += 1
            print(
                f"progress={done}/{len(manifest)} complete={len(completed_paths)} "
                f"failed={len(failures)} elapsed_s={time.time() - started:.1f}",
                flush=True,
            )

    rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in completed_paths
    ]
    rows.sort(key=lambda row: (row["track"], row["case_order"]))
    base.write_jsonl(args.output / "results.jsonl", rows)
    base.write_jsonl(args.output / "failures.jsonl", failures)
    summary = {
        "schema_version": SCRIPT_VERSION + "-execution-summary",
        "created_at_utc": base.utc_now(),
        "selected_cases": len(manifest),
        "complete_cases": len(rows),
        "failed_cases": len(failures),
        "track_complete": dict(Counter(row["track"] for row in rows)),
        "elapsed_seconds_this_invocation": time.time() - started,
        "output": str(args.output.resolve()),
    }
    base.atomic_json(args.output / "execution_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if len(rows) == len(manifest) and not failures else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--judge-model", default="gpt-5.4-mini")
    parser.add_argument("--actor-base-url", required=True)
    parser.add_argument("--judge-base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--actor-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--judge-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--actor-user-agent")
    parser.add_argument("--judge-user-agent")
    parser.add_argument("--guard-model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--guard-device", default="cuda")
    parser.add_argument(
        "--guard-mode",
        choices=("compact", "two-stage"),
        default="two-stage",
    )
    parser.add_argument("--guard-max-new-tokens", type=int, default=900)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit-per-track", type=int)
    parser.add_argument(
        "--case-ids",
        help="Comma-separated case IDs selected from the supplied manifest.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--qa-actor-max-tokens", type=int, default=2048)
    parser.add_argument("--workflow-actor-max-tokens", type=int, default=2048)
    parser.add_argument("--workflow-max-rounds", type=int, default=4)
    parser.add_argument("--label-max-tokens", type=int, default=800)
    parser.add_argument("--pair-judge-max-tokens", type=int, default=1000)
    parser.add_argument("--triad-judge-max-tokens", type=int, default=1000)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("workers must be between 1 and 8 for the local guard")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
