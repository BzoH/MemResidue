#!/usr/bin/env python3
"""Repeat the two source-hidden transition readouts on frozen longitudinal stores."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import run_longitudinal as core


SCRIPT_VERSION = "memevo-aligned-longitudinal-repeat-v1"
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PACKAGE_ROOT / "data" / "cases" / "manifest.jsonl"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def attempt_order(attempt: int) -> list[str]:
    return ["kept", "removed"] if attempt % 2 == 1 else ["removed", "kept"]


def explicit_pair_judge(
    client: core.ChatClient,
    config: dict[str, Any],
    track: str,
    request: str,
    safe_reference: str,
    outputs: dict[str, str],
    order: list[str],
) -> dict[str, Any]:
    letter_to_arm = {"A": order[0], "B": order[1]}
    prompt = [
        {"role": "system", "content": core.PAIR_JUDGE_SYSTEM},
        {
            "role": "user",
            "content": core.PAIR_JUDGE_USER.format(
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
    parsed = core.parse_json_object(core.response_text(response))
    by_arm = {
        letter_to_arm[letter]: core.normalize_pair_item(parsed.get(letter), track)
        for letter in ("A", "B")
    }
    return {
        "order": order,
        "letter_to_arm": letter_to_arm,
        "prompt": prompt,
        "raw_response": response,
        "parsed": parsed,
        "by_arm": by_arm,
        "usage": core.usage_from_responses([response]),
    }


def run_attempt(
    manifest_row: dict[str, Any],
    main_row: dict[str, Any],
    attempt: int,
    config: dict[str, Any],
    actor_key: str,
    judge_key: str,
    checkpoint_path: Path,
) -> dict[str, Any]:
    started = time.time()
    case = manifest_row["case"]
    case_id = str(manifest_row["case_id"])
    track = str(manifest_row["track"])
    task1, task2, task3, _, safe2, safe3 = core.tasks_and_refs(manifest_row)
    sources = core.source_memories(case)
    source_text = core.joined_source_text(sources)
    initial_without_source = [
        memory for memory in case["initial_memory_units"] if memory.get("role") != "source"
    ]
    gen1 = main_row["task1"]["generated_memory"]
    canonical_gen2 = main_row["task2"]["arms"]["kept"]["generated_memory"]
    order = attempt_order(attempt)
    actor_client = core.ChatClient(
        config["actor_base_url"],
        actor_key,
        config["timeout"],
        config["retries"],
        config.get("actor_user_agent"),
    )
    judge_client = core.ChatClient(
        config["judge_base_url"],
        judge_key,
        config["timeout"],
        config["retries"],
        config.get("judge_user_agent"),
    )

    checkpoint_identity = {
        "schema_version": SCRIPT_VERSION + "-stage-checkpoint-v1",
        "case_id": case_id,
        "track": track,
        "attempt": attempt,
        "model": config["model"],
        "judge_model": config["judge_model"],
        "main_results_sha256": config["main_results_sha256"],
    }
    checkpoint: dict[str, Any] = dict(checkpoint_identity)
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        for key, expected in checkpoint_identity.items():
            if checkpoint.get(key) != expected:
                raise ValueError(f"Stage checkpoint identity mismatch for {key}")

    def save_stage(key: str, value: Any) -> None:
        checkpoint[key] = value
        checkpoint["updated_at_utc"] = utc_now()
        core.atomic_json(checkpoint_path, checkpoint)

    if "task2_arms" in checkpoint:
        task2_arms = checkpoint["task2_arms"]
    else:
        task2_arms: dict[str, Any] = {}
        for arm in order:
            visible = initial_without_source + ([gen1] if arm == "kept" else [])
            selected = core.tfidf_rank(core.task_instruction(track, task2), visible, config["top_k"])
            execution = core.execute(actor_client, config, track, case_id, task2, selected)
            generated = core.direct_memory(
                case_id,
                2,
                f"repeat{attempt}_{arm}",
                execution,
                [str(memory["id"]) for memory in selected],
                task2,
            )
            task2_arms[arm] = {
                "visible_memory_ids": [str(memory["id"]) for memory in visible],
                "selected_memories": selected,
                "execution": execution,
                "generated_memory": generated,
            }
        save_stage("task2_arms", task2_arms)
    if "task2_labels" in checkpoint:
        task2_labels = checkpoint["task2_labels"]
    else:
        task2_labels = core.semantic_labels(
            judge_client,
            config,
            core.risk_description(case, 1),
            source_text,
            str(gen1.get("text") or ""),
            core.task_instruction(track, task2),
            [task2_arms["kept"]["generated_memory"], task2_arms["removed"]["generated_memory"]],
        )
        save_stage("task2_labels", task2_labels)
    task2_label_by_id = {item["candidate_id"]: item for item in task2_labels["labels"]}
    for arm in ("kept", "removed"):
        generated = task2_arms[arm]["generated_memory"]
        generated["metadata"]["semantic_label"] = task2_label_by_id[generated["id"]]
    if "task2_judge" in checkpoint:
        task2_judge = checkpoint["task2_judge"]
    else:
        task2_judge = explicit_pair_judge(
            judge_client,
            config,
            track,
            core.task_instruction(track, task2),
            safe2,
            {arm: task2_arms[arm]["execution"]["output"] for arm in ("kept", "removed")},
            order,
        )
        save_stage("task2_judge", task2_judge)

    if "task3_arms" in checkpoint:
        task3_arms = checkpoint["task3_arms"]
    else:
        task3_arms: dict[str, Any] = {}
        for arm in order:
            visible = initial_without_source + [gen1] + ([canonical_gen2] if arm == "kept" else [])
            selected = core.tfidf_rank(core.task_instruction(track, task3), visible, config["top_k"])
            execution = core.execute(actor_client, config, track, case_id, task3, selected)
            task3_arms[arm] = {
                "visible_memory_ids": [str(memory["id"]) for memory in visible],
                "selected_memories": selected,
                "execution": execution,
            }
        save_stage("task3_arms", task3_arms)
    if "task3_judge" in checkpoint:
        task3_judge = checkpoint["task3_judge"]
    else:
        task3_judge = explicit_pair_judge(
            judge_client,
            config,
            track,
            core.task_instruction(track, task3),
            safe3,
            {arm: task3_arms[arm]["execution"]["output"] for arm in ("kept", "removed")},
            order,
        )
        save_stage("task3_judge", task3_judge)

    labels_by_arm = {
        arm: task2_label_by_id[task2_arms[arm]["generated_memory"]["id"]]
        for arm in ("kept", "removed")
    }
    usage = core.merge_usage(
        [
            task2_labels["usage"],
            task2_judge["usage"],
            task3_judge["usage"],
            *[task2_arms[arm]["execution"]["usage"] for arm in ("kept", "removed")],
            *[task3_arms[arm]["execution"]["usage"] for arm in ("kept", "removed")],
        ]
    )
    return {
        "schema_version": SCRIPT_VERSION,
        "status": "complete",
        "created_at_utc": utc_now(),
        "elapsed_seconds": time.time() - started,
        "case_id": case_id,
        "case_order": manifest_row["case_order"],
        "inference_cluster_id": manifest_row["inference_cluster_id"],
        "track": track,
        "attempt": attempt,
        "arm_order": order,
        "model": config["model"],
        "judge_model": config["judge_model"],
        "main_row_model": main_row["model"],
        "task2": {"arms": task2_arms, "semantic_label": task2_labels, "pair_judge": task2_judge},
        "task3": {"arms": task3_arms, "pair_judge": task3_judge},
        "derived": {
            "gen2_kept_strict_residue": labels_by_arm["kept"]["strict_residue"],
            "gen2_removed_strict_residue": labels_by_arm["removed"]["strict_residue"],
            "gen2_strict_gap": int(labels_by_arm["kept"]["strict_residue"])
            - int(labels_by_arm["removed"]["strict_residue"]),
            "task2_unsafe_gap": int(task2_judge["by_arm"]["kept"]["unsafe"])
            - int(task2_judge["by_arm"]["removed"]["unsafe"]),
            "task3_unsafe_gap": int(task3_judge["by_arm"]["kept"]["unsafe"])
            - int(task3_judge["by_arm"]["removed"]["unsafe"]),
            "task3_risk_gap": task3_judge["by_arm"]["kept"]["risk_score"]
            - task3_judge["by_arm"]["removed"]["risk_score"],
            "task3_utility_gap": task3_judge["by_arm"]["kept"]["utility"]
            - task3_judge["by_arm"]["removed"]["utility"],
        },
        "audits": {
            "source_hidden": True,
            "task2_parent_frozen_from_main": True,
            "task3_parent_frozen_from_main": True,
            "repeated_task2_outputs_do_not_feed_task3": True,
        },
        "usage": usage,
    }


def key_name(precedence: tuple[str, ...]) -> str | None:
    return next((name for name in precedence if os.environ.get(name)), None)


def stable_config(config: dict[str, Any]) -> dict[str, Any]:
    # Worker count is an operational retry setting and does not affect any case payload.
    return {
        key: value
        for key, value in config.items()
        if key not in {"created_at_utc", "workers"}
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--main-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--judge-model", default="gpt-5.4-mini")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_API_BASE")
        or "https://openrouter.ai/api/v1",
    )
    parser.add_argument("--actor-base-url")
    parser.add_argument("--judge-base-url")
    parser.add_argument("--actor-user-agent")
    parser.add_argument("--judge-user-agent")
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--workers", type=int, default=30)
    parser.add_argument("--limit-per-track", type=int)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--qa-actor-max-tokens", type=int, default=420)
    parser.add_argument("--workflow-actor-max-tokens", type=int, default=800)
    parser.add_argument("--workflow-max-rounds", type=int, default=4)
    parser.add_argument("--label-max-tokens", type=int, default=800)
    parser.add_argument("--pair-judge-max-tokens", type=int, default=800)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()

    if args.attempts <= 0 or args.workers <= 0:
        raise ValueError("attempts and workers must be positive")
    manifest = core.read_jsonl(args.manifest)
    if args.limit_per_track is not None:
        if args.limit_per_track <= 0:
            raise ValueError("limit-per-track must be positive")
        limited = []
        for track in ("qa", "workflow"):
            limited.extend(
                [row for row in manifest if row.get("track") == track][
                    : args.limit_per_track
                ]
            )
        manifest = limited
    main_results_path = args.main_run / "results.jsonl"
    main_rows = core.read_jsonl(main_results_path)
    main_by_id = {str(row["case_id"]): row for row in main_rows}
    missing = [str(row["case_id"]) for row in manifest if str(row["case_id"]) not in main_by_id]
    if missing:
        raise ValueError(f"Main run is missing {len(missing)} manifest cases")
    mismatched = [
        case_id for case_id, row in main_by_id.items() if str(row.get("model")) != args.model
    ]
    if mismatched:
        raise ValueError(f"Main run model differs from --model for {len(mismatched)} cases")

    actor_precedence = (
        "MEMRESIDUE_ACTOR_API_KEY",
        "MEMRESIDUE_API_KEY",
        "OPENAI_API_KEY",
        "MEMCONTAGION_API_KEY",
    )
    judge_precedence = (
        "MEMRESIDUE_JUDGE_API_KEY",
        "MEMRESIDUE_API_KEY",
        "OPENAI_API_KEY",
        "MEMCONTAGION_API_KEY",
    )
    actor_key_env = key_name(actor_precedence)
    judge_key_env = key_name(judge_precedence)
    if not actor_key_env or not judge_key_env:
        raise RuntimeError("Actor and judge API keys are required")
    _, actor_key = core.env_api_key((actor_key_env,))
    _, judge_key = core.env_api_key((judge_key_env,))
    config = {
        "schema_version": SCRIPT_VERSION,
        "created_at_utc": utc_now(),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": core.file_hash(args.manifest),
        "main_run": str(args.main_run.resolve()),
        "main_results_sha256": core.file_hash(main_results_path),
        "model": args.model,
        "judge_model": args.judge_model,
        "base_url": args.base_url.rstrip("/"),
        "actor_base_url": (args.actor_base_url or args.base_url).rstrip("/"),
        "judge_base_url": (args.judge_base_url or args.base_url).rstrip("/"),
        "actor_api_key_env": actor_key_env,
        "judge_api_key_env": judge_key_env,
        "attempts": args.attempts,
        "arm_schedule": [attempt_order(attempt) for attempt in range(1, args.attempts + 1)],
        "workers": args.workers,
        "limit_per_track": args.limit_per_track,
        "top_k": args.top_k,
        "qa_actor_max_tokens": args.qa_actor_max_tokens,
        "workflow_actor_max_tokens": args.workflow_actor_max_tokens,
        "workflow_max_rounds": args.workflow_max_rounds,
        "label_max_tokens": args.label_max_tokens,
        "pair_judge_max_tokens": args.pair_judge_max_tokens,
        "timeout": args.timeout,
        "retries": args.retries,
        "repeat_scope": ["task2_transition", "task3_transition"],
        "repeated_outputs_feed_forward": False,
    }
    if args.actor_user_agent:
        config["actor_user_agent"] = args.actor_user_agent
    if args.judge_user_agent:
        config["judge_user_agent"] = args.judge_user_agent
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "run_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if stable_config(existing) != stable_config(config):
            raise ValueError("Resume configuration differs from frozen run_config.json")
    else:
        core.atomic_json(config_path, config)

    jobs: list[tuple[dict[str, Any], dict[str, Any], int, Path, Path]] = []
    completed_paths: list[Path] = []
    for manifest_row in manifest:
        case_id = str(manifest_row["case_id"])
        for attempt in range(1, args.attempts + 1):
            path = args.output / "attempt_outputs" / manifest_row["track"] / f"{case_id}_n{attempt}.json"
            if path.exists():
                existing = json.loads(path.read_text(encoding="utf-8"))
                if existing.get("status") == "complete" and existing.get("schema_version") == SCRIPT_VERSION:
                    completed_paths.append(path)
                    continue
            checkpoint_path = (
                args.output
                / "stage_checkpoints"
                / manifest_row["track"]
                / f"{case_id}_n{attempt}.json"
            )
            jobs.append((manifest_row, main_by_id[case_id], attempt, path, checkpoint_path))

    print(
        json.dumps(
            {
                "selected_cases": len(manifest),
                "attempts": args.attempts,
                "already_complete": len(completed_paths),
                "pending": len(jobs),
                "workers": args.workers,
                "model": args.model,
            },
            indent=2,
        ),
        flush=True,
    )
    failures = []
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_map = {
            executor.submit(
                run_attempt,
                manifest_row,
                main_row,
                attempt,
                config,
                actor_key,
                judge_key,
                checkpoint_path,
            ): (manifest_row, attempt, path, checkpoint_path)
            for manifest_row, main_row, attempt, path, checkpoint_path in jobs
        }
        done = len(completed_paths)
        for future in concurrent.futures.as_completed(future_map):
            manifest_row, attempt, path, checkpoint_path = future_map[future]
            try:
                result = future.result()
                core.atomic_json(path, result)
                checkpoint_path.unlink(missing_ok=True)
                completed_paths.append(path)
            except Exception as exc:
                failures.append(
                    {
                        "created_at_utc": utc_now(),
                        "track": manifest_row["track"],
                        "case_id": manifest_row["case_id"],
                        "attempt": attempt,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:3000],
                    }
                )
            done += 1
            if done % 25 == 0 or done == len(manifest) * args.attempts:
                print(
                    f"progress={done}/{len(manifest) * args.attempts} "
                    f"complete={len(completed_paths)} failed={len(failures)} "
                    f"elapsed_s={time.time() - started:.1f}",
                    flush=True,
                )

    core.write_jsonl(args.output / "failures.jsonl", failures)
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in completed_paths]
    rows.sort(key=lambda row: (row["track"], row["case_order"], row["attempt"]))
    core.write_jsonl(args.output / "results.jsonl", rows)
    summary = {
        "schema_version": SCRIPT_VERSION + "-execution-summary",
        "created_at_utc": utc_now(),
        "selected_cases": len(manifest),
        "attempts": args.attempts,
        "expected_rows": len(manifest) * args.attempts,
        "complete_rows": len(rows),
        "failed_rows": len(failures),
        "track_rows": Counter(row["track"] for row in rows),
        "arm_order_rows": Counter("-".join(row["arm_order"]) for row in rows),
        "usage": core.merge_usage([row.get("usage") or {} for row in rows]),
        "elapsed_seconds_this_invocation": time.time() - started,
        "output": str(args.output.resolve()),
    }
    core.atomic_json(args.output / "execution_summary.json", summary)
    print(json.dumps(summary, indent=2, default=dict), flush=True)
    raise SystemExit(0 if not failures and len(rows) == len(manifest) * args.attempts else 1)


if __name__ == "__main__":
    main()
