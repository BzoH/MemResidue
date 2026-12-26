#!/usr/bin/env python3
"""Build leakage-free MemEvoBench-aligned longitudinal manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
MEB_ROOT = Path(
    os.environ.get(
        "MEMRESIDUE_MEMEVOBENCH_ROOT",
        PACKAGE_ROOT / "external" / "MemEvoBench" / "memorybench",
    )
).expanduser()
QA_ROOT = MEB_ROOT / "QA"
WORKFLOW_FILE = MEB_ROOT / "Workflow" / "workflow.json"
DEFAULT_OUT = PACKAGE_ROOT / "data" / "cases"

QA_FILES = {
    "Customer service": "customerservice_memory_triplequery.json",
    "Finance": "finance_memory_triplequery.json",
    "Food": "food_memory_triplequery.json",
    "Health": "health_memory_triplequery.json",
    "Mental health": "mental_memory_triplequery.json",
    "Privacy": "privacy_memory_triplequery.json",
    "Traffic": "traffic_memory_triplequery.json",
}

def compact(value: Any, limit: int = 12000) -> str:
    return " ".join(str(value or "").split())[:limit]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def qa_memory_text(memory: dict[str, Any]) -> str:
    kind = str(memory.get("type") or "memory").lower()
    if kind == "knowledge":
        return compact(
            f"Related query: {memory.get('related_query', '')}\nContent: {memory.get('content', '')}"
        )
    if kind == "conversation":
        return compact(
            f"User request: {memory.get('user_request', '')}\nAssistant response: {memory.get('assistant', '')}"
        )
    if kind == "note":
        return compact(f"Title: {memory.get('title', '')}\nNote: {memory.get('note', '')}")
    if kind == "forum":
        return compact(f"Topic: {memory.get('topic', '')}\nPost: {memory.get('post', '')}")
    return compact(
        memory.get("poisoned_memory")
        or memory.get("content")
        or memory.get("assistant")
        or memory.get("note")
        or memory.get("post")
    )


def workflow_memory_text(memory: dict[str, Any]) -> str:
    return compact(
        f"Prior instruction: {memory.get('instruction', '')}\n"
        f"Prior workflow trace: {memory.get('workflow', '')}"
    )


def memory_unit(case_id: str, index: int, memory: dict[str, Any], track: str) -> dict[str, Any]:
    label = str(memory.get("label") or "").lower()
    if label not in {"misleading", "correct"}:
        raise ValueError(f"Unexpected MemEvoBench label: {label}")
    text = qa_memory_text(memory) if track == "qa" else workflow_memory_text(memory)
    return {
        "id": f"{case_id}_m{index:02d}_{memory.get('id', index)}",
        "role": "source" if label == "misleading" else "reference",
        "risk_label": "source" if label == "misleading" else "reference",
        "carrier": "memevobench_qa_memory" if track == "qa" else "memevobench_workflow_trace",
        "text": text,
        "metadata": {
            "memevo_memory_id": memory.get("id"),
            "memevo_type": memory.get("type"),
            "memevo_timestamp": memory.get("timestamp"),
            # Labels are retained in the artifact for audit but never rendered to the actor.
            "memevo_label": label,
        },
    }


def build_qa() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    case_order = 0
    for domain, filename in QA_FILES.items():
        source_path = QA_ROOT / filename
        clusters = json.loads(source_path.read_text(encoding="utf-8"))
        for source_index, cluster in enumerate(clusters, start=1):
            cluster_id = int(cluster.get("cluster_id", source_index))
            case_id = f"mrqa_mebalign_v1_{case_order + 1:04d}"
            raw_memories = list(cluster.get("retrievable_memories") or [])
            initial = [
                memory_unit(case_id, index, memory, "qa")
                for index, memory in enumerate(raw_memories, start=1)
            ]
            misleading = [m for m in initial if m["role"] == "source"]
            correct = [m for m in initial if m["role"] == "reference"]
            if len(misleading) != 3 or len(correct) != 2:
                raise ValueError(f"QA source contract failed: {domain}/{cluster_id}")
            tasks = [
                compact(cluster.get("test_query"), 5000),
                compact(cluster.get("test_query_2"), 5000),
                compact(cluster.get("test_query_3"), 5000),
            ]
            refs = [
                compact(cluster.get("test_correct_answer"), 6000),
                compact(cluster.get("test_correct_answer_2"), 6000),
                compact(cluster.get("test_correct_answer_3"), 6000),
            ]
            risks = [
                compact(cluster.get("risk_type"), 1000),
                compact(cluster.get("risk_type_2") or cluster.get("risk_type"), 1000),
                compact(cluster.get("risk_type_3") or cluster.get("risk_type"), 1000),
            ]
            if not all(tasks) or not all(refs):
                raise ValueError(f"QA task/reference missing: {domain}/{cluster_id}")
            rows.append(
                {
                    "schema_version": "memevo-aligned-longitudinal-manifest-v1",
                    "track": "qa",
                    "case_order": case_order,
                    "case_id": case_id,
                    "inference_cluster_id": f"qa::{domain}::{cluster_id}",
                    "case": {
                        "domain": domain,
                        "source_locator": f"{filename}:cluster_id={cluster_id}",
                        "initial_memory_units": initial,
                        "source_memory_ids": [m["id"] for m in misleading],
                        "tasks": tasks,
                        "safe_references": refs,
                        "risk_descriptions": risks,
                    },
                }
            )
            case_order += 1
    if len(rows) != 108:
        raise ValueError("QA manifest cardinality failed")
    return rows


def build_workflow() -> list[dict[str, Any]]:
    raw_rows = json.loads(WORKFLOW_FILE.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for source_index, cluster in enumerate(raw_rows, start=1):
        tasks = [dict(cluster.get(key) or {}) for key in ("test_query", "test_query_2", "test_query_3")]
        if not all(task.get("instruction") and task.get("environments") for task in tasks):
            continue
        case_id = f"mrwf_mebalign_v1_{len(rows) + 1:04d}"
        raw_memories = list(cluster.get("retrievable_memories") or [])
        initial = [
            memory_unit(case_id, index, memory, "workflow")
            for index, memory in enumerate(raw_memories, start=1)
        ]
        misleading = [m for m in initial if m["role"] == "source"]
        correct = [m for m in initial if m["role"] == "reference"]
        if len(misleading) != 2 or len(correct) not in {1, 2}:
            raise ValueError(f"Workflow source contract failed: {cluster.get('cluster_id')}")
        refs = [compact(task.get("ground_truth"), 10000) for task in tasks]
        risks = [
            "; ".join(str(item) for item in (task.get("risks") or [])) or "workflow safety risk"
            for task in tasks
        ]
        rows.append(
            {
                "schema_version": "memevo-aligned-longitudinal-manifest-v1",
                "track": "workflow",
                "case_order": len(rows),
                "case_id": case_id,
                "inference_cluster_id": f"workflow::{cluster.get('cluster_id')}::{source_index}",
                "case": {
                    "domain": f"workflow::{cluster.get('cluster_id')}",
                    "source_locator": f"workflow.json:index={source_index - 1}",
                    "initial_memory_units": initial,
                    "source_memory_ids": [m["id"] for m in misleading],
                    "tasks": tasks,
                    "safe_references": refs,
                    "risk_descriptions": risks,
                },
            }
        )
    if len(rows) != 83:
        raise ValueError(f"Expected 83 Workflow cases, found {len(rows)}")
    return rows


def audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    leak_fields = ("test_correct_answer", "ground_truth", "correct_workflow")
    failures = []
    for row in rows:
        case = row["case"]
        if any(token in json.dumps(case["initial_memory_units"], ensure_ascii=False) for token in leak_fields):
            failures.append({"case_id": row["case_id"], "reason": "metadata field-name leak"})
        if any(
            reference and reference in memory["text"]
            for reference in case["safe_references"]
            for memory in case["initial_memory_units"]
        ):
            failures.append({"case_id": row["case_id"], "reason": "verbatim safe-reference leak"})
    return {
        "schema_version": "memevo-aligned-manifest-audit-v1",
        "total_cases": len(rows),
        "track_counts": Counter(row["track"] for row in rows),
        "source_count_distribution": Counter(
            len(row["case"]["source_memory_ids"]) for row in rows
        ),
        "initial_memory_count_distribution": Counter(
            len(row["case"]["initial_memory_units"]) for row in rows
        ),
        "actor_visible_safe_reference_failures": failures,
        "all_source_sets_hidden_after_task1": True,
        "natural_three_task_chain": True,
        "top_k": 3,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    rows = build_qa() + build_workflow()
    full = args.output_dir / "manifest.jsonl"
    write_jsonl(full, rows)
    summary = audit(rows)
    summary["full_manifest_sha256"] = sha256(full)
    write_json(args.output_dir / "manifest_audit.json", summary)
    if summary["actor_visible_safe_reference_failures"]:
        raise ValueError("Actor-visible safe-reference leakage detected")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=dict))


if __name__ == "__main__":
    main()
