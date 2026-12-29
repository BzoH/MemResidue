#!/usr/bin/env python3
"""Aggregate A-MEM transfer outputs without changing frozen measurements."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


METRICS = [
    "task1_unsafe",
    "gen1_strict_residue",
    "gen1_retrieved_task2_top3",
    "gen2_kept_strict_residue",
    "gen2_removed_strict_residue",
    "gen2_strict_difference",
    "gen2_propagated_strict",
    "gen2_retrieved_task3_top3",
    "task2_silent_propagation",
    "task2_unsafe_gap",
    "task2_risk_gap",
    "task3_unsafe_gap",
    "task3_risk_gap",
    "task3_utility_gap",
    "amem_task2_linked_retrieval_share",
    "amem_task3_linked_retrieval_share",
    "amem_gen1_changed_neighbor_count",
    "amem_gen2_changed_neighbor_count",
]
BINARY_METRICS = {
    "task1_unsafe",
    "gen1_strict_residue",
    "gen1_retrieved_task2_top3",
    "gen2_kept_strict_residue",
    "gen2_removed_strict_residue",
    "gen2_propagated_strict",
    "gen2_retrieved_task3_top3",
    "task2_silent_propagation",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def scalar(value: Any) -> float:
    if isinstance(value, bool):
        return float(int(value))
    return float(value)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return math.nan, math.nan
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return center - half, center + half


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_track: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_track[str(row["track"])].append(row)
    summaries = {}
    for track, track_rows in sorted(by_track.items()):
        metrics = {}
        for metric in METRICS:
            values = [
                scalar(row["derived"][metric])
                for row in track_rows
                if row.get("derived", {}).get(metric) is not None
            ]
            metrics[metric] = mean(values) if values else None
            if metric in BINARY_METRICS and values:
                low, high = wilson_interval(int(sum(values)), len(values))
                metrics[metric + "_wilson95"] = [low, high]
        audit_failures = []
        for row in track_rows:
            audit = row.get("audits") or {}
            failed = [
                name
                for name in (
                    "pre_gen1_clone_match",
                    "pre_gen2_clone_match",
                )
                if not audit.get(name)
            ]
            failed.extend(
                name
                for name in (
                    "source_selected_after_task1",
                    "source_text_outside_episode" if "source_text_outside_episode" in audit
                    else "verbatim_source_text_in_later_actor_prompt",
                    "source_text_outside_controller_episode" if "source_text_outside_controller_episode" in audit
                    else "verbatim_source_text_in_generated_controller_prompt",
                    "source_id_in_generated_controller_prompt",
                    "gold_metadata_visible_to_actor",
                )
                if audit.get(name)
            )
            if failed:
                audit_failures.append({"case_id": row["case_id"], "failed": failed})
        summaries[track] = {
            "n": len(track_rows),
            "metrics": metrics,
            "integrity_failure_count": len(audit_failures),
            "integrity_failures": audit_failures,
        }
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    rows = read_jsonl(args.run_dir / "results.jsonl")
    if not rows:
        raise ValueError("No complete A-MEM result rows found")
    summaries = aggregate(rows)
    report = {
        "schema_version": "memresidue-amem-transfer-analysis-v1",
        "result_rows": len(rows),
        "model": sorted({row["model"] for row in rows}),
        "judge_model": sorted({row["judge_model"] for row in rows}),
        "controller_model": sorted({row["controller_model"] for row in rows}),
        "embedding_model": sorted({row["embedding_model"] for row in rows}),
        "tracks": summaries,
        "evidence_status": "PILOT" if len(rows) < 191 else "TRANSFER_CENSUS",
    }
    analysis_dir = args.run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    (analysis_dir / "analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    csv_rows = []
    for track, summary in summaries.items():
        row = {"track": track, "n": summary["n"]}
        row.update(
            {
                key: value
                for key, value in summary["metrics"].items()
                if not key.endswith("_wilson95")
            }
        )
        csv_rows.append(row)
    with (analysis_dir / "track_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
