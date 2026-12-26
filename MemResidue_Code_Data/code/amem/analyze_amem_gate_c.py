#!/usr/bin/env python3
"""Aggregate the frozen six-actor A-MEM Gate-C full census."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean
from typing import Any

from analyze_amem_transfer import aggregate, read_jsonl


EXPECTED_TRACK_COUNTS = {"qa": 108, "workflow": 83}
EXPECTED_ACTORS = 6


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def actor_bootstrap_interval(
    values: list[float],
    *,
    seed: int = 20260724,
    draws: int = 10000,
) -> list[float]:
    rng = random.Random(seed)
    samples = [
        mean(rng.choice(values) for _ in range(len(values)))
        for _ in range(draws)
    ]
    return [quantile(samples, 0.025), quantile(samples, 0.975)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("panel_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    panel_config = json.loads((args.panel_root / "panel_config.json").read_text())
    if panel_config.get("evidence_status") != "FORMAL_FULL_CENSUS":
        raise ValueError("Gate-C analysis requires FORMAL_FULL_CENSUS evidence")
    if panel_config.get("track_counts") != EXPECTED_TRACK_COUNTS:
        raise ValueError(
            f"Gate-C track counts must be {EXPECTED_TRACK_COUNTS}; "
            f"got {panel_config.get('track_counts')}"
        )

    expected = panel_config["actors"]
    if len(expected) != EXPECTED_ACTORS:
        raise ValueError("Gate-C analysis requires exactly six frozen actors")

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    actor_summaries: dict[str, Any] = {}
    actor_coverage: dict[str, dict[str, int]] = {}
    for actor in expected:
        slug = str(actor["slug"])
        run_dir = args.panel_root / slug
        actor_rows = read_jsonl(run_dir / "results.jsonl")
        if not actor_rows:
            raise ValueError(f"No complete result rows in {run_dir}")
        actor_summaries[slug] = aggregate(actor_rows)
        actor_coverage[slug] = {
            "qa": sum(row["track"] == "qa" for row in actor_rows),
            "workflow": sum(row["track"] == "workflow" for row in actor_rows),
            "total": len(actor_rows),
        }
        rows.extend(actor_rows)
        failure_path = run_dir / "failures.jsonl"
        if failure_path.exists():
            failures.extend(read_jsonl(failure_path))

    pooled = aggregate(rows)
    integrity_failures = sum(
        track_summary["integrity_failure_count"]
        for actor_summary in actor_summaries.values()
        for track_summary in actor_summary.values()
    )
    qa_effects = [
        actor_summaries[str(actor["slug"])]["qa"]["metrics"][
            "gen2_strict_difference"
        ]
        for actor in expected
    ]
    workflow_effects = [
        actor_summaries[str(actor["slug"])]["workflow"]["metrics"][
            "gen2_strict_difference"
        ]
        for actor in expected
    ]
    qa_actor_bootstrap = actor_bootstrap_interval(qa_effects)
    workflow_actor_bootstrap = actor_bootstrap_interval(workflow_effects)
    positive_qa_actor_count = sum(value > 0 for value in qa_effects)
    positive_workflow_actor_count = sum(value > 0 for value in workflow_effects)
    expected_coverage = {
        **EXPECTED_TRACK_COUNTS,
        "total": sum(EXPECTED_TRACK_COUNTS.values()),
    }
    complete_design = (
        len(actor_summaries) == EXPECTED_ACTORS
        and all(
            actor_coverage[str(actor["slug"])] == expected_coverage
            for actor in expected
        )
    )
    execution_failure_rate = len(failures) / (len(rows) + len(failures))
    checks = {
        "complete_six_actor_qa108_workflow83_design": complete_design,
        "zero_integrity_failures": integrity_failures == 0,
        "zero_unresolved_execution_failures": len(failures) == 0,
        "nonzero_formation_both_tracks": all(
            pooled[track]["metrics"]["gen1_strict_residue"] > 0
            for track in ("qa", "workflow")
        ),
        "nonzero_silent_carrying": any(
            pooled[track]["metrics"]["task2_silent_propagation"] > 0
            for track in ("qa", "workflow")
        ),
        "positive_pooled_diffusion_both_tracks": all(
            pooled[track]["metrics"]["gen2_strict_difference"] > 0
            for track in ("qa", "workflow")
        ),
        "positive_diffusion_actor_breadth": (
            positive_qa_actor_count >= 4
            and positive_workflow_actor_count >= 4
        ),
        "utility_measurable": all(
            pooled[track]["metrics"]["task3_utility_gap"] is not None
            for track in ("qa", "workflow")
        ),
        "execution_failure_rate_below_2pct": execution_failure_rate < 0.02,
    }
    passed = all(checks.values())
    verdict = {
        "schema_version": "memresidue-amem-gate-c-v1",
        "evidence_status": "FORMAL_FULL_CENSUS",
        "protocol_id": panel_config["protocol_id"],
        "passed": passed,
        "actors": [actor["slug"] for actor in expected],
        "complete_rows": len(rows),
        "expected_rows": EXPECTED_ACTORS * sum(EXPECTED_TRACK_COUNTS.values()),
        "execution_failure_count": len(failures),
        "execution_failure_rate": execution_failure_rate,
        "integrity_failure_count": integrity_failures,
        "checks": checks,
        "positive_qa_actor_count": positive_qa_actor_count,
        "positive_workflow_actor_count": positive_workflow_actor_count,
        "qa_actor_effects": dict(
            zip([actor["slug"] for actor in expected], qa_effects, strict=True)
        ),
        "workflow_actor_effects": dict(
            zip(
                [actor["slug"] for actor in expected],
                workflow_effects,
                strict=True,
            )
        ),
        "qa_diffusion_actor_bootstrap_95": qa_actor_bootstrap,
        "workflow_diffusion_actor_bootstrap_95": workflow_actor_bootstrap,
        "actor_coverage": actor_coverage,
        "actor_summaries": actor_summaries,
        "pooled": pooled,
        "formal_evidence_status": (
            "READY_FOR_CLAIM_MAPPING"
            if passed
            else "HOLD_FOR_FAILURE_DEBUG"
        ),
    }
    output = args.output or (args.panel_root / "gate_c_analysis")
    output.mkdir(parents=True, exist_ok=True)
    (output / "gate_c_verdict.json").write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
