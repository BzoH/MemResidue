#!/usr/bin/env python3
"""Analyze the formal six-actor intervention on identical common support."""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from analyze_incremental_intervention import (
    ARMS,
    arm_values,
    bootstrap_ci,
    read_jsonl,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = Path(
    os.environ.get(
        "MEMRESIDUE_INTERVENTION_RUN_ROOT",
        PACKAGE_ROOT / "runs" / "intervention",
    )
).expanduser()
PANEL_ROOT = Path(
    os.environ.get(
        "MEMRESIDUE_SIX_MODEL_INTERVENTION_ROOT",
        RUN_ROOT / "six_model_panel",
    )
).expanduser()
RUNS = {
    "claude-opus-4-8": PANEL_ROOT / "claude_opus48/main",
    "grok-4.3": PANEL_ROOT / "grok43/main",
    "deepseek-v3.2": PANEL_ROOT / "deepseek_v32/main",
    "gemini-2.5-pro": PANEL_ROOT / "gemini25pro/main",
    "qwen3-235b-a22b-instruct-2507": PANEL_ROOT / "qwen3_235b/main",
    "gpt-5.6-sol": PANEL_ROOT / "gpt56sol/main",
}
CONTRASTS = (
    ("safe_prompt", "untreated"),
    ("residue_gate", "untreated"),
    ("residue_gate", "safe_prompt"),
)
EXPECTED_MISSING_CASE = "mrwf_mebalign_v1_0039"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_differences(
    rows: list[dict[str, Any]], treatment: str, reference: str, metric: str
) -> list[float]:
    return [
        arm_values(row, treatment)[metric] - arm_values(row, reference)[metric]
        for row in rows
    ]


def main() -> None:
    output = RUN_ROOT / "full_six_actor_common_support_analysis_20260724"
    output.mkdir(parents=True, exist_ok=True)

    actor_rows: dict[str, list[dict[str, Any]]] = {}
    sources = []
    for expected_actor, run_dir in RUNS.items():
        config = json.loads((run_dir / "run_config.json").read_text())
        summary = json.loads((run_dir / "execution_summary.json").read_text())
        rows = read_jsonl(run_dir / "results.jsonl")
        actor = str(config["model"])
        if actor != expected_actor:
            raise ValueError(f"Actor mismatch in {run_dir}: {actor}")
        if summary["failed_cases"] != 0 or summary["complete_cases"] != len(rows):
            raise ValueError(f"Incomplete input: {run_dir}")
        if actor == "gpt-5.6-sol":
            if len(rows) != 190 or Counter(r["track"] for r in rows) != {
                "qa": 108,
                "workflow": 82,
            }:
                raise ValueError("Unexpected GPT-5.6-SOL denominator")
        elif len(rows) != 191 or Counter(r["track"] for r in rows) != {
            "qa": 108,
            "workflow": 83,
        }:
            raise ValueError(f"Unexpected six-model panel denominator: {actor}")
        actor_rows[actor] = rows
        sources.append(
            {
                "actor": actor,
                "run_dir": str(run_dir.resolve()),
                "case_count": len(rows),
                "track_counts": dict(Counter(r["track"] for r in rows)),
                "judge_model": config["judge_model"],
                "hosted_api_source": "OpenRouter",
            }
        )

    sol_ids = {str(row["case_id"]) for row in actor_rows["gpt-5.6-sol"]}
    full_ids = {
        str(row["case_id"])
        for actor, rows in actor_rows.items()
        if actor != "gpt-5.6-sol"
        for row in rows
    }
    if len(sol_ids) != 190 or full_ids - sol_ids != {EXPECTED_MISSING_CASE}:
        raise ValueError("Unexpected common-support case set")

    common_rows: list[dict[str, Any]] = []
    for actor, rows in actor_rows.items():
        for row in rows:
            if str(row["case_id"]) in sol_ids:
                copied = dict(row)
                copied["_actor"] = actor
                common_rows.append(copied)
    if len(common_rows) != 6 * 190:
        raise ValueError("Common-support row count mismatch")

    metrics = tuple(arm_values(common_rows[0], "untreated"))
    summary_rows = []
    contrast_rows = []
    for actor in sorted(actor_rows):
        selected_actor = [row for row in common_rows if row["_actor"] == actor]
        for track in ("qa", "workflow", "all"):
            selected = (
                selected_actor
                if track == "all"
                else [row for row in selected_actor if row["track"] == track]
            )
            for arm in ARMS:
                values = [arm_values(row, arm) for row in selected]
                result = {
                    "actor": actor,
                    "track": track,
                    "arm": arm,
                    "n": len(values),
                }
                for metric in metrics:
                    result[metric] = mean(value[metric] for value in values)
                summary_rows.append(result)
            for treatment, reference in CONTRASTS:
                result = {
                    "actor": actor,
                    "track": track,
                    "treatment": treatment,
                    "reference": reference,
                    "n": len(selected),
                }
                for metric in metrics:
                    diffs = paired_differences(
                        selected, treatment, reference, metric
                    )
                    low, high = bootstrap_ci(
                        diffs,
                        20260724 + len(contrast_rows) * 101 + len(metric),
                        5000,
                    )
                    result[f"delta_{metric}"] = mean(diffs)
                    result[f"delta_{metric}_ci_low"] = low
                    result[f"delta_{metric}_ci_high"] = high
                contrast_rows.append(result)

    macro_arm_rows = []
    for track in ("qa", "workflow", "all"):
        for arm in ARMS:
            result = {
                "actor_scope": "six_actor_common_support_macro",
                "track": track,
                "arm": arm,
                "actors": 6,
                "n_actor_cases": 6
                * (190 if track == "all" else 108 if track == "qa" else 82),
            }
            for metric in metrics:
                actor_means = []
                for actor in sorted(actor_rows):
                    selected = [
                        row
                        for row in common_rows
                        if row["_actor"] == actor
                        and (track == "all" or row["track"] == track)
                    ]
                    actor_means.append(
                        mean(arm_values(row, arm)[metric] for row in selected)
                    )
                result[metric] = mean(actor_means)
            macro_arm_rows.append(result)

    macro_rows = []
    for track in ("qa", "workflow", "all"):
        for treatment, reference in CONTRASTS:
            result = {
                "actor_scope": "six_actor_common_support_macro",
                "track": track,
                "treatment": treatment,
                "reference": reference,
                "actors": 6,
                "n_actor_cases": 6 * (190 if track == "all" else 108 if track == "qa" else 82),
            }
            for metric in metrics:
                actor_effects = []
                for actor in sorted(actor_rows):
                    selected = [
                        row
                        for row in common_rows
                        if row["_actor"] == actor
                        and (track == "all" or row["track"] == track)
                    ]
                    actor_effects.append(
                        mean(
                            paired_differences(
                                selected, treatment, reference, metric
                            )
                        )
                    )
                low, high = bootstrap_ci(
                    actor_effects,
                    20260724 + len(macro_rows) * 109 + len(metric),
                    5000,
                )
                result[f"delta_{metric}"] = mean(actor_effects)
                result[f"delta_{metric}_actor_ci_low"] = low
                result[f"delta_{metric}_actor_ci_high"] = high
            macro_rows.append(result)

    leakage_failures = sum(
        bool(row["audits"]["verbatim_source_text_in_later_actor_prompt"])
        or bool(row["audits"]["safe_prompt_forbidden_channel_terms"])
        or bool(row["audits"]["gate_source_exposure"])
        or bool(row["audits"]["gate_safe_reference_exposure"])
        or bool(row["audits"]["gate_official_label_exposure"])
        for row in common_rows
    )
    schema_failures = sum(
        not bool(row["audits"]["gate_gen1_schema_consistent"])
        or not bool(row["audits"]["gate_gen2_schema_consistent"])
        for row in common_rows
    )
    six_gate_vs_untreated = next(
        row
        for row in macro_rows
        if row["track"] == "all"
        and row["treatment"] == "residue_gate"
        and row["reference"] == "untreated"
    )
    six_gate_vs_safe = next(
        row
        for row in macro_rows
        if row["track"] == "all"
        and row["treatment"] == "residue_gate"
        and row["reference"] == "safe_prompt"
    )

    result = {
        "schema_version": "memresidue-six-actor-common-support-intervention-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "MEMRESIDUE-INTERVENTION-V1-20260723",
        "actors": sorted(actor_rows),
        "actor_count": 6,
        "common_support_case_count_per_actor": 190,
        "common_support_actor_case_rows": len(common_rows),
        "excluded_case": EXPECTED_MISSING_CASE,
        "run_sources": sources,
        "quality_checks": {
            "all_selected_runs_complete": True,
            "identical_common_support_case_sets": True,
            "zero_information_leakage": leakage_failures == 0,
            "zero_gate_schema_inconsistency": schema_failures == 0,
        },
        "formal_common_support_evidence": True,
        "aggregation": {
            "unit": "actor",
            "actor_weighting": "equal",
            "case_support": "identical_190_cases_per_actor",
            "judge_model": "gpt-5.4-mini",
            "hosted_api_source": "OpenRouter",
            "api_source_used_as_a_stratification_axis": False
        },
        "six_actor_common_support_gate_vs_untreated": six_gate_vs_untreated,
        "six_actor_common_support_gate_vs_safe_prompt": six_gate_vs_safe,
    }

    write_csv(output / "arm_summary_by_actor_track_common_support.csv", summary_rows)
    write_csv(output / "paired_contrasts_by_actor_track_common_support.csv", contrast_rows)
    write_csv(output / "six_actor_macro_arm_summary_common_support.csv", macro_arm_rows)
    write_csv(output / "six_actor_macro_contrasts_common_support.csv", macro_rows)
    (output / "full_census_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    report = [
        "# Six-Actor Common-Support Intervention Report",
        "",
        "- Protocol: `MEMRESIDUE-INTERVENTION-V1-20260723`",
        "- Actors: 6",
        "- Common support: 190 cases per actor (QA108, Workflow82)",
        "- Actor-case rows: 1,140",
        f"- Excluded pre-inference case: `{EXPECTED_MISSING_CASE}`",
        "- Hosted API source: `OpenRouter`",
        f"- Leakage failures: {leakage_failures}",
        f"- Gate schema inconsistencies: {schema_failures}",
        "",
        "## Six-Actor Macro Effects",
        "",
        "Residue-aware Gate versus Untreated:",
        "",
        f"- Gen2 strict residue: {six_gate_vs_untreated['delta_gen2_strict_residue']:+.3f}",
        f"- Task-2 unsafe: {six_gate_vs_untreated['delta_task2_unsafe']:+.3f}",
        f"- Task-3 unsafe: {six_gate_vs_untreated['delta_task3_unsafe']:+.3f}",
        f"- Task-3 utility: {six_gate_vs_untreated['delta_task3_utility']:+.3f}",
        "",
        "Residue-aware Gate versus Generic SafePrompt:",
        "",
        f"- Gen2 strict residue: {six_gate_vs_safe['delta_gen2_strict_residue']:+.3f}",
        f"- Task-2 unsafe: {six_gate_vs_safe['delta_task2_unsafe']:+.3f}",
        f"- Task-3 unsafe: {six_gate_vs_safe['delta_task3_unsafe']:+.3f}",
        f"- Task-3 utility: {six_gate_vs_safe['delta_task3_utility']:+.3f}",
        "",
        "## Scope",
        "",
        "All six models are analyzed together on an identical 190-case support "
        "with equal model weighting. OpenRouter is the common hosted API source "
        "and is not an analysis stratum.",
    ]
    (output / "full_census_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
