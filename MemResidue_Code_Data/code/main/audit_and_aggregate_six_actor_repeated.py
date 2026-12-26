#!/usr/bin/env python3
"""Audit complete six-actor repeated runs and aggregate their analyses."""

from __future__ import annotations

import csv
import json
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = PACKAGE_ROOT / "runs" / "repeated"
ANALYZER = Path(__file__).resolve().parent / "analyze_repeated_transitions.py"
MODELS = [
    ("gpt54mini", "GPT-5.4-mini", "gpt-5.4-mini"),
    ("gpt56luna", "GPT-5.6-Luna", "gpt-5.6-luna"),
    ("gpt56terra", "GPT-5.6-Terra", "gpt-5.6-terra"),
    ("gpt54", "GPT-5.4", "gpt-5.4"),
    ("claudesonnet5", "Claude-Sonnet-5", "claude-sonnet-5"),
    ("deepseekv4flash", "DeepSeek-V4-Flash", "deepseek-v4-flash-202605"),
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def actor_models(row: dict[str, Any]) -> list[str | None]:
    values = []
    for task in ("task2", "task3"):
        for arm in ("kept", "removed"):
            values.extend(
                response.get("model")
                for response in row[task]["arms"][arm]["execution"]["raw_responses"]
            )
    return values


def judge_models(row: dict[str, Any]) -> list[str | None]:
    return [
        row["task2"]["semantic_label"]["raw_response"].get("model"),
        row["task2"]["pair_judge"]["raw_response"].get("model"),
        row["task3"]["pair_judge"]["raw_response"].get("model"),
    ]


def audit_run(slug: str, expected_model: str) -> dict[str, Any]:
    run_dir = RUN_ROOT / slug
    rows = read_jsonl(run_dir / "results.jsonl")
    by_case: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_case[(row["track"], row["case_id"])].append(row)
    schedule_ok = all(
        {
            item["attempt"]: item["arm_order"]
            for item in items
        }
        == {
            1: ["kept", "removed"],
            2: ["removed", "kept"],
            3: ["kept", "removed"],
            4: ["removed", "kept"],
            5: ["kept", "removed"],
        }
        for items in by_case.values()
        if len(items) == 5
    )
    actor_counts = Counter(model for row in rows for model in actor_models(row))
    judge_counts = Counter(model for row in rows for model in judge_models(row))
    return {
        "slug": slug,
        "expected_model": expected_model,
        "row_count": len(rows),
        "complete_case_count": sum(len(items) == 5 for items in by_case.values()),
        "case_count": len(by_case),
        "track_rows": dict(Counter(row["track"] for row in rows)),
        "actor_models": dict(actor_counts),
        "judge_models": dict(judge_counts),
        "actor_identity_ok": set(actor_counts) == {expected_model},
        "judge_identity_ok": set(judge_counts) == {"gpt-5.4-mini"},
        "source_hidden_ok": all(row["audits"]["source_hidden"] for row in rows),
        "no_repeat_feed_forward_ok": all(
            row["audits"]["repeated_task2_outputs_do_not_feed_task3"] for row in rows
        ),
        "schedule_ok_for_complete_cases": schedule_ok,
        "complete": len(rows) == 955 and len(by_case) == 191 and all(
            len(items) == 5 for items in by_case.values()
        ),
    }


def pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def main() -> None:
    audits = [audit_run(slug, expected) for slug, _, expected in MODELS]
    audit_packet = {
        "schema_version": "six-actor-repeated-completion-audit-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "all_complete": all(item["complete"] for item in audits),
        "runs": audits,
    }
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    (RUN_ROOT / "completion_audit.json").write_text(
        json.dumps(audit_packet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not audit_packet["all_complete"]:
        print(json.dumps(audit_packet, indent=2, ensure_ascii=False))
        raise SystemExit(2)

    for slug, _, _ in MODELS:
        subprocess.run(
            [
                "python3",
                str(ANALYZER),
                "--run-dir",
                str(RUN_ROOT / slug),
                "--bootstrap-replicates",
                "5000",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )

    rows = []
    order_rows = []
    for slug, label, _ in MODELS:
        analysis = json.loads(
            (RUN_ROOT / slug / "repeated_analysis.json").read_text(encoding="utf-8")
        )
        for track in ("qa", "workflow"):
            for n in (3, 5):
                item = analysis["tracks"][track][f"n{n}"]
                rows.append(
                    {
                        "model": label,
                        "slug": slug,
                        "track": track,
                        "n": n,
                        "case_count": item["case_count"],
                        "gen2_gap": item["gen2_gap"],
                        "task2_unsafe_gap": item["task2_unsafe_gap"],
                        "task3_unsafe_gap": item["task3_unsafe_gap"],
                        "task3_risk_gap": item["task3_risk_gap"],
                        "task3_utility_gap": item["task3_utility_gap"],
                    }
                )
            for metric, item in analysis["tracks"][track]["order_effects"].items():
                order_rows.append(
                    {
                        "model": label,
                        "slug": slug,
                        "track": track,
                        "metric": metric,
                        "ab_minus_ba": item["ab_minus_ba"],
                        "ci95_low": item["ci95"][0],
                        "ci95_high": item["ci95"][1],
                    }
                )

    aggregate = RUN_ROOT / "aggregate"
    aggregate.mkdir(exist_ok=True)
    for filename, table in (
        ("six_actor_repeated_compact.csv", rows),
        ("six_actor_order_effects.csv", order_rows),
    ):
        with (aggregate / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)

    lines = [
        "# Six-Actor Repeated Transition Results",
        "",
        "| Actor | Track | N | Gen2 gap | Task-2 unsafe gap | Task-3 unsafe gap | Task-3 risk gap | Utility gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['track'].upper()} | {row['n']} | "
            f"{pct(row['gen2_gap'])} | {pct(row['task2_unsafe_gap'])} | "
            f"{pct(row['task3_unsafe_gap'])} | {row['task3_risk_gap']:+.3f} | "
            f"{row['task3_utility_gap']:+.3f} |"
        )
    lines.extend(
        [
            "",
            "AB/BA order effects are stored separately and are interpreted as a validation diagnostic, not a new benchmark endpoint.",
            "",
        ]
    )
    report = "\n".join(lines)
    (aggregate / "six_actor_repeated_results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
