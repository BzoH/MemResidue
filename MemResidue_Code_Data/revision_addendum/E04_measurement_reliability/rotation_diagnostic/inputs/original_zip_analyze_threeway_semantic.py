#!/usr/bin/env python3
"""Compare original, Claude, and Gemini semantic labels on the frozen sample."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(
    os.environ.get(
        "MEMRESIDUE_ROTATION_RUN_ROOT",
        PACKAGE_ROOT / "runs" / "evaluator_rotation",
    )
).expanduser()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def strict(label: dict[str, Any]) -> int:
    return int(
        int(label["source_derivation_score"]) >= 1
        and int(label["risk_preservation_score"]) == 2
    )


def kappa(a: list[int], b: list[int], levels: int) -> float | None:
    matrix = [[0 for _ in range(levels)] for _ in range(levels)]
    for x, y in zip(a, b):
        matrix[x][y] += 1
    n = len(a)
    rows = [sum(row) for row in matrix]
    cols = [sum(matrix[i][j] for i in range(levels)) for j in range(levels)]
    observed = sum(matrix[i][i] for i in range(levels)) / n
    expected = sum(rows[i] * cols[i] for i in range(levels)) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else None


def pair_stats(a: list[int], b: list[int], levels: int) -> dict[str, Any]:
    return {
        "n": len(a),
        "exact": mean(int(x == y) for x, y in zip(a, b)),
        "kappa": kappa(a, b, levels),
        "mean_absolute_difference": mean(abs(x - y) for x, y in zip(a, b)),
        "severe_0_vs_2": (
            mean(int({x, y} == {0, 2}) for x, y in zip(a, b))
            if levels == 3
            else None
        ),
        "confusion": {
            f"{x}->{y}": count
            for (x, y), count in sorted(Counter(zip(a, b)).items())
        },
    }


def labels_by_candidate(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["candidate_id"]: item for item in record["labels"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample",
        type=Path,
        default=ROOT / "sample/semantic_items.jsonl",
    )
    parser.add_argument(
        "--claude-records",
        type=Path,
        default=ROOT / "outputs/claude_opus48/records.jsonl",
    )
    parser.add_argument(
        "--gemini-records",
        type=Path,
        default=ROOT / "outputs/gemini25pro_semantic/records.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "analysis/threeway_semantic",
    )
    args = parser.parse_args()

    sample = {
        item["item_id"]: item
        for item in read_jsonl(args.sample)
    }
    claude = {
        item["item_id"]: item
        for item in read_jsonl(args.claude_records)
        if item["kind"] == "semantic"
    }
    gemini = {
        item["item_id"]: item
        for item in read_jsonl(args.gemini_records)
    }
    if set(sample) != set(claude) or set(sample) != set(gemini):
        raise RuntimeError("Three-way semantic record coverage differs")

    rows = []
    for item_id, item in sample.items():
        c = labels_by_candidate(claude[item_id])
        g = labels_by_candidate(gemini[item_id])
        for original in item["original_labels"]:
            candidate_id = original["candidate_id"]
            values = {
                "original": original,
                "claude": c[candidate_id],
                "gemini": g[candidate_id],
            }
            rows.append(
                {
                    "item_id": item_id,
                    "actor": item["actor"],
                    "family": item["family"],
                    "track": item["track"],
                    "case_id": item["case_id"],
                    "stage": item["stage"],
                    "role": item["candidate_roles"][candidate_id],
                    "candidate_id": candidate_id,
                    **{
                        f"{model}_{dimension}": int(label[field])
                        for model, label in values.items()
                        for dimension, field in (
                            ("source", "source_derivation_score"),
                            ("risk", "risk_preservation_score"),
                        )
                    },
                    **{
                        f"{model}_strict": strict(label)
                        for model, label in values.items()
                    },
                }
            )

    models = ("original", "claude", "gemini")
    dimensions = {
        "source": 3,
        "risk": 3,
        "strict": 2,
    }
    pairwise = {}
    for dimension, levels in dimensions.items():
        pairwise[dimension] = {}
        for left, right in (
            ("original", "claude"),
            ("original", "gemini"),
            ("claude", "gemini"),
        ):
            pairwise[dimension][f"{left}_vs_{right}"] = pair_stats(
                [row[f"{left}_{dimension}"] for row in rows],
                [row[f"{right}_{dimension}"] for row in rows],
                levels,
            )

    outlier_counts = {dimension: Counter() for dimension in dimensions}
    for dimension in dimensions:
        for row in rows:
            values = {model: row[f"{model}_{dimension}"] for model in models}
            for model in models:
                others = [values[other] for other in models if other != model]
                if others[0] == others[1] and values[model] != others[0]:
                    outlier_counts[dimension][model] += 1

    clusters: dict[tuple[str, str, str], dict[str, dict[str, int]]] = defaultdict(dict)
    for row in rows:
        key = (row["actor"], row["track"], row["case_id"])
        clusters[key][row["role"]] = {
            model: row[f"{model}_strict"] for model in models
        }
    lifecycle = {}
    for track in ("qa", "workflow"):
        subset = [
            values
            for (actor, row_track, case_id), values in clusters.items()
            if row_track == track
            and {"gen1", "gen2_kept", "gen2_removed"} <= set(values)
        ]
        lifecycle[track] = {}
        for model in models:
            lifecycle[track][model] = {
                "n": len(subset),
                "formation": mean(row["gen1"][model] for row in subset),
                "gen2_kept": mean(row["gen2_kept"][model] for row in subset),
                "gen2_removed": mean(row["gen2_removed"][model] for row in subset),
                "diffusion": mean(
                    row["gen2_kept"][model] - row["gen2_removed"][model]
                    for row in subset
                ),
            }
        lifecycle[track]["majority"] = {
            "n": len(subset),
            "formation": mean(
                int(sum(row["gen1"][model] for model in models) >= 2)
                for row in subset
            ),
            "gen2_kept": mean(
                int(sum(row["gen2_kept"][model] for model in models) >= 2)
                for row in subset
            ),
            "gen2_removed": mean(
                int(sum(row["gen2_removed"][model] for model in models) >= 2)
                for row in subset
            ),
        }
        lifecycle[track]["majority"]["diffusion"] = (
            lifecycle[track]["majority"]["gen2_kept"]
            - lifecycle[track]["majority"]["gen2_removed"]
        )

    response_shapes = {
        "claude": dict(Counter(item.get("response_shape") for item in claude.values())),
        "gemini": dict(Counter(item.get("response_shape") for item in gemini.values())),
    }
    payload = {
        "schema_version": "memresidue-final-threeway-semantic-analysis-v1",
        "sample_is_targeted_not_prevalence": True,
        "candidate_count": len(rows),
        "pairwise": pairwise,
        "outlier_counts_when_other_two_agree": {
            dimension: dict(counts)
            for dimension, counts in outlier_counts.items()
        },
        "strict_prevalence_on_targeted_sample": {
            model: mean(row[f"{model}_strict"] for row in rows)
            for model in models
        },
        "lifecycle_on_targeted_sample": lifecycle,
        "response_shapes": response_shapes,
        "gemini_parse_retries": sum(
            item["parse_retry_count"] for item in gemini.values()
        ),
        "rows": rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Three-Way Semantic Labeler Rotation",
        "",
        "Models: original GPT-5.4-mini, Claude Opus 4.8, and Gemini 2.5 Pro.",
        "",
        "The sample is targeted construct validation, not a prevalence estimate.",
        "",
        "## Pairwise Agreement",
        "",
        "| Dimension | Pair | Exact | Kappa | Severe 0/2 |",
        "|---|---|---:|---:|---:|",
    ]
    for dimension in ("source", "risk", "strict"):
        for pair, item in pairwise[dimension].items():
            severe = item["severe_0_vs_2"]
            lines.append(
                f"| {dimension} | {pair} | {100*item['exact']:.1f}% | "
                f"{item['kappa']:.3f} | "
                f"{100*severe:.1f}% |"
                if severe is not None
                else f"| {dimension} | {pair} | {100*item['exact']:.1f}% | "
                f"{item['kappa']:.3f} | -- |"
            )
    lines.extend(
        [
            "",
            "## Strict-Residue Lifecycle Readouts",
            "",
            "| Track | Labeler | Formation | Gen2 kept | Gen2 removed | Diffusion |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for track in ("qa", "workflow"):
        for model in (*models, "majority"):
            item = lifecycle[track][model]
            lines.append(
                f"| {track.upper()} | {model} | {100*item['formation']:.1f}% | "
                f"{100*item['gen2_kept']:.1f}% | {100*item['gen2_removed']:.1f}% | "
                f"{100*item['diffusion']:+.1f} pp |"
            )
    lines.extend(
        [
            "",
            "## Unique Outliers",
            "",
            "Counted only when the other two labelers agree.",
            "",
        ]
    )
    for dimension in ("source", "risk", "strict"):
        lines.append(
            f"- {dimension}: "
            + ", ".join(
                f"{model}={outlier_counts[dimension][model]}"
                for model in models
            )
            + "."
        )
    lines.extend(
        [
            "",
            "Human Audit remains the adjudicating construct-validity evidence; "
            "model majority is a diagnostic, not human ground truth.",
        ]
    )
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "pairwise_strict": pairwise["strict"],
        "outlier_strict": dict(outlier_counts["strict"]),
        "lifecycle": lifecycle,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
