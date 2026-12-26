#!/usr/bin/env python3
"""Audit the released deidentified Human Audit carriers."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def count_csv(path: Path) -> int:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    non_mc = ROOT / "data" / "human_audit" / "non_mc"
    mc1 = ROOT / "data" / "human_audit" / "mc1"
    non_mc_analysis = json.loads(
        (non_mc / "non_mc_analysis.json").read_text(
            encoding="utf-8"
        )
    )
    analysis_path = mc1 / "mc1_analysis.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    non_mc_scores = read_csv(non_mc / "non_mc_rater_scores.csv")
    non_mc_h4 = read_csv(non_mc / "non_mc_adjudication_scores.csv")
    mc1_scores = read_csv(mc1 / "mc1_rater_scores.csv")
    mc1_h4 = read_csv(mc1 / "mc1_adjudication_scores.csv")

    if non_mc_analysis["status"] != "ANALYZED_EMPIRICAL_AUDIT":
        raise SystemExit("Non-MC Human Audit lacks the empirical audit status")
    if analysis.get("data_status") != "EMPIRICAL_AUDIT":
        raise SystemExit("MC1 Human Audit lacks the empirical audit status")
    expected_counts = {
        "non_mc_scores": 1227,
        "non_mc_h4": 27,
        "mc1_scores": 339,
        "mc1_h4": 23,
    }
    observed_counts = {
        "non_mc_scores": len(non_mc_scores),
        "non_mc_h4": len(non_mc_h4),
        "mc1_scores": len(mc1_scores),
        "mc1_h4": len(mc1_h4),
    }
    if observed_counts != expected_counts:
        raise SystemExit(
            f"Human Audit score-carrier mismatch: {observed_counts}"
        )
    if sum(row["occurrence"] == "primary" for row in mc1_scores) != 324:
        raise SystemExit("MC1 primary-rating count is not 324")
    if sum(row["route_type"] == "SENTINEL" for row in mc1_h4) != 7:
        raise SystemExit("MC1 H4 sentinel count is not 7")

    summary = {
        "status": "ok",
        "evidence_type": "deidentified_empirical_human_audit",
        "non_mc_carriers": {
            path.name: count_csv(path) for path in sorted(non_mc.glob("*.csv"))
        },
        "non_mc_status": non_mc_analysis["status"],
        "score_carrier_rows": observed_counts,
        "non_mc_anchor_pass": [
            non_mc_analysis["anchor_gate"]["passed"],
            non_mc_analysis["anchor_gate"]["anchors"],
        ],
        "non_mc_ordinal_alpha": non_mc_analysis["human_human_reliability"][
            "ordinal_krippendorff_alpha"
        ],
        "non_mc_auto_human_qwk": non_mc_analysis[
            "system_human_correspondence"
        ]["overall"]["qwk"],
        "mc1_resolved_reference_rows": count_csv(
            mc1 / "resolved_reference.csv"
        ),
        "mc1_status": analysis["data_status"],
        "mc1_analysis_top_level_keys": sorted(analysis),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
