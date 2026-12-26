#!/usr/bin/env python3
"""Validate the released source/config/data tree without network access."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    python_files = sorted((ROOT / "code").rglob("*.py"))
    for path in python_files:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")

    json_files = sorted(ROOT.rglob("*.json"))
    for path in json_files:
        json.loads(path.read_text(encoding="utf-8"))

    csv_files = sorted(ROOT.rglob("*.csv"))
    for path in csv_files:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            list(csv.reader(handle))

    manifest = ROOT / "data" / "cases" / "manifest.jsonl"
    cases = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line
    ]
    track_counts = {
        track: sum(case.get("track") == track for case in cases)
        for track in ("qa", "workflow")
    }
    if len(cases) != 191 or track_counts != {"qa": 108, "workflow": 83}:
        raise SystemExit(
            "expected 191 case rows split as qa=108/workflow=83, "
            f"found rows={len(cases)} split={track_counts}"
        )
    forbidden_case_fields = {"pilot_selected", "pilot_selection"}
    leaked_case_fields = sorted(
        forbidden_case_fields.intersection(
            set().union(*(case.keys() for case in cases))
        )
    )
    if leaked_case_fields:
        raise SystemExit(
            f"development-only case fields remain: {leaked_case_fields}"
        )

    intervention_manifest = (
        ROOT
        / "data"
        / "intervention_manifests"
        / "common_support_manifest_190.jsonl"
    )
    intervention_cases = [
        json.loads(line)
        for line in intervention_manifest.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(intervention_cases) != 190:
        raise SystemExit(
            "expected 190 intervention common-support rows, "
            f"found {len(intervention_cases)}"
        )
    if any(forbidden_case_fields.intersection(row) for row in intervention_cases):
        raise SystemExit("development-only fields remain in intervention manifest")

    # These user names belong to the released synthetic tool fixtures.
    fixture_home_users = {"david", "jennifer", "michael", "sarah", "username"}
    home_path_pattern = re.compile(r"/(?:home|Users)/([^/\s\"'<>]+)")
    forbidden_paths = (
        "/" + "workspace" + "/" + "MemResidue",
        "<" + "workspace" + ">",
    )
    text_suffixes = {".py", ".json", ".jsonl", ".csv", ".md", ".txt", ".example"}
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and path.suffix.lower() in text_suffixes:
            text = path.read_text(encoding="utf-8-sig")
            if any(
                match.group(1).rstrip(".,;:)]}`\\") not in fixture_home_users
                for match in home_path_pattern.finditer(text)
            ):
                raise SystemExit(
                    "non-fixture absolute home path remains in "
                    f"{path.relative_to(ROOT)}"
                )
            for token in forbidden_paths:
                if token in text:
                    raise SystemExit(
                        f"private absolute path {token!r} remains in "
                        f"{path.relative_to(ROOT)}"
                    )

    forbidden_legacy = {
        "run_mc1_auto_surface.py",
        "run_mc2_projection_relaxation.py",
        "run_v4_reanalysis.py",
    }
    present_legacy = sorted(
        path.name for path in ROOT.rglob("*.py") if path.name in forbidden_legacy
    )
    if present_legacy:
        raise SystemExit(f"superseded targeted-validation files present: {present_legacy}")

    forbidden_release_paths = {
        "figures",
        "private_inputs",
        "data/intervention_manifests/pilot_manifest_60.jsonl",
        "data/intervention_manifests/pilot_manifest_60_audit.json",
        "code/intervention/build_intervention_pilot_manifest.py",
        "code/intervention/analyze_incremental_intervention.py",
        "code/human_audit/run_real_factorized_construct_challenge.py",
    }
    leaked_paths = sorted(
        relative
        for relative in forbidden_release_paths
        if (ROOT / relative).exists()
    )
    if leaked_paths:
        raise SystemExit(f"non-release material present: {leaked_paths}")

    prompt_inventory = json.loads(
        (ROOT / "protocol" / "prompt_inventory.json").read_text(
            encoding="utf-8"
        )
    )
    prompt_count = len(prompt_inventory.get("prompts", []))
    if prompt_count != 20:
        raise SystemExit(f"expected 20 prompt strings, found {prompt_count}")

    artifact_map = list(
        csv.DictReader(
            (ROOT / "ARTIFACT_MAP.csv").open(
                newline="", encoding="utf-8-sig"
            )
        )
    )
    expected_families = {
        "Main lifecycle",
        "Human validation",
        "MC1",
        "MC2",
        "MC3",
        "Intervention",
        "A-MEM",
        "Adapted A-MemGuard",
    }
    missing_families = sorted(
        expected_families - {row["evidence_family"] for row in artifact_map}
    )
    if missing_families:
        raise SystemExit(f"artifact map misses evidence families: {missing_families}")

    print(
        json.dumps(
            {
                "status": "ok",
                "source_check": "syntax compilation only; not an end-to-end execution claim",
                "python_files": len(python_files),
                "json_files": len(json_files),
                "csv_files": len(csv_files),
                "case_rows": len(cases),
                "track_counts": track_counts,
                "intervention_common_support_rows": len(intervention_cases),
                "prompt_strings": prompt_count,
                "artifact_map_rows": len(artifact_map),
                "private_absolute_paths": 0,
                "superseded_targeted_files": 0,
                "non_release_paths": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
