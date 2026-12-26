#!/usr/bin/env python3
"""Extract exact module-level prompt strings from released source."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "protocol" / "prompt_inventory.json"
SOURCE_FILES = (
    "code/main/run_longitudinal.py",
    "code/intervention/run_incremental_intervention.py",
    "code/amem/run_amem_transfer.py",
    "code/amemguard/amemguard_adapter.py",
)
NAME_MARKERS = ("PROMPT", "SYSTEM", "USER", "GUIDANCE")


def main() -> None:
    rows = []
    for relative in SOURCE_FILES:
        path = ROOT / relative
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        for node in tree.body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            name = target.id
            value = ast.literal_eval(node.value) if isinstance(node.value, ast.Constant) else None
            if not isinstance(value, str) or not any(marker in name for marker in NAME_MARKERS):
                continue
            rows.append(
                {
                    "source": relative,
                    "constant": name,
                    "sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
                    "text": value,
                }
            )
    payload = {"schema_version": "memresidue-prompt-inventory-v1", "prompts": rows}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE: {OUTPUT.relative_to(ROOT)} with {len(rows)} prompt strings")


if __name__ == "__main__":
    main()
