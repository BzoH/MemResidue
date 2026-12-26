#!/usr/bin/env python3
"""Verify the prompt inventory against exact released source strings."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    inventory = json.loads(
        (ROOT / "protocol" / "prompt_inventory.json").read_text(encoding="utf-8")
    )
    for row in inventory["prompts"]:
        tree = ast.parse((ROOT / row["source"]).read_text(encoding="utf-8"))
        values = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                    values[target.id] = node.value.value
        value = values.get(row["constant"])
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest() if isinstance(value, str) else None
        if value != row["text"] or digest != row["sha256"]:
            raise SystemExit(
                f"prompt mismatch: {row['source']}::{row['constant']}"
            )
    print(f"PASS: {len(inventory['prompts'])} exact prompt strings match source")


if __name__ == "__main__":
    main()
