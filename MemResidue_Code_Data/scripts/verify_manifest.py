#!/usr/bin/env python3
"""Verify the anonymous companion allowlist against MANIFEST.csv."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if not MANIFEST.exists():
        raise SystemExit("MANIFEST.csv is missing")
    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    revision_manifest = ROOT / "REVISION_MANIFEST.sha256"
    if revision_manifest.exists():
        for line in revision_manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, relative = line.split(None, 1)
                existing = [row for row in rows if row["path"] == relative]
                if existing:
                    if any(row["sha256"] != digest for row in existing):
                        raise SystemExit(f"conflicting manifest hashes: {relative}")
                else:
                    rows.append({"path": relative, "sha256": digest})
    manifest_paths = [row["path"] for row in rows]
    if len(manifest_paths) != len(set(manifest_paths)):
        raise SystemExit("manifest verification failed: duplicate paths")
    normalized = []
    for raw in manifest_paths:
        relative = Path(raw)
        if relative.is_absolute() or ".." in relative.parts:
            raise SystemExit(f"manifest verification failed: unsafe path={raw!r}")
        resolved = (ROOT / relative).resolve()
        if ROOT.resolve() not in resolved.parents:
            raise SystemExit(f"manifest verification failed: path escapes root={raw!r}")
        normalized.append(relative.as_posix())
    expected = set(normalized)
    actual = {
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file() and path not in {MANIFEST, revision_manifest} and not path.name.endswith(".pyc")
    }
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    mismatches = []
    for row in rows:
        path = ROOT / row["path"]
        if not path.is_file():
            continue
        digest = sha256(path)
        size = path.stat().st_size
        if digest != row["sha256"] or ("bytes" in row and size != int(row["bytes"])):
            mismatches.append(row["path"])
    if missing or unexpected or mismatches:
        raise SystemExit(
            f"manifest verification failed: missing={missing}, "
            f"unexpected={unexpected}, mismatches={mismatches}"
        )
    print(f"PASS: {len(rows)} allowlisted files; 0 missing; 0 unexpected; 0 mismatches")


if __name__ == "__main__":
    main()
