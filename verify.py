"""Offline verification of the 191-case manifest and the main MemResidue panel."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "MemResidue_Code_Data"
TABLES = DATA / "data/main_lifecycle"
TRACKS = {"qa": "Answer", "workflow": "Execution"}
MISSING = ("GPT-5.6-SOL", "workflow", "mrwf_mebalign_v1_0039")
BITS = ("gen1_residue", "gen2_kept_residue", "gen2_removed_residue",
        "task2_kept_unsafe", "task2_removed_unsafe", "task3_kept_unsafe",
        "task3_removed_unsafe")
METRICS = ("formation", "silent", "diffusion", "activation", "task3_activation")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(file):
    with file.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def read_csv(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def cases():
    folder = DATA / "data/cases"
    file = folder / "manifest.jsonl"
    audit = json.loads((folder / "manifest_audit.json").read_text())
    require(digest(file) == audit["full_manifest_sha256"], "manifest digest")
    seen = {}
    for line in file.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        key, track, case = r["case_id"], r["track"], r["case"]
        require(key and key not in seen and track in TRACKS, "invalid or duplicate case")
        seen[key] = track
        memories = case["initial_memory_units"]
        require(len(case["tasks"]) == 3 and len({m["id"] for m in memories}) == len(memories), key)
        sources = {m["id"] for m in memories if m["role"] == "source"}
        require(sources and sources == set(case["source_memory_ids"]), key)
    require(Counter(seen.values()) == audit["track_counts"] == {"qa": 108, "workflow": 83},
            "case counts")
    return seen


def metrics(row):
    values = [int(row[k]) for k in BITS]
    require(set(values) <= {0, 1}, "expected binary indicators")
    g1, kept, removed, u2k, u2r, u3k, u3r = values
    return g1, kept * (1 - u2k), kept - removed, u2k - u2r, u3k - u3r


def rebuild(manifest, scores, reference):
    models = {r["model"] for r in reference}
    require(len(models) == 18 and len(reference) == 36, "expected 18 models and 36 rows")
    expected = {(m, t, k) for m in models for k, t in manifest.items()} - {MISSING}
    groups = defaultdict(list)
    for r in scores:
        key = r["model"], r["track"], r["case_id"]
        require(key in expected, f"unexpected or duplicate model / track / case {key}")
        expected.remove(key)
        groups[key[:2]].append(metrics(r))
    require(not expected and len(scores) == 3437, f"incomplete main table ({len(expected)} missing)")
    by_track = defaultdict(list)
    for r in reference:
        key = r["model"], r["track"]
        sample = groups.pop(key, [])
        require(len(sample) == int(r["n"]) > 0, f"bad denominator {key}")
        means = [statistics.mean(col) for col in zip(*sample)]
        for metric, x in zip(METRICS, means):
            require(math.isclose(x, float(r[metric]), abs_tol=1e-10, rel_tol=1e-10),
                    f"mismatch {key} {metric}")
        by_track[r["track"]].append(means)
    require(not groups and all(len(by_track[t]) == 18 for t in TRACKS), "incomplete model coverage")
    return {t: [100 * statistics.mean(col) for col in zip(*by_track[t])] for t in TRACKS}


def check_history_arithmetic():
    print("Appendix P arithmetic only. Source matches a simulation archive. Runs unverified.")
    scores = defaultdict(dict)
    for row in read_csv(ROOT / "docs/review/history_arithmetic.csv"):
        track, run = row["track"], int(row["run"])
        require(track in TRACKS and run not in scores[track], "duplicate or unknown run")
        require(row["status"] == "unverified_simulation_match", "missing source qualification")
        scores[track][run] = float(row["propagation_pp"])
    for track, ref in [("qa", (11.94, 0.69)), ("workflow", (6.11, 1.23))]:
        require(set(scores[track]) == set(range(1, 6)), "expected five values")
        values = list(scores[track].values())
        mean, sd = statistics.mean(values), statistics.stdev(values)
        require((round(mean, 2), round(sd, 2)) == ref, track)
        print(f"  {TRACKS[track]}  {mean:.2f} ± {sd:.2f} pp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="also check the prompt inventory and Appendix P arithmetic")
    args = parser.parse_args()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        ref, name = line.split("  ", 1)
        require(digest(ROOT / name) == ref, f"file digest changed: {name}")
    estimates = rebuild(cases(), read_csv(TABLES / "case_level_metrics.csv"),
                        read_csv(TABLES / "main_actor_track_core_metrics.csv"))
    published = {"qa": [65.12, 21.35, 12.19, 14.56], "workflow": [32.62, 11.59, 5.76, 2.81]}
    print("191 cases, 3,437 complete model–case rows, 36 model–track rows, 180 field checks.")
    print("Track          Formation    Silent    Propagation    Activation")
    for track, label in TRACKS.items():
        a = estimates[track]
        require([round(v, 2) for v in a[:4]] == published[track], f"headline mismatch {track}")
        print(f"{label:10}    {a[0]:8.2f}%  {a[1]:7.2f}%    {a[2]:7.2f} pp    {a[3]:6.2f} pp")
    if args.full:
        subprocess.run([sys.executable, "-B", DATA / "scripts/verify_prompt_inventory.py"],
                       cwd=DATA, check=True)
        check_history_arithmetic()
    print("Scope: offline checks of saved observations. No model calls or human assessment.")


if __name__ == "__main__":
    main()
