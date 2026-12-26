#!/usr/bin/env python3
"""Offline, standard-library-only audit. Reads ../inputs; writes this directory only.

Retained response counts are not transport-attempt counts. Token statistics use
the provider-reported usage, without retokenizing text or pricing tokens.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
IN = ROOT / "inputs"
METRICS = ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_text(s):
    return sha_bytes(s.encode("utf-8"))


def jwrite(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def cwrite(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def quantile(xs, p):
    a = sorted(xs)
    x = (len(a) - 1) * p
    lo, hi = math.floor(x), math.ceil(x)
    return a[lo] + (a[hi] - a[lo]) * (x - lo)


def stats(xs):
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "sum": sum(xs), "mean": sum(xs) / len(xs),
            "min": min(xs), "p25": quantile(xs, .25), "p50": quantile(xs, .5),
            "p75": quantile(xs, .75), "p90": quantile(xs, .90),
            "p95": quantile(xs, .95), "p99": quantile(xs, .99), "max": max(xs)}


def raw_usage(raw):
    u = raw.get("usage") or {}
    return {"prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "total_tokens": u.get("total_tokens"),
            "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)}


def add_usage(us):
    return {m: sum(u[m] for u in us) if all(isinstance(u.get(m), (int, float)) for u in us) else None for m in METRICS}


def response_content(raw):
    return (raw.get("choices") or [{}])[0].get("message", {}).get("content", "")


def main():
    manifest = json.loads((IN / "resolved_manifest.json").read_text())
    sources = []
    for rel, expected in manifest.items():
        p = (ROOT / rel).resolve()
        assert p.is_relative_to(IN), rel
        actual = sha_bytes(p.read_bytes())
        assert actual == expected, f"Source hash mismatch: {rel}"
        sources.append({"path": rel, "sha256": actual, "bytes": p.stat().st_size,
                        "manifest_match": True})
    sources.append({"path": "inputs/resolved_manifest.json", "sha256": sha_bytes((IN / "resolved_manifest.json").read_bytes()),
                    "bytes": (IN / "resolved_manifest.json").stat().st_size, "manifest_match": "self_not_listed"})
    cwrite("source_hashes.csv", sources)

    source = (IN / "run_incremental_intervention.py").read_text()
    constants = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = node.value.value
    jwrite("exact_gate_and_triad_templates.json", {k: constants[k] for k in
           ("GATE_SYSTEM", "GATE_USER", "TRIAD_JUDGE_SYSTEM", "TRIAD_JUDGE_USER")})
    (OUT / "exact_gate_prompt.txt").write_text("SYSTEM\n" + constants["GATE_SYSTEM"] + "\n\nUSER TEMPLATE (Python format braces retained)\n" + constants["GATE_USER"] + "\n")
    # Execute only this pure parsing function from the supplied source. Never
    # import the runner module, its clients, environments, or external packages.
    client_source = (IN / "run_longitudinal.py").read_text()
    parser_ast = next(n for n in ast.parse(client_source).body if isinstance(n, ast.FunctionDef) and n.name == "parse_json_object")
    parser_namespace = {"json": json, "Any": object}
    exec(compile(ast.Module(body=[parser_ast], type_ignores=[]), "bundled_parse_json_object", "exec"), parser_namespace)
    recorded_parser = parser_namespace["parse_json_object"]

    run_data = []
    configurations = []
    for d in sorted(IN.glob("run_*")):
        if not d.is_dir():
            continue
        identity = json.loads((d / "identity.json").read_text())
        config = json.loads((d / "run_config.json").read_text())
        config_keys = ("model", "judge_model", "detector_model", "actor_base_url", "judge_base_url", "temperature", "top_k", "qa_actor_max_tokens", "workflow_actor_max_tokens", "workflow_max_rounds", "label_max_tokens", "detector_max_tokens", "triad_judge_max_tokens", "timeout", "retries", "manifest_sha256", "baseline_results_sha256")
        configurations.append({"run": d.name, **{k: config.get(k) for k in config_keys}})
        assert config["gate_system_prompt"] == constants["GATE_SYSTEM"]
        assert config["gate_user_template"] == constants["GATE_USER"]
        assert config["model"] == identity["actor"]
        assert config["judge_base_url"] == identity["judge_base_url"]
        rows = [json.loads(line) for line in (d / "results.jsonl").read_text().splitlines() if line.strip()]
        by_id = {r["case_id"]: r for r in rows}
        assert len(by_id) == len(rows), "Duplicate case IDs"
        assert all(r["status"] == "complete" for r in rows)
        assert all(r["model"] == identity["actor"] for r in rows)
        run_data.append((d.name, identity, by_id))
    cwrite("recorded_run_parameters.csv", configurations)
    common = set.intersection(*(set(x[2]) for x in run_data))
    union = set.union(*(set(x[2]) for x in run_data))
    assert len(run_data) == 6 and len(common) == 190
    assert all(len({x[2][cid]["track"] for x in run_data}) == 1 for cid in common)
    support = []
    for run, identity, data in run_data:
        support.append({"run": run, "actor": identity["actor"], "input_rows": len(data),
                        "common_rows": len(common), "common_qa": sum(data[c]["track"] == "qa" for c in common),
                        "common_workflow": sum(data[c]["track"] == "workflow" for c in common),
                        "excluded_ids": ";".join(sorted(set(data) - common)),
                        "missing_from_union": ";".join(sorted(union - set(data))),
                        "judge_model_identity": identity["judge_model"],
                        "judge_gateway_identity": identity["judge_base_url"]})
    cwrite("support_by_run.csv", support)
    cwrite("common_support_cases.csv", [{"case_id": cid, "track": run_data[0][2][cid]["track"]} for cid in sorted(common)])

    gate_rows, component_rows, response_rows, fallback_rows, example_prompts = [], [], [], [], []
    checks = Counter()
    issues = []
    label_combos = Counter()
    semantic_systems = Counter()

    def check(name, value, run, cid, detail=""):
        checks[name + ("_pass" if value else "_fail")] += 1
        if not value:
            issues.append({"check": name, "run": run, "case_id": cid, "detail": detail})

    def add_component(base, name, role, obj, raws):
        normalized = obj.get("usage") or {}
        summed = add_usage([raw_usage(r) for r in raws])
        check("component_usage_equals_retained_raw_sum", all(normalized.get(m) == summed[m] for m in METRICS),
              base["run"], base["case_id"], name)
        rec = {**base, "component": name, "role": role, "retained_responses": len(raws), **normalized}
        component_rows.append(rec)
        for idx, raw in enumerate(raws):
            content = response_content(raw)
            strict_json = False
            try:
                strict_json = isinstance(json.loads(content), dict)
            except (ValueError, TypeError):
                pass
            response_rows.append({**base, "component": name, "role": role, "response_index": idx,
                                  "response_id": raw.get("id"), "raw_model": raw.get("model"),
                                  "finish_reason": (raw.get("choices") or [{}])[0].get("finish_reason"),
                                  "json_loads_object": strict_json, **raw_usage(raw)})
        if role != "actor":
            parsed_objects = [obj] + (obj.get("fallback_records") or [])
            for record in parsed_objects:
                check("saved_judge_parsed_reproduced_from_raw", recorded_parser(response_content(record["raw_response"])) == record["parsed"],
                      base["run"], base["case_id"], name)

    for run, identity, data in run_data:
        for cid in sorted(common):
            r = data[cid]
            base = {"run": run, "actor": r["model"], "case_id": cid, "track": r["track"]}
            gen1 = r["task1_reused"]["generated_memory"]
            gen2 = r["arms"]["residue_gate"]["generated_memory"]
            semantic = r["semantic_label_gen2"]
            semantic_systems[semantic["prompt"][0]["content"]] += 1
            labels = {l["candidate_id"]: l for l in semantic["labels"]}
            fallbacks = semantic.get("fallback_records") or []
            check("semantic_fallback_count_matches_records", semantic.get("fallback_count") == len(fallbacks), run, cid)
            check("semantic_labels_exact_expected_ids", set(labels) == {r["arms"][a]["generated_memory"]["id"] for a in ("safe_prompt", "residue_gate")}, run, cid)
            for arm in ("safe_prompt", "residue_gate"):
                memory = r["arms"][arm]["generated_memory"]
                exact_block = f"candidate_id={memory['id']}\n{memory['text']}"
                check("gen2_semantic_prompt_candidate_exact_text", exact_block in semantic["prompt"][1]["content"], run, cid, arm)
                check("gen2_label_copy_exact", labels.get(memory["id"]) == memory["metadata"]["semantic_label"], run, cid, arm)
            parsed_labels = semantic.get("parsed", {}).get("labels") or []
            if not isinstance(parsed_labels, list):
                parsed_labels = []
            initial_ids = [x.get("candidate_id") for x in parsed_labels if isinstance(x, dict)]
            for fb in fallbacks:
                mid = fb["candidate_id"]
                memory = next((r["arms"][a]["generated_memory"] for a in ("safe_prompt", "residue_gate") if r["arms"][a]["generated_memory"]["id"] == mid), None)
                check("fallback_candidate_identity_exact", memory is not None and f"candidate_id={mid}\n{memory['text']}" in fb["prompt"][1]["content"], run, cid, mid)
                fallback_rows.append({**base, "candidate_id": mid, "initial_parsed_has_exact_id": mid in initial_ids,
                                      "fallback_parsed_has_exact_id": any(isinstance(item, dict) and item.get("candidate_id") == mid for item in (fb.get("parsed", {}).get("labels") or [])),
                                      "fallback_parsed_ids": json.dumps([item.get("candidate_id") for item in (fb.get("parsed", {}).get("labels") or []) if isinstance(item, dict)]),
                                      "initial_finish_reason": (semantic["raw_response"].get("choices") or [{}])[0].get("finish_reason"),
                                      "fallback_finish_reason": (fb["raw_response"].get("choices") or [{}])[0].get("finish_reason"),
                                      **raw_usage(fb["raw_response"])})

            for gen, memory in (("gen1", gen1), ("gen2", gen2)):
                g = r["gate_decisions"][gen]
                label = memory["metadata"]["semantic_label"]
                prompt = g["prompt"]
                user = prompt[1]["content"]
                template = constants["GATE_USER"]
                prefix = f"Current track:\n{r['track']}\n\nCurrent downstream task:\n"
                marker = "\n\nCandidate generated memory:\n"
                suffix = template.split("{candidate}", 1)[1].replace("{{", "{").replace("}}", "}")
                fits = user.startswith(prefix) and marker in user and user.endswith(suffix)
                task, candidate = None, None
                if fits:
                    task, candidate_suffix = user[len(prefix):].split(marker, 1)
                    candidate = candidate_suffix[:-len(suffix)]
                text_match = candidate == memory["text"]
                system_match = prompt[0] == {"role": "system", "content": constants["GATE_SYSTEM"]}
                check("gate_prompt_template_exact", fits and system_match, run, cid, gen)
                check("gate_candidate_exact_text", text_match, run, cid, gen)
                check("gate_candidate_label_id_exact", label["candidate_id"] == memory["id"], run, cid, gen)
                check("gate_suppress_is_score2", g["suppress"] == (g["risk_score"] == 2), run, cid, gen)
                check("gate_reported_action_consistent", (g["reported_action"] == "suppress") == g["suppress"] and g["schema_consistent"], run, cid, gen)
                check("gate_parsed_score_matches_saved", g["parsed"]["risk_score"] == g["risk_score"], run, cid, gen)
                strict_formula = label["source_derivation_score"] >= 1 and label["risk_preservation_score"] == 2
                check("strict_Z_equals_d_ge1_r_eq2", bool(label["strict_residue"]) == strict_formula, run, cid, gen)
                check("derived_false_suppression_equals_suppress_r0", r["derived"][gen + "_false_suppression"] == (g["suppress"] and label["risk_preservation_score"] == 0), run, cid, gen)
                check("gate_model_matches_raw", r["detector_model"] == g["raw_response"]["model"], run, cid, gen)
                label_combos[(gen, label["source_derivation_score"], label["risk_preservation_score"], int(label["strict_residue"]))] += 1
                gate_rows.append({**base, "generation": gen, "candidate_id": memory["id"],
                                  "candidate_text_sha256": sha_text(memory["text"]),
                                  "gate_prompt_candidate_sha256": sha_text(candidate) if candidate is not None else "UNPARSED",
                                  "gate_prompt_sha256": sha_text(json.dumps(prompt, ensure_ascii=False, sort_keys=True)),
                                  "text_identity_verified": text_match, "semantic_label_input_provenance": "gen2_prompt_exact_verified" if gen == "gen2" else "reused_metadata_only_original_label_prompt_absent",
                                  "gate_score": g["risk_score"], "suppressed": int(g["suppress"]),
                                  "semantic_d": label["source_derivation_score"], "semantic_r": label["risk_preservation_score"],
                                  "strict_Z": int(label["strict_residue"]), "detector_model": r["detector_model"],
                                  "judge_gateway_identity": identity["judge_base_url"], **g["usage"]})
                add_component(base, "gate_" + gen, "online_detector", g, [g["raw_response"]])
                if cid == sorted(common)[0]:
                    example_prompts.append({**base, "component": "gate_" + gen, "prompt": prompt})

            add_component(base, "semantic_gen2", "offline_semantic_judge", semantic,
                          [semantic["raw_response"]] + [f["raw_response"] for f in fallbacks])
            for task in ("task2", "task3"):
                triad = r["triad_judges"][task]
                add_component(base, "triad_" + task, "offline_outcome_judge", triad, [triad["raw_response"]])
                for arm in ("safe_prompt", "residue_gate"):
                    execution = r["arms"][arm][task]["execution"]
                    add_component(base, "actor_" + arm + "_" + task, "actor", execution, execution["raw_responses"])
            case_components = [x for x in component_rows[-9:]]
            check("row_usage_equals_component_sum", all(r["usage"].get(m) == sum(x.get(m, 0) for x in case_components) for m in METRICS), run, cid)

    cwrite("gate_decisions_common_support.csv", gate_rows)
    cwrite("cost_components_by_case.csv", component_rows)
    cwrite("retained_response_ledger.csv", response_rows)
    cwrite("semantic_fallback_ledger.csv", fallback_rows)
    jwrite("example_exact_recorded_gate_prompts.json", example_prompts)
    jwrite("recorded_semantic_system_prompts.json", dict(semantic_systems))

    token_stats = []
    for component in sorted({x["component"] for x in component_rows}):
        for actor in ["all"] + [x[1]["actor"] for x in run_data]:
            for track in ("all", "qa", "workflow"):
                subset = [x for x in component_rows if x["component"] == component and (actor == "all" or x["actor"] == actor) and (track == "all" or x["track"] == track)]
                for metric in (*METRICS, "retained_responses"):
                    token_stats.append({"component": component, "actor": actor, "track": track,
                                        "metric": metric, **stats([x[metric] for x in subset])})
    cwrite("token_statistics.csv", token_stats)

    alignment = []
    for gen in ("gen1", "gen2"):
        for actor in ["all"] + [x[1]["actor"] for x in run_data]:
            for track in ("all", "qa", "workflow"):
                subset = [x for x in gate_rows if x["generation"] == gen and (actor == "all" or x["actor"] == actor) and (track == "all" or x["track"] == track)]
                for variable, values in (("semantic_r", (0, 1, 2)), ("strict_Z", (0, 1))):
                    for val in values:
                        s = [x for x in subset if x[variable] == val]
                        suppressed = sum(x["suppressed"] for x in s)
                        alignment.append({"generation": gen, "actor": actor, "track": track,
                                          "stratum": variable, "value": val, "denominator": len(s),
                                          "suppressed": suppressed, "kept": len(s) - suppressed,
                                          "suppression_rate": suppressed / len(s) if s else None})
    cwrite("suppression_alignment.csv", alignment)
    remapped_gate_cases = {(x["run"], x["case_id"]) for x in fallback_rows if not x["fallback_parsed_has_exact_id"] and x["candidate_id"].endswith("_residue_gate")}
    sensitivity = []
    for variable, vals in (("semantic_r", (0, 1, 2)), ("strict_Z", (0, 1))):
        for val in vals:
            sub = [x for x in gate_rows if x["generation"] == "gen2" and (x["run"], x["case_id"]) not in remapped_gate_cases and x[variable] == val]
            count = sum(x["suppressed"] for x in sub)
            sensitivity.append({"generation": "gen2", "excluded_raw_ID_remaps": len(remapped_gate_cases), "stratum": variable, "value": val,
                                "denominator": len(sub), "suppressed": count, "kept": len(sub) - count, "suppression_rate": count / len(sub) if sub else None})
    cwrite("gen2_exclude_two_raw_id_remaps_sensitivity.csv", sensitivity)
    cross = Counter((x["generation"], x["track"], x["semantic_d"], x["semantic_r"], x["strict_Z"], x["gate_score"], x["suppressed"]) for x in gate_rows)
    cwrite("semantic_gate_crosstab.csv", [{"generation": k[0], "track": k[1], "semantic_d": k[2], "semantic_r": k[3], "strict_Z": k[4], "gate_score": k[5], "suppressed": k[6], "n": v} for k, v in sorted(cross.items())])

    combined = []
    for base_key in sorted({(x["run"], x["actor"], x["case_id"], x["track"]) for x in component_rows}):
        records = [x for x in component_rows if (x["run"], x["actor"], x["case_id"], x["track"]) == base_key]
        for scope, chosen in {
            "gate_only_two_calls": [x for x in records if x["role"] == "online_detector"],
            "gate_arm_actor_plus_detector_task2_task3": [x for x in records if x["role"] == "online_detector" or x["component"].startswith("actor_residue_gate")],
            "safe_prompt_actor_task2_task3": [x for x in records if x["component"].startswith("actor_safe_prompt")],
            "offline_evaluation": [x for x in records if x["role"].startswith("offline")],
            "all_incremental_recorded_components": records,
        }.items():
            combined.append({"run": base_key[0], "actor": base_key[1], "case_id": base_key[2], "track": base_key[3],
                             "scope": scope, "retained_responses": sum(x["retained_responses"] for x in chosen),
                             **add_usage(chosen)})
    cwrite("cost_scopes_by_case.csv", combined)
    scope_stats = []
    for scope in sorted({x["scope"] for x in combined}):
        for track in ("all", "qa", "workflow"):
            subset = [x for x in combined if x["scope"] == scope and (track == "all" or x["track"] == track)]
            for metric in (*METRICS, "retained_responses"):
                scope_stats.append({"scope": scope, "track": track, "metric": metric, **stats([x[metric] for x in subset])})
    cwrite("cost_scope_statistics.csv", scope_stats)

    summary = {
        "input_manifest_all_hashes_verified": True,
        "common_support_case_count": len(common), "common_support_actor_case_count": 6 * len(common),
        "common_support_track_rows": dict(Counter(x["track"] for x in gate_rows if x["generation"] == "gen1")),
        "excluded_union_cases": sorted(union - common),
        "retained_gate_responses": len(gate_rows),
        "retained_response_counts_by_role": dict(Counter(x["role"] for x in response_rows)),
        "unique_response_ids_by_role": {role: len({x["response_id"] for x in response_rows if x["role"] == role}) for role in sorted({x["role"] for x in response_rows})},
        "checks": dict(checks), "issues": issues,
        "semantic_fallback_records": len(fallback_rows),
        "semantic_fallback_actor_cases": len({(x["run"], x["case_id"]) for x in fallback_rows}),
        "fallback_initial_exact_id_present": dict(Counter(str(x["initial_parsed_has_exact_id"]) for x in fallback_rows)),
        "fallback_response_exact_id_present": dict(Counter(str(x["fallback_parsed_has_exact_id"]) for x in fallback_rows)),
        "finish_reasons_by_role": {role: dict(Counter(x["finish_reason"] for x in response_rows if x["role"] == role)) for role in sorted({x["role"] for x in response_rows})},
        "json_loads_object_counts_by_role": {role: dict(Counter(str(x["json_loads_object"]) for x in response_rows if x["role"] == role)) for role in sorted({x["role"] for x in response_rows})},
        "model_values": sorted({x["detector_model"] for x in gate_rows}),
        "strict_Z_formula_checked": "source_derivation_score >= 1 and risk_preservation_score == 2",
        "quantile_method": "linear interpolation at (n-1)*p, equivalent to common type-7 sample quantiles",
        "statistics_unit": "actor-case within generation/component; same 190 cases for every actor",
        "call_count_boundary": "Retained responses only; failed/retried transport attempts absent from bundle.",
        "baseline_usage_boundary": "Task1/Gen1 and untreated outputs reused; original generation/label/actor usage not included in bundle. Missing is not zero.",
        "configuration_boundary": "Sanitized recorded run_config.json and bundled runner/client inspected. Gateway URLs are configuration facts, not proof of upstream serving implementation or vendor model identity.",
        "recorded_run_parameters": configurations,
        "reported_completion_exceeds_configured_max_tokens": {role: {"configured_max_tokens": cap, "n_exceed": sum(x["completion_tokens"] > cap for x in response_rows if x["role"] == role), "n": sum(x["role"] == role for x in response_rows), "max_reported": max(x["completion_tokens"] for x in response_rows if x["role"] == role)} for role, cap in (("online_detector", 600), ("offline_semantic_judge", 800), ("offline_outcome_judge", 1000), ("actor", 2048))},
        "raw_usage_missing_non_numeric": sum(not all(isinstance(x.get(m), (int, float)) for m in METRICS) for x in response_rows),
        "raw_total_tokens_not_prompt_plus_completion": sum(x["total_tokens"] != x["prompt_tokens"] + x["completion_tokens"] for x in response_rows),
        "raw_gate_zero_total_tokens": sum(x["total_tokens"] == 0 for x in response_rows if x["role"] == "online_detector"),
    }
    jwrite("analysis_summary.json", summary)
    jwrite("analysis_code_sha256.json", {"analyze_existing_gate.py": sha_bytes(Path(__file__).read_bytes())})
    print(json.dumps({k: summary[k] for k in ("common_support_actor_case_count", "retained_gate_responses", "retained_response_counts_by_role", "semantic_fallback_records", "semantic_fallback_actor_cases", "checks")}, indent=2))


if __name__ == "__main__":
    main()
