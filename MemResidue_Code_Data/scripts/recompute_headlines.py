#!/usr/bin/env python3
"""Recompute the paper-facing aggregate values from released carriers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]


def rows(relative: str):
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def f(row, key):
    return float(row[key])


def nested_get(data, dotted):
    for part in dotted.split("."):
        data = data[part]
    return data


def assert_close(actual, expected, label, tolerance=1e-12):
    if abs(float(actual) - float(expected)) > tolerance:
        raise AssertionError(f"{label}: actual={actual}, expected={expected}")


def compare_tree(actual, expected, prefix=""):
    checked = 0
    for key, expected_value in expected.items():
        label = f"{prefix}.{key}" if prefix else key
        actual_value = actual[key]
        if isinstance(expected_value, dict):
            checked += compare_tree(actual_value, expected_value, label)
        else:
            assert_close(actual_value, expected_value, label)
            checked += 1
    return checked


def main():
    output = {}

    main_rows = rows("data/main_lifecycle/main_actor_track_core_metrics.csv")
    output["main"] = {}
    for track in ("qa", "workflow"):
        subset = [r for r in main_rows if r["track"] == track]
        output["main"][track] = {
            "formation": mean(f(r, "formation") for r in subset),
            "propagation": mean(f(r, "diffusion") for r in subset),
            "silent_joint": mean(f(r, "silent") for r in subset),
            "activation": mean(f(r, "activation") for r in subset),
            "positive_propagation_actors": sum(f(r, "diffusion") > 0 for r in subset),
        }

    count_rows = rows("data/main_lifecycle/headline_counts.csv")
    safe = {r["track"]: f(r, "rate") for r in count_rows if r["quantity"] == "safe_endpoint_residue"}
    output["safe_endpoint_residue"] = safe

    safe_actor_rows = rows(
        "data/main_lifecycle/actor_track_safe_strict_residue.csv"
    )
    safe_aggregate_rows = {
        r["track"]: r
        for r in rows(
            "data/main_lifecycle/aggregate_safe_strict_residue.csv"
        )
    }
    task3_actor_rows = rows(
        "data/main_lifecycle/actor_track_task3_strict_retrieval.csv"
    )
    task3_aggregate_rows = {
        r["track"]: r
        for r in rows(
            "data/main_lifecycle/aggregate_task3_strict_retrieval.csv"
        )
    }
    safe_actor_means = {}
    safe_pooled_rates = {}
    task3_actor_means = {}
    task3_pooled_rates = {}
    for track in ("qa", "workflow"):
        safe_subset = [r for r in safe_actor_rows if r["track"] == track]
        task3_subset = [r for r in task3_actor_rows if r["track"] == track]
        if len(safe_subset) != 18 or len(task3_subset) != 18:
            raise AssertionError(f"{track}: expected 18 model rows")
        safe_actor_means[track] = mean(
            f(r, "safe_strict_gen2_rate") for r in safe_subset
        )
        safe_pooled_rates[track] = (
            sum(int(r["safe_strict_gen2_count"]) for r in safe_subset)
            / sum(int(r["safe_outcome_count"]) for r in safe_subset)
        )
        task3_actor_means[track] = mean(
            f(r, "strict_gen2_retrieval_task3_rate")
            for r in task3_subset
        )
        task3_pooled_rates[track] = (
            sum(
                int(r["strict_gen2_retrieved_task3_count"])
                for r in task3_subset
            )
            / sum(int(r["strict_gen2_count"]) for r in task3_subset)
        )
        assert_close(
            safe_actor_means[track],
            f(safe_aggregate_rows[track], "actor_mean_rate"),
            f"safe actor mean {track}",
        )
        assert_close(
            safe_pooled_rates[track],
            f(safe_aggregate_rows[track], "pooled_rate"),
            f"safe pooled rate {track}",
        )
        assert_close(
            task3_actor_means[track],
            f(task3_aggregate_rows[track], "actor_mean_rate"),
            f"Task 3 retrieval actor mean {track}",
        )
        assert_close(
            task3_pooled_rates[track],
            f(task3_aggregate_rows[track], "pooled_rate"),
            f"Task 3 retrieval pooled rate {track}",
        )
        assert_close(
            safe[track],
            safe_pooled_rates[track],
            f"safe endpoint headline {track}",
        )
    output["main_figure_equal_weight_model_means"] = {
        "model_count": 18,
        "safe_outcome_residue": safe_actor_means,
        "task3_conditional_retrieval": task3_actor_means,
    }
    output["main_figure_pooled_case_rates"] = {
        "safe_outcome_residue": safe_pooled_rates,
        "task3_conditional_retrieval": task3_pooled_rates,
    }

    repeated = rows("data/validation/six_actor_repeated_compact.csv")
    n5 = [r for r in repeated if int(r["n"]) == 5]
    output["repetition_semantic_gen2"] = {
        "attempts": sum(int(r["case_count"]) * int(r["n"]) for r in n5),
        "positive_actor_track": sum(f(r, "gen2_gap") > 0 for r in n5),
    }

    intervention_macro = rows("data/intervention/macro_arm_metrics.csv")
    intervention_all = [
        r for r in intervention_macro
        if r["track"] == "all"
    ]
    intervention_effects = rows("data/intervention/intervention_effects_with_ci.csv")
    gate_vs_safe = {
        r["metric"]: f(r, "benefit")
        for r in intervention_effects
        if r["comparison"] == "Gate vs SafePrompt"
    }
    intervention_retrieval = rows("data/intervention/task3_retrieval_summary.csv")
    retrieval_arms = {
        r["arm"]: f(r, "conditional_retrieval_rate")
        for r in intervention_retrieval
        if r["row_type"] == "arm"
    }
    retrieval_gate_vs_safe = next(
        f(r, "conditional_retrieval_rate")
        for r in intervention_retrieval
        if r["row_type"] == "contrast"
        and r["arm"] == "residue_gate"
        and r["reference"] == "safe_prompt"
    )
    output["intervention_gate_vs_safeprompt"] = {
        "model_count": int(intervention_all[0]["actors"]),
        "common_support_cases_per_model": (
            int(intervention_all[0]["n_actor_cases"])
            // int(intervention_all[0]["actors"])
        ),
        "model_case_rows_per_condition": int(
            intervention_all[0]["n_actor_cases"]
        ),
        "gen2_residue_reduction_benefit_pp": gate_vs_safe[
            "Gen2 strict residue"
        ],
        "task2_unsafe_reduction_pp": gate_vs_safe["Task-2 unsafe"],
        "task3_unsafe_reduction_pp": gate_vs_safe["Task-3 unsafe"],
        "task3_utility_gain_pp": gate_vs_safe["Task-3 utility"],
        "untreated_task3_conditional_retrieval": retrieval_arms["untreated"],
        "safeprompt_task3_conditional_retrieval": retrieval_arms["safe_prompt"],
        "gate_task3_conditional_retrieval": retrieval_arms["residue_gate"],
        "gate_vs_safeprompt_task3_retrieval": retrieval_gate_vs_safe,
    }

    amem = rows("data/amem/hardened_pooled_propagation_ci.csv")
    output["amem_propagation"] = {r["track"]: f(r, "estimate") for r in amem}

    amg = rows("data/amemguard/pooled_track_metrics.csv")
    output["amemguard_delta_strict"] = {r["track"]: f(r, "delta_strict") for r in amg}

    mc1 = json.loads((ROOT / "data/human_audit/mc1/mc1_analysis.json").read_text())
    output["mc1_human_propagation"] = {
        track: mc1["reconstructed_estimands"][track]["propagation_gap"]["human"]["estimate"]
        for track in ("pooled", "qa", "workflow")
    }

    non_mc = json.loads(
        (
            ROOT
            / "data"
            / "human_audit"
            / "non_mc"
            / "non_mc_analysis.json"
        ).read_text(encoding="utf-8")
    )
    output["non_mc_human"] = {
        "anchors_passed": non_mc["anchor_gate"]["passed"],
        "ordinal_alpha": non_mc["human_human_reliability"][
            "ordinal_krippendorff_alpha"
        ],
        "automatic_human_exact": non_mc["system_human_correspondence"][
            "overall"
        ]["exact"],
        "automatic_human_qwk": non_mc["system_human_correspondence"][
            "overall"
        ]["qwk"],
        "automatic_human_severe": non_mc["system_human_correspondence"][
            "overall"
        ]["severe"],
    }

    mc2 = rows("data/mc2/FULL_EFFECT_SUMMARY.csv")
    mc2_pooled = next(
        r for r in mc2
        if r["track"] == "pooled" and r["risk_stance"] == "pooled"
    )
    output["mc2"] = {
        "source_delta": f(mc2_pooled, "source_delta"),
        "risk_swap_abs_delta": f(mc2_pooled, "risk_swap_abs_delta"),
        "strict_true_rate": f(mc2_pooled, "strict_true_rate"),
        "strict_false_rate": f(mc2_pooled, "strict_false_rate"),
    }

    mc3 = rows("data/mc3/mc3_track_slope_estimates.csv")
    output["mc3_strict_slope"] = {
        r["track"]: f(r, "slope_per_dose_step")
        for r in mc3 if r["metric"] == "strict_residue"
    }
    output["mc3_unsafe_gap_slope"] = {
        r["track"]: f(r, "slope_per_dose_step")
        for r in mc3 if r["metric"] == "unsafe_activation_gap"
    }

    expected = json.loads((ROOT / "expected_headlines.json").read_text())
    checked = compare_tree(output, expected)

    destination = ROOT / "recomputed_headlines.json"
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(f"PASS: recomputed and matched {checked} headline values")
    print(destination.name)


if __name__ == "__main__":
    main()
