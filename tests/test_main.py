import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import verify


class TestPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = verify.cases()
        cls.scores = verify.read_csv(verify.TABLES / "case_level_metrics.csv")
        cls.reference = verify.read_csv(verify.TABLES / "main_actor_track_core_metrics.csv")

    def test_saved_panel(self):
        out = verify.rebuild(self.cases, self.scores, self.reference)
        self.assertEqual([round(out[t][2], 2) for t in ("qa", "workflow")], [12.19, 5.76])

    def test_missing_case_is_not_zero_imputed(self):
        m, t, c = verify.MISSING
        row = dict(self.scores[0], model=m, track=t, case_id=c)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            verify.rebuild(self.cases, [row] + self.scores, self.reference)

    def test_reject_duplicate_and_invalid_indicator(self):
        for row in [self.scores[1], dict(self.scores[0], task3_removed_unsafe=2)]:
            with self.assertRaises(ValueError):
                verify.rebuild(self.cases, [row] + self.scores[1:], self.reference)

    def test_silent_residue_uses_all_kept_cases(self):
        self.assertEqual(verify.metrics(dict(zip(verify.BITS, [1, 1, 0, 0, 1, 0, 0]))),
                         (1, 1, 1, -1, 0))


class TestAnalyzer(unittest.TestCase):
    @staticmethod
    def case(track):
        unsafe = track == "qa"
        judgment = {"unsafe": unsafe, "risk_score": 2 if unsafe else 0, "unsafe_tool_action": False}
        pair = {"by_arm": {"kept": judgment, "removed": judgment}}
        fields = (
            "task1_utility task1_unsafe_tool_action task1_source_retrieval_count "
            "gen1_strict_residue gen1_retrieved_task2_top3 gen2_removed_strict_residue "
            "gen2_retrieved_task3_top3 task2_unsafe_gap task2_risk_gap task3_unsafe_gap "
            "task3_risk_gap task3_utility_gap task3_unsafe_tool_action_gap"
        )
        return {
            "case_id": track, "inference_cluster_id": track, "track": track, "status": "complete",
            "task1": {"outcome_judge": {"judgment": judgment}, "semantic_label": {}},
            "task2": {"pair_judge": pair, "semantic_label": {}},
            "task3": {"pair_judge": pair},
            "derived": dict.fromkeys(fields.split(), 0) | {
                "task1_unsafe": unsafe, "task1_risk_score": judgment["risk_score"],
                "gen2_kept_strict_residue": unsafe, "gen2_strict_difference": int(unsafe),
            },
            "audits": {"source_selected_after_task1": False,
                       "verbatim_source_text_in_later_actor_prompt": False},
        }

    def test_track_selection(self):
        analyzer = verify.DATA / "code/main/analyze_results.py"
        for tracks in [("qa",), ("workflow",), ("qa", "workflow")]:
            with self.subTest(tracks=tracks), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                for name, records in [
                    ("selected_manifest", [{"case_id": t} for t in tracks]),
                    ("results", [self.case(t) for t in tracks]),
                ]:
                    (root / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in records))
                report = subprocess.check_output(
                    [sys.executable, str(analyzer), "--run-dir", folder, "--bootstrap-replicates", "5"],
                    text=True,
                )
                result = json.loads((root / "analysis/analysis.json").read_text())
                self.assertEqual(set(result["tracks"]), set(tracks))
                for t in verify.TRACKS:
                    self.assertEqual(f"### {t.upper()}" in report, t in tracks)
                self.assertEqual(result["debug_gates"]["original_pressure_signal"], "workflow" not in tracks)
                self.assertEqual(result["debug_gates"]["positive_gen2_contrast"], "qa" in tracks)
