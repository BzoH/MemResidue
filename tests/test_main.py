import unittest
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
