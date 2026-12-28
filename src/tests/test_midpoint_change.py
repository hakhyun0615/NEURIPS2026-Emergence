"""Checks for the rank change in the interval of the behavioral midpoint."""

import unittest

import numpy as np

from src.analysis import midpoint_change


def curve(rank, score):
    return {"steps": list(range(len(rank))), "rank": rank, "score": score}


class CoincidenceChecks(unittest.TestCase):
    def test_midpoint_uses_the_first_observation_at_half_the_gain(self):
        # The baseline is the mean of the first three scores, and the peak is 4.
        self.assertEqual(midpoint_change.midpoint_index([0, 0, 0, 1, 2, 4, 3]), 4)
        with self.assertRaisesRegex(ValueError, "never rises"):
            midpoint_change.midpoint_index([1, 1, 1, 1])

    def test_change_is_a_fraction_of_the_rank_range(self):
        np.testing.assert_allclose(midpoint_change.changes([10, 6, 8, 2]), [-0.5, 0.25, -0.75])

    def test_own_and_other_curves_share_the_interval(self):
        flat = [5, 5, 5, 5, 5, 4]
        curves = {}
        for task in midpoint_change.TASKS:
            # Only the first task's score rises early, and only its rank falls there.
            early = task == midpoint_change.TASKS[0]
            score = [0, 0, 0, 4, 4, 4] if early else [0, 0, 0, 0, 0, 4]
            rank = [8, 8, 8, 2, 2, 2] if early else flat
            curves["size", "run", task] = curve(rank, score)
        rows = {r["task"]: r for r in midpoint_change.records(curves)}
        first = rows[midpoint_change.TASKS[0]]
        self.assertEqual(first["interval"], [2, 3])
        self.assertAlmostEqual(first["own"], -1.0)
        self.assertAlmostEqual(first["others"], 0.0)
        self.assertTrue(first["falls_most"] and first["largest_drop"])
        other = rows[midpoint_change.TASKS[1]]
        self.assertEqual(other["interval"], [4, 5])
        self.assertAlmostEqual(other["own"], -1.0)
        self.assertAlmostEqual(other["others"], -0.75)

    def test_incomplete_runs_have_no_comparison(self):
        curves = {("size", "run", "induction"): curve([8, 8, 8, 2], [0, 0, 0, 4])}
        (row,) = midpoint_change.records(curves)
        self.assertNotIn("others", row)
        self.assertAlmostEqual(row["own"], -1.0)

    def test_one_run_per_stratum_gives_no_interval(self):
        curves = {
            ("size", "run", task): curve([8, 8, 8, 2 + i], [0, 0, 0, 4])
            for i, task in enumerate(midpoint_change.TASKS)
        }
        report = midpoint_change.panel(curves, detail=True)
        self.assertEqual((report["own"]["all"]["n"], report["complete_runs"]), (5, 1))
        self.assertIsNone(report["paired"]["all"]["difference"]["interval"])
        self.assertEqual(report["own"]["all"]["falls"], 5)
        self.assertEqual(midpoint_change.panel(curves), {"paired": {"all": report["paired"]["all"]}})

    def test_lag_moves_to_the_neighboring_interval(self):
        curves = {
            ("size", "run", task): curve([9, 8, 7, 6, 2, 2], [0, 0, 0, 1, 4, 4])
            for task in midpoint_change.TASKS
        }
        here = midpoint_change.records(curves)[0]
        before = midpoint_change.records(curves, lag=-1)[0]
        self.assertEqual((here["interval"], before["interval"]), ([3, 4], [2, 3]))
        self.assertAlmostEqual(here["rise"], 0.75)
        self.assertAlmostEqual(before["rise"], 0.25)
        # No interval exists five steps before the midpoint or two steps after it.
        self.assertEqual(midpoint_change.records(curves, lag=-5), [])
        self.assertEqual(midpoint_change.records(curves, lag=2), [])

    def test_rank_correlation_handles_ties(self):
        self.assertAlmostEqual(midpoint_change.spearman([1, 2, 2, 4], [10, 20, 20, 40]), 1.0)
        self.assertAlmostEqual(midpoint_change.spearman([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertIsNone(midpoint_change.spearman([5, 5, 5], [1, 2, 3]))

    def test_trough_is_the_first_low_point_that_does_not_fall_further(self):
        # A fall of 5% is too small, and the fifth checkpoint is the first that counts.
        self.assertIsNone(midpoint_change.first_trough([10, 10, 10, 9.6, 9.5, 9.6, 9.7]))
        self.assertEqual(midpoint_change.first_trough([10, 10, 10, 8, 7, 6, 6.5, 3, 4]), 5)
        self.assertEqual(midpoint_change.first_trough([10, 10, 10, 5, 8, 8, 9]), 4)

    def test_bundled_summary_matches_the_saved_curves(self):
        report = midpoint_change.verify()
        paired = report["primary"]["paired"]["all"]
        self.assertEqual((paired["n"], paired["runs"]), (120, 24))
        self.assertLess(paired["difference"]["interval"][1], 0)
        self.assertEqual(report["primary"]["own"]["all"]["n"], 140)
        # The midpoint interval of the lag table repeats the main comparison.
        here = report["primary"]["lags"]["0"]["all"]
        self.assertEqual(here["difference"], paired["difference"])
        unit = report["scaled"]["unit"]["0"]
        self.assertEqual(unit["all"]["n"], report["scaled"]["raw"]["0"]["all"]["n"])
        self.assertLess(unit["induction"]["difference"]["interval"][1], 0)
        facts = report["facts"]
        trough = facts["trough"]
        self.assertEqual(sum(trough["steps"].values()), 140)
        self.assertEqual(sum(g["n"] for g in trough["by_task"].values()), 140)
        self.assertLess(trough["is_minimum"], 140)
        self.assertGreater(facts["leading"]["share"]["64"], facts["leading"]["share"]["0"])


if __name__ == "__main__":
    unittest.main()
