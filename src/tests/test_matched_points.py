"""Tests for the comparison of matching points on the rank and score curves."""

import math
import unittest

from src.analysis import midpoint_change, matched_points


class MatchedPointTests(unittest.TestCase):
    def test_levels_mirror_between_a_fall_and_a_rise(self):
        steps = [0, 1, 2, 4, 8, 16, 32]
        fall = [10, 10, 10, 8, 5, 0, 1]
        rise = [-v for v in fall]
        a, b = matched_points.points(steps, fall, -1), matched_points.points(steps, rise, 1)
        self.assertEqual(a, b)
        # A tenth of the fall lies halfway between steps 2 and 4 in log step.
        self.assertAlmostEqual(a["start"][0], math.sqrt(8))
        self.assertAlmostEqual(a["middle"][0], 8)
        # The end is the extreme itself, at its own checkpoint.
        self.assertEqual(a["end"], (16, 5))
        # With a band, it is the first entry into the lowest tenth of the range.
        band = matched_points.points(steps, fall, -1, band=0.1)
        self.assertAlmostEqual(band["end"][0], math.exp(math.log(8) + 0.8 * math.log(2)))
        self.assertEqual([a[p][1] for p in matched_points.POINTS], [3, 4, 5])

    def test_first_interval_is_linear_in_step(self):
        self.assertEqual(matched_points.crossing([0, 1, 2], [0, 1, 1], 0.25, 1), (0.25, 1))
        self.assertEqual(matched_points.crossing([0, 1], [3, 1], 3, 1), (0.0, 0))
        with self.assertRaises(ValueError):
            matched_points.points([0, 1, 2, 4], [1, 1, 1, 0], 1)

    def test_bundled_summary(self):
        report = matched_points.verify()
        panels = report["panels"]
        primary = panels["primary"]
        self.assertEqual((primary["n"], primary["complete"]), (140, 24))
        for r in panels.values():
            for p in matched_points.POINTS:
                cell = r["points"][p]
                whole = cell["all"]
                self.assertEqual(whole["before"] + whole["same"] + whole["after"], r["n"])
                self.assertEqual(whole["first"], sum(c["first"] for c in cell["by_task"].values()))
                self.assertEqual(cell["other_n"], 4 * cell["own_n"])

    def test_spread_compares_the_tasks_of_a_complete_run(self):
        self.assertEqual(matched_points.factor([8, 2, 32]), 16)
        # A time before step one counts as step one.
        self.assertEqual(matched_points.factor([0.25, 4]), 4)
        steps = [0, 1, 2, 4, 8, 16, 32, 64, 128]
        curves = {}
        for i, task in enumerate(matched_points.TASKS):
            # Every rank falls between steps 2 and 4. The scores rise one checkpoint apart.
            score = [0.0] * len(steps)
            score[4 + i :] = [1.0] * (len(steps) - 4 - i)
            curves["size", "run", task] = {
                "steps": steps,
                "rank": [10, 10, 10] + [1] * 6,
                "score": score,
            }
        curves["size", "partial", "sva4"] = curves["size", "run", "sva4"]
        report = matched_points.spread(curves)
        self.assertEqual(report["runs"], 1)
        for p in matched_points.POINTS:
            cell = report[p]
            self.assertEqual((cell["rank"], cell["closer"], cell["rank_checkpoints"]), (1, 1, 1))
            self.assertEqual(cell["score_checkpoints"], 5)
            self.assertAlmostEqual(cell["ratio"], cell["score"], places=5)
        self.assertEqual(report["end"]["score"], 16)

    def test_bundled_spread(self):
        spread = matched_points.verify()["spread"]
        for name, runs in (("primary", 24), ("observed", 24), ("common", 30)):
            self.assertEqual(spread[name]["runs"], runs)
            for p in matched_points.POINTS:
                cell = spread[name][p]
                self.assertEqual(sum(c["runs"] for c in cell["by_size"].values()), runs)
                self.assertEqual(sum(c["closer"] for c in cell["by_size"].values()), cell["closer"])
                self.assertLessEqual(cell["interval"][0], cell["ratio"])
                self.assertLessEqual(cell["ratio"], cell["interval"][1])
        # The five ranks of a run start to fall closer together than its five scores start to rise.
        self.assertEqual(spread["primary"]["start"]["closer"], 24)
        self.assertEqual(spread["common"]["start"]["closer"], 30)
        for cell in spread["start"].values():
            self.assertEqual(cell["closer"], cell["runs"])

    def test_rise_after_bottom(self):
        later = matched_points.verify()["bottom"]["rise_after"]
        self.assertEqual(later["all"]["n"], 140)
        for key in ("n", "most", "half"):
            self.assertEqual(sum(c[key] for c in later["by_task"].values()), later["all"][key])
        # Induction reaches Bottom while its score is still rising. The other scores rise after Bottom.
        self.assertLess(later["by_task"]["induction"]["median"], 0.5)
        self.assertGreater(min(c["median"] for t, c in later["by_task"].items() if t != "induction"), 0.9)

    def test_middle_agrees_with_the_midpoint_used_elsewhere(self):
        for curve in midpoint_change.primary_curves().values():
            found = matched_points.points(curve["steps"], curve["score"], 1)
            self.assertEqual(found["middle"][1], midpoint_change.midpoint_index(curve["score"]))


if __name__ == "__main__":
    unittest.main()
