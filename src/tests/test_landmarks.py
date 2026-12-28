"""Offline tests for recovery, symmetric selection and paired interventions."""

import unittest

from src.analysis import landmarks, grid_coverage
from src.interventions import landmark_plan as plan


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = grid_coverage.verify()

    def test_replaced_curve_and_unavailable_checkpoint(self):
        curves = grid_coverage.parse_curves(grid_coverage.HISTORY)
        ids = set(grid_coverage.records())
        missing = {(k, s) for k in ids for s in grid_coverage.STEPS} - set(curves)
        self.assertEqual(missing, {(f"pythia-410m/{t}/seed9", 40000) for t in plan.TASKS})
        self.assertEqual(
            {
                s
                for (k, s), (_, _, origin) in curves.items()
                if k == "pythia-410m/docstring/seed8" and origin == "remeasured"
            },
            set(grid_coverage.STEPS),
        )
        clean = self.results["clean"]
        self.assertEqual((clean["before"], clean["after"]), (1192, 1195))
        self.assertEqual(len(clean["flagged"]), 7)
        for r in clean["flagged"]:
            self.assertGreater(abs(r["original"] - r["intervention"]), 0.54)
            self.assertLess(abs(r["remeasured"] - r["intervention"]), 0.001)

    def test_fresh_prompts_are_disjoint(self):
        batches = grid_coverage.read(plan.DATA / "prompt_batches/batches.json")
        for task in plan.FOUR:
            a, b = [{tuple(x["clean_tokens"]) for x in batches[k][task]} for k in ("py0", "py3")]
            self.assertEqual((len(a), len(b), len(a & b)), (100, 100, 0))


class BalancedControlTests(unittest.TestCase):
    def test_reciprocal_capacity_and_exclusion(self):
        # Only m3 is available to replace m0. The other role could draw three.
        a = {"m0", "m1", "m2"}
        b = {"m1", "m2", "m4"}
        forward, reverse = plan.balanced_draw("160m-2", a, b)
        self.assertEqual(forward, ["m3"])
        self.assertEqual(len(reverse), 1)
        self.assertIn(reverse[0], {"m5", "m6", "m7"})
        self.assertEqual(plan.balanced_draw("160m-2", b, a), (reverse, forward))

    def test_one_sided_infeasibility_excludes_both_roles(self):
        # The first selection needs two replacements in the first depth third.
        # Only m3 remains there, though the other direction has both m6 and m7.
        a, b = {"m0", "m1", "m2"}, {"m2", "m4", "m5"}
        for left, right in [(a, b), (b, a)]:
            self.assertEqual(plan.balanced_draw("160m-2", left, right), ([], []))

    def test_shared_profile_gets_identical_draws(self):
        a, b = {"m0", "h0.0", "m4"}, {"m1", "h2.0", "m4"}
        left, right = plan.balanced_draw("160m-2", a, b)
        self.assertEqual(left, right)
        self.assertEqual(len(set(left)), 5)
        for draw in left:
            parts = plan.parts(draw)
            self.assertFalse(parts & (a | b))
            self.assertEqual(plan.profile("160m-2", parts), plan.profile("160m-2", a - b))

    def test_trim_keeps_highest_norm_unique_parts_in_each_cell(self):
        a = ["h2.0", "m0", "h0.0", "m4"]
        b = ["h0.1", "m1", "h4.0", "m4"]
        self.assertEqual(plan.trim("160m-2", a, b, "depth"), ("h2.0,m0", "h0.1,m1"))
        self.assertEqual(plan.trim("160m-2", a, b, "layer"), ("h0.0", "h0.1"))
        self.assertEqual(plan.trim("160m-2", ["m0"], ["m1"], "layer"), ("", ""))

    def test_final_step_contrast_of_a_pair(self):
        run = "70m-1"
        units = {run: {"sva4": {"top": ["m0"], "step": 10000}, "ioi": {"top": ["m1"], "step": 60000}}}
        scores = {
            run: {
                "py0_sva4": {"": 2, "m0": 1, "m1": 1.5},
                "py0_ioi": {"": -2, "m1": 1, "m0": 2},
            }
        }
        result, changes = landmarks.panel_result(units, "py0", ("sva4", "ioi"), scores)
        self.assertEqual(result["different"]["n"], 2)
        self.assertEqual(result["identical"], 0)
        # Replacing the own set lowers the score by 0.5 of two logits more than the other set.
        self.assertEqual(changes[run, "sva4", "ioi"], (0.25, 0.25))
        units[run]["sva4"]["step"] = 143000
        self.assertEqual(landmarks.panel_result(units, "py0", ("sva4", "ioi"), scores)[0]["different"]["n"], 0)


if __name__ == "__main__":
    unittest.main()
