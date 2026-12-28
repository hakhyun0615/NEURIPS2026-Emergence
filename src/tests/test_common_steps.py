import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analysis import common_steps


class CommonStepsTest(unittest.TestCase):
    def test_labels_put_heads_before_mlps(self):
        self.assertEqual(common_steps.label({"m1", "h3.2", "m0", "h0.10"}), "h0.10,h3.2,m0,m1")
        self.assertEqual(common_steps.label(set()), "")

    def test_pairs_keep_only_different_selections(self):
        same = {0: {"m0", "m1"}}
        tasks = dict.fromkeys(common_steps.TASKS, same) | {"induction": {0: {"m0", "h3.2"}}}
        found = list(common_steps.pairs(tasks, 0))
        # Induction differs from each of the four other tasks, in both directions.
        self.assertEqual(len(found), 8)
        self.assertTrue(all("induction" in (target, source) for target, source, _, _ in found))
        target, source, own, other = found[0]
        self.assertEqual((own - other, other - own), ({"m1"}, {"h3.2"}) if source == "induction" else ({"h3.2"}, {"m1"}))

    def test_decrease_is_relative_to_the_clean_score(self):
        raw = {"": -2.0, "m0": -3.0, "h1.1,m0": 1.0}
        self.assertAlmostEqual(common_steps.decrease(raw, {"m0"}), 0.5)
        self.assertAlmostEqual(common_steps.decrease(raw, {"m0", "h1.1"}), -1.5)

    def test_plan_lists_every_set_of_every_differing_pair(self):
        plan = common_steps.plan()
        chosen = common_steps.selections()
        self.assertEqual(len(plan), 24)
        for run, keys in plan.items():
            for key, labels in keys.items():
                self.assertEqual(labels[0], "")
                self.assertEqual(labels, sorted(set(labels)))
            tasks = chosen[run]
            for step in tasks["sva4"]:
                for target, _, own, other in common_steps.pairs(tasks, step):
                    wanted = {common_steps.label(s) for s in (own, other, own - other, other - own)}
                    self.assertLessEqual(wanted, set(keys["py0_" + target]))
                    if target != "factual":
                        self.assertLessEqual(wanted, set(keys["py3_" + target]))

    def test_bundled_summary_matches_the_saved_scores(self):
        report = common_steps.verify()
        self.assertEqual((report["runs"], len(report["steps"])), (24, 34))
        check = report["validation"]
        self.assertEqual(check["checkpoints"], 24)
        self.assertGreater(check["shared"], 2000)
        self.assertLess(check["max_difference"], common_steps.TOLERANCE)
        for name, panel in report["panels"].items():
            for group in (*panel["by_step"].values(), panel["early"], panel["late"]):
                whole = group["all"]
                self.assertLessEqual(whole["n"], panel["ordered_pairs"] * len(report["steps"]))
                self.assertEqual(group["induction"]["n"] + group["rest"]["n"], whole["n"])
                self.assertEqual(group["head"]["n"] + group["mlp"]["n"], whole["n"])
                self.assertEqual(sum(c["n"] for c in group["by_size"].values()), whole["n"])
                # Leaving out Induction gives the pairs without it. Every pair involves two
                # tasks, so it is left out twice over all tasks of the batch.
                self.assertEqual(group["without"]["induction"], group["rest"])
                tasks = len(group["without"])
                self.assertEqual(sum(c["n"] for c in group["without"].values()), (tasks - 2) * whole["n"])
                if whole["n"]:
                    self.assertLessEqual(whole["positive"] + whole["negative"], whole["n"])
                    self.assertAlmostEqual(whole["own"] - whole["other"], whole["unique"]["estimate"], places=7)
            self.assertEqual(
                sum(g["all"]["n"] for g in panel["by_step"].values()),
                panel["early"]["all"]["n"] + panel["late"]["all"]["n"],
            )


if __name__ == "__main__":
    unittest.main()
