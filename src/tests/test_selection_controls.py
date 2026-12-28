"""Tests for the control sets of the components selected at the lowest point of the rank."""

import json
import unittest
from collections import Counter
from pathlib import Path

from src.analysis import selection_controls
from src.interventions import landmark_plan as plan
from src.interventions import bottom_controls


def kinds(parts):
    return Counter(p[0] for p in parts)


class SelectionControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(plan.B)
        cls.plan = json.loads((root / "selections.json").read_text())
        cls.controls = json.loads((root / "controls.json").read_text())

    def test_saved_controls_follow_from_the_selections(self):
        self.assertEqual(json.loads(json.dumps(bottom_controls.build(self.plan))), self.controls)

    def test_controls_keep_the_size_and_types_of_the_selection(self):
        for panel in bottom_controls.PANELS:
            for run, tasks in self.controls["targets"][panel].items():
                for cell in tasks.values():
                    own = set(plan.parts(cell["own"]))
                    for kind in bottom_controls.KINDS:
                        for drawn in cell[kind]:
                            self.assertEqual(kinds(plan.parts(drawn)), kinds(own))
                    for drawn in cell["depth"]:
                        self.assertEqual(plan.profile(run, plan.parts(drawn)), plan.profile(run, own))
                    for drawn in cell["random"]:
                        self.assertFalse(set(plan.parts(drawn)) & own)

    def test_random_sets_match_the_unique_components(self):
        for run, rows in self.controls["matched"].items():
            for row in rows:
                unique = plan.parts(row["unique"])
                for drawn in row["control"]:
                    self.assertEqual(plan.profile(run, plan.parts(drawn)), plan.profile(run, unique))
                    self.assertFalse(plan.parts(drawn) & plan.parts(row["own"]))

    def test_bundled_summary_matches_the_saved_scores(self):
        report = selection_controls.verify()
        self.assertEqual(report["composition"]["unique"]["n"], 232)
        self.assertEqual(report["sets"]["pairs"], {"n": 480, "identical": 236, "at_the_end": 16})


if __name__ == "__main__":
    unittest.main()
