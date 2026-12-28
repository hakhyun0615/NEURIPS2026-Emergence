import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analysis import head_entry


class HeadEntryTest(unittest.TestCase):
    def test_labels_follow_the_column_order(self):
        self.assertEqual(head_entry.label("pythia-70m", 0), "h0.0")
        self.assertEqual(head_entry.label("pythia-70m", 47), "h5.7")
        self.assertEqual(head_entry.label("pythia-70m", 48), "m0")
        self.assertEqual(head_entry.label("pythia-160m", 12 * 12 + 11), "m11")
        self.assertEqual([head_entry.budget(m) for m in head_entry.SHAPES], [1, 3, 10])

    def test_selection_keeps_the_largest_columns(self):
        layers, heads = head_entry.SHAPES["pythia-160m"]
        matrix = np.full((100, layers * (heads + 1)), 0.01)
        matrix[:, layers * heads] = 5.0
        matrix[:, 3 * heads + 2] = -4.0
        matrix[:, layers * heads + 1] = 3.0
        self.assertEqual(head_entry.select(matrix, "pythia-160m"), ["m0", "h3.2", "m1"])
        with self.assertRaises(ValueError):
            head_entry.select(matrix[:, :-1], "pythia-160m")

    def test_first_head_share_and_overlap(self):
        grid = [0, 64, 128, 256]
        chosen = {0: ["m0"], 64: ["m0"], 128: ["h1.2"], 256: ["m0"]}
        self.assertEqual(head_entry.first_head(chosen, grid), 128)
        self.assertIsNone(head_entry.first_head(dict.fromkeys(grid, ["m0"]), grid))
        self.assertAlmostEqual(head_entry.share([0, 0, 0, 1, 2, 4], 4), 0.5)
        self.assertEqual(head_entry.jaccard(["m0", "m1", "m2"], ["m0", "h3.2", "m1"]), Fraction(1, 2))
        self.assertEqual(head_entry.order([(1, 2), (2, 2), (3, 2)]), {"before": 1, "same": 1, "after": 1})

    def test_landmark_pairs_compare_the_selection_steps(self):
        early = {"step": 64, "top": ["m0", "m1", "m2"]}
        tasks = dict.fromkeys(head_entry.TASKS, early) | {
            "induction": {"step": 1000, "top": ["m0", "h3.2", "m1"]},
            "ioi": {"step": 64, "top": ["m0", "m1", "m3"]},
        }
        tally = head_entry.landmark_pairs({"160m-1": tasks})
        # Induction differs from each of the four others by a head, in both directions.
        self.assertEqual((tally["head"], tally["later"], tally["both"]), (8, 8, 0))
        # IOI differs from the three remaining tasks by an MLP.
        self.assertEqual(tally["mlp"], 6)

    def test_bundled_summary_matches_the_saved_selections(self):
        report = head_entry.verify()
        self.assertEqual((report["n"], report["checkpoints"]), (140, 20))
        cells = [c for by_size in report["cells"].values() for c in by_size.values()]
        self.assertEqual(sum(c["n"] for c in cells), 140)
        for c in cells:
            entered = sum(c["first"].values())
            self.assertEqual(entered + c["never"], c["n"])
            self.assertEqual(c["before"] + c["same"] + c["after"], entered)
            self.assertEqual(sum(c["midpoint"].values()), c["n"])
        larger = report["larger"]
        self.assertEqual(larger["before"] + larger["same"] + larger["after"], larger["entered"])
        self.assertEqual(larger["by_128"], 0)
        pairs = report["landmark_pairs"]
        self.assertEqual(pairs["later"] + pairs["same"] + pairs["earlier"] + pairs["both"], pairs["head"])
        layers = report["layers"]
        for model, cells in layers["cells"].items():
            for cell in cells.values():
                slots = cell["n"] * layers["checkpoints"] * head_entry.budget(model)
                self.assertEqual(sum(cell["heads"]) + sum(cell["mlps"]), slots)
                self.assertEqual(sum(cell["modal"].values()), cell["n"])
        for model, overlap in report["overlap"].items():
            self.assertEqual(overlap["pairs"], 10 * overlap["runs"])
            # Selections overlap less once heads have entered.
            self.assertGreater(overlap["512"]["mean"], overlap["2000"]["mean"])


if __name__ == "__main__":
    unittest.main()
