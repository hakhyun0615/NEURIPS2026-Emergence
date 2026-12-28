import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analysis import norm_split


class NormSplitTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.matrix = rng.normal(size=(100, 54))

    def test_factors_rebuild_the_matrix(self):
        self.matrix[:, 3] = 0
        directions, norms = norm_split.factors(self.matrix)
        self.assertTrue(np.allclose(directions * norms, self.matrix))
        self.assertEqual(norms[3], 0)
        self.assertTrue(np.allclose(np.linalg.norm(np.delete(directions, 3, axis=1), axis=0), 1))

    def test_parts_add_up_and_follow_what_changed(self):
        scales = np.ones(54)
        scales[:2] = 30
        rotated = np.random.default_rng(1).normal(size=(100, 54))
        rotated *= np.linalg.norm(self.matrix, axis=0) / np.linalg.norm(rotated, axis=0)
        cases = {
            "norms": self.matrix * scales,
            "directions": rotated,
            "both": rotated * scales,
        }
        for name, after in cases.items():
            norms, directions = norm_split.exchange(self.matrix, after)
            change = norm_split.erank(after) - norm_split.erank(self.matrix)
            self.assertAlmostEqual(norms + directions, change, places=9)
            if name == "norms":
                # Two columns come to dominate, so the rank falls, and the directions carry nothing.
                self.assertLess(norms, -1)
                self.assertAlmostEqual(directions, 0, places=9)
            if name == "directions":
                self.assertAlmostEqual(norms, 0, places=9)

    def test_decline_and_drop_use_the_first_three_observations(self):
        steps = [0, 1, 2, 4, 8, 16, 32]
        ranks = [10, 10, 10, 8, 9.5, 9, 7]
        self.assertAlmostEqual(norm_split.decline(ranks, 5), 0.1)
        # The fourth observation is not counted, as in the dating of the early fall.
        self.assertEqual(norm_split.drop(steps, ranks), 16)
        self.assertIsNone(norm_split.drop(steps, [10] * 7))

    def test_shares_of_squared_norms(self):
        layers, heads = norm_split.SHAPES["pythia-70m"]
        norms = np.ones(layers * (heads + 1))
        norms[layers * heads] = 3
        largest, early = norm_split.shares(norms, "pythia-70m")
        total = norms.size - 1 + 9
        self.assertAlmostEqual(largest, 9 / total)
        self.assertAlmostEqual(early, (9 + layers // 3 - 1) / total)

    def test_bundled_summary_matches_the_saved_table(self):
        report = norm_split.verify()
        self.assertEqual((report["n"], report["checkpoints"], report["last"]), (140, 34, 143000))
        for group in ("by_task", "by_size"):
            self.assertEqual(sum(c["n"] for c in report[group].values()), 140)
            for name in norm_split.CURVES:
                self.assertEqual(sum(c["drop"][name] for c in report[group].values()), report["all"]["drop"][name])
        whole = report["all"]
        # Every trajectory shows the 10% drop in the data, and the norms alone reproduce it.
        self.assertEqual(whole["drop"]["raw"], 140)
        self.assertGreaterEqual(whole["drop"]["norms"], whole["drop"]["directions"])
        rising = report["rise"]
        self.assertEqual(sum(c["rising"] for c in rising["by_task"].values()), rising["all"]["rising"])
        self.assertEqual(sum(c["norms_larger"] for c in rising["by_task"].values()), rising["all"]["norms_larger"])
        self.assertLessEqual(rising["all"]["norms_larger"], rising["all"]["rising"])
        cells = [c for by_size in rising["cells"].values() for c in by_size.values()]
        self.assertEqual(sum(c["rising"] for c in cells), rising["all"]["rising"])
        self.assertEqual(sum(c["norms_larger"] for c in cells if c["rising"]), rising["all"]["norms_larger"])
        for step in map(str, norm_split.SHOWN):
            self.assertGreater(whole["decline"][step]["norms"], whole["decline"][step]["directions"])
            self.assertLessEqual(whole["parts"][step]["norms_larger"], 140)


if __name__ == "__main__":
    unittest.main()
