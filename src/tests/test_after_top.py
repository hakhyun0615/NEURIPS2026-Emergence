import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analysis import after_top


class AfterTopTest(unittest.TestCase):
    def test_references_need_a_later_checkpoint(self):
        curve = {0: (9.0, 0.0), 10000: (5.0, 3.0), 20000: (6.0, 4.0), 143000: (7.0, 2.0)}
        self.assertEqual(after_top.top_step(curve), 20000)
        self.assertEqual(after_top.references(curve), {"top": 20000, "fixed": 10000})
        late = {0: (9.0, 0.0), 10000: (5.0, 3.0), 143000: (7.0, 4.0)}
        self.assertEqual(after_top.references(late), {"top": None, "fixed": 10000})

    def test_largest_head_and_mlp_are_found_separately(self):
        layers, heads = after_top.SHAPES["pythia-70m"]
        matrix = np.full((100, layers * (heads + 1)), 0.01)
        matrix[:, 2 * heads + 5] = 2.0
        matrix[:, layers * heads + 3] = 9.0
        head, mlp = after_top.largest(matrix, "pythia-70m")
        self.assertEqual((after_top.name("pythia-70m", head), after_top.name("pythia-70m", mlp)), ("h2.5", "m3"))
        with self.assertRaises(ValueError):
            after_top.largest(matrix[:, :-1], "pythia-70m")

    def test_cell_counts_only_trajectories_with_a_later_phase(self):
        rows = [
            {"later": True, "score": (6.0, 1.0), "rise": 6.0, "head": (5.0, 3.0), "mlp": (6.0, 2.0)},
            {"later": True, "score": (6.0, 5.0), "rise": 5.0, "head": (5.0, 2.0), "mlp": (5.0, 6.0)},
            {"later": False},
        ]
        cell = after_top.cell(rows)
        self.assertEqual((cell["n"], cell["later"], cell["score_lower"]), (3, 2, 2))
        self.assertEqual((cell["head"]["supports"], cell["head"]["effect_smaller"], cell["head"]["without_lower"]), (2, 2, 1))
        self.assertEqual(cell["mlp"]["without_lower"], 2)
        self.assertEqual(after_top.cell([{"later": False}]), {"n": 1, "later": 0})

    def test_bundled_summary_matches_the_saved_table(self):
        report = after_top.verify()
        self.assertEqual(report["trajectories"], 140)
        for name, panel in report["panels"].items():
            whole = panel["all"]
            self.assertEqual(whole["n"], 140)
            for group in ("by_task", "by_size"):
                self.assertEqual(sum(c["n"] for c in panel[group].values()), 140)
                self.assertEqual(sum(c["later"] for c in panel[group].values()), whole["later"])
            cells = [c for by_size in panel["cells"].values() for c in by_size.values()]
            self.assertEqual(sum(c["later"] for c in cells), whole["later"])
            for kind in after_top.KINDS:
                for key in ("supports", "effect_smaller", "without_lower"):
                    self.assertEqual(sum(c[kind][key] for c in cells if c["later"]), whole[kind][key])
        # Every trajectory has checkpoints after step 10,000, and the score cannot rise after Top.
        self.assertEqual(report["panels"]["fixed"]["all"]["later"], 140)
        top = report["panels"]["top"]["all"]
        self.assertEqual(top["score_lower"], top["later"])


if __name__ == "__main__":
    unittest.main()
