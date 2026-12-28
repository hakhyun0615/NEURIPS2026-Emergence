import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analysis import column_groups


class ColumnGroupsTest(unittest.TestCase):
    def test_groups_partition_the_columns(self):
        for model, (layers, heads) in column_groups.SHAPES.items():
            group = column_groups.columns(model)
            self.assertEqual(len(group["heads"]), layers * heads)
            self.assertEqual(len(group["mlps"]), layers)
            self.assertEqual(len(group["early_mlps"]), layers // 3)
            both = np.concatenate([group["no_early_mlps"], group["early_mlps"]])
            self.assertEqual(sorted(both), list(range(layers * (heads + 1))))

    def test_shares_follow_the_squared_effects(self):
        layers, heads = column_groups.SHAPES["pythia-70m"]
        matrix = np.zeros((100, layers * (heads + 1)))
        rng = np.random.default_rng(0)
        matrix[:, : layers * heads] = rng.normal(size=(100, layers * heads))
        matrix[:, layers * heads] = 3 * np.sqrt((matrix**2).sum() / 100)
        values = column_groups.measure(matrix, "pythia-70m/sva4/seed1")
        self.assertAlmostEqual(values["head_share"], 0.1)
        self.assertAlmostEqual(values["early_mlp_share"], 0.9)
        self.assertAlmostEqual(values["late_mlp_share"], 0.0)
        self.assertAlmostEqual(values["mlps_rank"], 1.0)
        self.assertAlmostEqual(values["heads_rank"], values["no_early_mlps_rank"], places=6)
        # The last MLPs are zero here, so leaving them out changes nothing.
        full = column_groups.rank_diagnostics.rank(np.linalg.svd(matrix, compute_uv=False))
        self.assertAlmostEqual(values["no_late_mlps_rank"], full, places=6)

    def test_comparison_omissions_match_the_early_mlps_in_number_and_layers(self):
        for model, (layers, heads) in column_groups.SHAPES.items():
            left_out = column_groups.controls(f"{model}/sva4/seed1")
            third = layers // 3
            first = layers * heads
            self.assertEqual(list(left_out["no_late_mlps"]), list(range(first + layers - third, first + layers)))
            self.assertEqual(list(left_out["no_middle_mlps"]), list(range(first + third, first + layers - third)))
            for k, name in enumerate(column_groups.HEAD_THIRDS):
                picks = left_out[name]
                self.assertEqual(len(picks), heads)
                for ids in picks:
                    # One head in each layer of this third.
                    self.assertEqual(sorted(int(i) // heads for i in ids), list(range(k * third, (k + 1) * third)))
                # Every head of those layers is left out exactly once.
                self.assertEqual(
                    sorted(int(i) for ids in picks for i in ids), list(range(k * third * heads, (k + 1) * third * heads))
                )

    def test_landmarks_are_first_crossings_on_the_grid(self):
        rank = [10, 10, 10, 9.5, 8, 5, 5.2, 4.9, 7]
        self.assertEqual(column_groups.lowest(rank), 7)
        self.assertEqual(column_groups.lowest([10, 10, 10, 4, 6, 4]), 3)
        self.assertEqual(column_groups.first_drop(rank), 4)
        self.assertIsNone(column_groups.first_drop([10, 10, 10, 5, 9.5, 9.4]))
        self.assertEqual(
            column_groups.order([(1, 2), (2, 2), (3, 2), (0, 5)]), {"before": 2, "same": 1, "after": 1}
        )

    def test_bundled_summary_matches_the_saved_group_ranks(self):
        report = column_groups.verify()
        self.assertEqual(report["n"], 140)
        known = report["with_midpoint"]["n"]
        for cell in report["bottom"].values():
            self.assertEqual(cell["before"] + cell["same"] + cell["after"], known)
            self.assertEqual(sum(cell["steps"].values()), 140)
        # The head columns reach their lowest rank later than the whole matrix.
        bottom = report["bottom"]
        self.assertGreater(bottom["heads"]["after"], bottom["all"]["after"])
        # The four groups of columns hold all squared effects at every checkpoint.
        curves = report["curves"]
        for groups in curves["share"].values():
            for total in zip(*groups.values(), strict=True):
                self.assertAlmostEqual(sum(total), 1.0, places=5)
        self.assertEqual(len(curves["relative"]["no_early_heads"]), len(curves["steps"]))


if __name__ == "__main__":
    unittest.main()
