"""Integrity and interpretation checks for the pilot interventions."""

import unittest

from src.analysis.pilot_controls_analysis import FINAL, summarise, validate_alternatives


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = summarise()

    def test_initial_ranks(self):
        counts = self.results["selection"]
        self.assertEqual(counts["first_mlp"], 150)
        self.assertEqual(counts["first_mlp_top"], 148)
        self.assertEqual(counts["identical"], 88)
        self.assertEqual(counts["identical_complete"], 85)
        self.assertEqual((counts["shared"], counts["entries"]), (590, 700))

    def test_wrong_depth_and_duplicate_draws_fail(self):
        selection = [("mlp", 0, -1)]
        for draws in ([[("mlp", 2, -1)]], [selection], [[("head", 1, 0)]], [[("mlp", 1, -1)]] * 2):
            with self.subTest(draws=draws), self.assertRaises(ValueError):
                validate_alternatives("pythia-70m", selection, draws)

    def test_final_interventions(self):
        summary = self.results["all"]
        self.assertEqual(summary["conditions"], 15)
        self.assertEqual(summary["identical"], 7)
        self.assertEqual(self.results["distinct"]["conditions"], 8)
        self.assertEqual(self.results["distinct"]["selected_larger_than_initial"], 6)
        self.assertEqual(summary["selected_larger_than_depth"], 11)
        self.assertLess(self.results["max_reference_delta"], 0.0004)
        overlaps = [n for row in self.results["conditions"] for n in row["overlaps"]]
        self.assertEqual((sum(n > 0 for n in overlaps), len(overlaps)), (40, 47))
        for key, avg, med in (
            ("selected", 1.459, 0.997),
            ("initial", 1.451, 0.998),
            ("depth", 1.152, 0.951),
            ("random", 0.571, 0.429),
        ):
            self.assertAlmostEqual(summary[key]["mean"], avg, places=3)
            self.assertAlmostEqual(summary[key]["median"], med, places=3)

    def test_held_out_cue(self):
        for model, measurements in self.results["cue"].items():
            with self.subTest(model=model):
                record = measurements[FINAL]
                self.assertGreater(record["attention_gap"], record["peer_gap"])
                self.assertGreater(record["selected_drop"], 0)
                self.assertGreater(record["selected_drop"], record["neighbor_drop"])
                self.assertEqual(sorted(measurements), [0, 512, 1000, 143000])
