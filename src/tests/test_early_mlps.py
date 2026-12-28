import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analysis import early_mlps


def run(final, records):
    data = {"run": "toy", "layers": 3, "early_layers": [0], "final_scores": final, "records": records}
    data["by_step"] = {r["step"]: r for r in records}
    return data


def record(step, way, kept):
    tasks = early_mlps.TASKS
    return {
        "step": step,
        "progress": {f"{kind}{l}": way * (1 if l == 0 else 0.5) for kind in ("mlp", "att") for l in range(3)},
        "cka": {t: {"0": way} for t in tasks},
        "text": {"full": 1.0, "previous_token": 2.0, "no_context": 3.0},
        "into_final": {g: {t: kept for t in tasks} for g in early_mlps.GROUPS},
    }


class EarlyMlpsTest(unittest.TestCase):
    def test_state_separates_early_mlps_from_the_other_blocks(self):
        toy = run(dict.fromkeys(early_mlps.TASKS, 4.0), [record(0, 0.0, 0.0), record(64, 0.4, 2.0)])
        state = early_mlps.state(toy, 64)
        self.assertAlmostEqual(state["early_mlps"], 0.4)
        self.assertAlmostEqual(state["other_mlps"], 0.2)
        self.assertAlmostEqual(state["cka"], 0.4)
        self.assertIsNone(early_mlps.state(toy, 128))

    def test_kept_share_needs_a_solved_task(self):
        final = dict.fromkeys(early_mlps.TASKS, 4.0) | {"ioi": 0.5}
        toy = run(final, [record(64, 0.4, 2.0)])
        self.assertAlmostEqual(early_mlps.kept(toy, 64, "early_mlps", "sva4"), 0.5)
        self.assertIsNone(early_mlps.kept(toy, 64, "early_mlps", "ioi"))
        self.assertIsNone(early_mlps.kept(toy, 128, "early_mlps", "sva4"))

    def test_bundled_summary_matches_the_saved_runs(self):
        report = early_mlps.verify()
        self.assertEqual((report["runs"], report["checkpoints"]), (30, 1019))
        self.assertEqual(sum(report["no_context_lowest"].values()), 30)
        self.assertEqual(report["all"]["143000"]["early_mlps"], 1.0)
        self.assertLess(report["all"]["128"]["early_mlps"], 0.01)
        for size in early_mlps.SIZES:
            self.assertEqual(report["by_size"][size]["128"]["runs"], 10)


if __name__ == "__main__":
    unittest.main()
