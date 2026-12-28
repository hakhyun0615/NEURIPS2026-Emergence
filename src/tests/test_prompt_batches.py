"""Offline coverage and numerical regression tests for the prompt batches."""

from __future__ import annotations

import json
import unittest

from src.analysis import prompt_batches as curves
from src.interventions.checkpoints import PY_STEPS, jobs, repo_tag

B = curves.B


class ReplicationTests(unittest.TestCase):
    def test_pinned_checkpoints(self):
        keys = set(jobs("py"))
        revisions = json.loads((B / "checkpoints.json").read_text())
        self.assertEqual(set(revisions), keys)
        self.assertEqual(len(keys), 102)
        for key, revision in revisions.items():
            self.assertEqual(repo_tag(key)[0], revision["id"])
            self.assertRegex(revision["sha"], r"^[a-f0-9]{40}$")
            manifest = {r["rfilename"]: r for r in revision["siblings"]}
            self.assertRegex(manifest["pytorch_model.bin"]["lfs"]["sha256"], r"^[a-f0-9]{64}$")

    def test_batches(self):
        data = json.loads((B / "batches.json").read_text())

        def sequences(b, t):
            return set(tuple(r["clean_tokens"]) for r in data[b][t])

        self.assertEqual(set(data), set(curves.BATCHES))
        for b, panel in data.items():
            self.assertEqual(set(panel), set(curves.TASKS))
            for t, rows in panel.items():
                self.assertEqual(len(rows), 100)
                self.assertTrue(all(r["answer_pos"] == -1 for r in rows))
                if t == "factual":
                    self.assertEqual(len(sequences(b, t)), 16)
                if t != "induction":
                    self.assertTrue(all(r["clean_tokens"][0] == 0 for r in rows))
        for task in set(curves.TASKS) - {"factual"}:
            self.assertFalse(sequences("py0", task) & sequences("py3", task))
        self.assertEqual(len(sequences("py4", "ioi")), 99)
        self.assertEqual(len(sequences("py4", "ioi") & sequences("py0", "ioi")), 1)

    def test_grid(self):
        self.assertEqual(PY_STEPS, sorted(set(PY_STEPS)))
        self.assertEqual(len(PY_STEPS), 34)

    def test_no_fall_or_rise_has_no_interval(self):
        flat = [5.0] * len(PY_STEPS)
        rise = [float(i) for i in range(len(PY_STEPS))]
        self.assertIsNone(curves.midpoint_interval(flat, rise))
        self.assertIsNone(curves.midpoint_interval(rise[::-1], flat))
        # Half of the rise from 1 to 33 is reached at the 18th checkpoint.
        self.assertEqual(curves.midpoint_interval(rise[::-1], rise), PY_STEPS[17])

    def test_prompt_batches_against_the_same_runs(self):
        report = curves.analyze()
        self.assertEqual(len(curves.read()), 1530)
        self.assertEqual(report["trajectories"], 15)
        self.assertEqual(report["validation"]["n"], 500)
        self.assertEqual(report["validation"]["complete"], 14)
        self.assertEqual(
            [report["batches"][b]["midpoint_interval_changes"] for b in ("py3", "py4")], [3, 2]
        )


if __name__ == "__main__":
    unittest.main()
