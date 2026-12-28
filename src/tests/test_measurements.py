"""Check resume behavior with temporary files and NumPy only."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.measurement_io import (
    MeasurementConflict,
    prepare_measurements,
    saved_checkpoint,
    write_json,
    write_matrix,
)


class MeasurementIOTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.settings = dict(
            model="pythia-70m", task="ioi", M=3, prompt_seed=0, ablation_mode="mean"
        )

    def test_resume_requires_matching_settings(self):
        prepare_measurements(self.folder, **self.settings)
        prepare_measurements(self.folder, **self.settings)
        changes = dict(
            model="pythia-160m", task="induction", M=4, prompt_seed=1, ablation_mode="zero"
        )
        for key, value in changes.items():
            with self.subTest(key=key), self.assertRaises(MeasurementConflict):
                prepare_measurements(self.folder, **{**self.settings, key: value})
        self.assertEqual(json.loads((self.folder / "measurement.json").read_text()), self.settings)

    def test_cannot_claim_existing_results_as_a_new_run(self):
        for filename in ("summary.json", "step0.json", "step0_P.npy"):
            with self.subTest(filename=filename):
                existing = self.folder / filename
                existing.write_bytes(b"original")
                with self.assertRaises(MeasurementConflict):
                    prepare_measurements(self.folder, **self.settings)
                self.assertEqual(existing.read_bytes(), b"original")
                self.assertFalse((self.folder / "measurement.json").exists())
                existing.unlink()

    def test_score_only_result_can_be_upgraded_to_a_full_checkpoint(self):
        record = {"step": 16, "performance": 0.5}
        path = self.folder / "step16.json"
        write_json(path, record)
        self.assertEqual(saved_checkpoint(self.folder, 16, scores_only=True), record)
        self.assertIsNone(saved_checkpoint(self.folder, 16))

        record["erank"] = 3.0
        write_json(path, record)
        (self.folder / "step16_P.npy.tmp").write_bytes(b"incomplete")
        self.assertIsNone(saved_checkpoint(self.folder, 16))

        matrix = np.eye(3, dtype=np.float32)
        write_matrix(self.folder / "step16_P.npy", matrix)
        self.assertEqual(saved_checkpoint(self.folder, 16), record)
        np.testing.assert_array_equal(np.load(self.folder / "step16_P.npy"), matrix)
        self.assertFalse(list(self.folder.glob("*.tmp")))

    def test_matrix_alone_cannot_complete_a_checkpoint(self):
        write_matrix(self.folder / "step16_P.npy", np.eye(3))
        self.assertIsNone(saved_checkpoint(self.folder, 16))

    def test_mislabeled_and_missing_scores_are_rejected(self):
        for record in ({"step": 32, "performance": 0.5}, {"step": 16}):
            with self.subTest(record=record):
                write_json(self.folder / "step16.json", record)
                with self.assertRaises(MeasurementConflict):
                    saved_checkpoint(self.folder, 16, scores_only=True)
