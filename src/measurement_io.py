"""Checkpoint output and resume checks shared by the measurement runners."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def write_json(path: Path, payload: dict) -> None:
    """Publish complete JSON records so interrupted writes can be retried."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def write_matrix(path: Path, matrix: np.ndarray) -> None:
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as handle:
        np.save(handle, matrix)
    tmp.replace(path)


class MeasurementConflict(ValueError):
    """Existing checkpoint files cannot be attributed to the requested settings."""


def prepare_measurements(
    directory: Path, model: str, task: str, M: int, prompt_seed: int, ablation_mode: str
) -> None:
    """Allow additional checkpoints only for the same model, prompts and intervention."""
    config = {
        "model": model,
        "task": task,
        "M": M,
        "prompt_seed": prompt_seed,
        "ablation_mode": ablation_mode,
    }
    path = directory / "measurement.json"
    if path.is_file():
        if json.loads(path.read_text()) != config:
            raise MeasurementConflict(
                f"Measurement settings differ in {directory}. Choose a new output directory."
            )
        return
    if (
        (directory / "summary.json").exists()
        or any(directory.glob("step*.json"))
        or any(directory.glob("step*_P.npy"))
    ):
        raise MeasurementConflict(
            f"Cannot verify existing measurements in {directory}. Choose a new output directory."
        )
    directory.mkdir(parents=True, exist_ok=True)
    write_json(path, config)


def saved_checkpoint(directory: Path, step: int, scores_only: bool = False) -> dict | None:
    """Incomplete writes and score-only outputs need a new pass for full measurements."""
    path = directory / f"step{step}.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    if record.get("step") != step or "performance" not in record:
        raise MeasurementConflict(
            f"Invalid checkpoint record in {path}. Choose a new output directory."
        )
    if scores_only or ("erank" in record and (directory / f"step{step}_P.npy").is_file()):
        return record
    return None
