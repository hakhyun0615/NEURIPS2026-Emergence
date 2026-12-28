"""Read the saved curves of rank and score."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results/trajectories.json"
# The nine checkpoints between step 512 and step 10,000.
WINDOW = list(range(1_000, 10_000, 1_000))


def read_json(path: Path):
    def reject_constant(value):
        raise ValueError(f"nonfinite JSON constant {value} is not allowed")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def join_curve(trajectory: dict) -> dict:
    """Rank and score of a trajectory by step."""
    curve = trajectory["curve"]
    return {
        int(s): (r, p)
        for s, r, p in zip(curve["step"], curve["erank"], curve["performance"], strict=True)
    }
