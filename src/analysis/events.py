"""Times of the two events of a trajectory.

The rank event is the first time the rank lies within a fraction of its range above its
lowest value. The score event is the first time the score has covered a fraction of its
rise from the mean of its first three values, by default one half (the behavioral midpoint).
Crossings between two checkpoints are interpolated in log step.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_number(actual, expected, context):
    """Accept the roundoff of an interpolated time and nothing more."""
    if actual is None or expected is None:
        require(actual is None and expected is None, context)
        return 0.0
    if isinstance(expected, bool):
        require(actual == expected, context)
        return 0.0
    require(np.isfinite(actual) and np.isfinite(expected), f"nonfinite value: {context}")
    require(np.isclose(actual, expected, rtol=1e-12, atol=1e-10), context)
    return abs(float(actual) - float(expected))


def crossing(
    steps: np.ndarray,
    values: np.ndarray,
    threshold: float,
    direction: str = "above",
) -> Optional[float]:
    """Find the first log-interpolated step where values cross threshold.

    direction="above": first time values >= threshold
    direction="below": first time values <= threshold
    """
    for i in range(1, len(values)):
        if direction == "above" and values[i] >= threshold and values[i - 1] < threshold:
            pass
        elif direction == "below" and values[i] <= threshold and values[i - 1] > threshold:
            pass
        else:
            continue
        s0, s1 = float(steps[i - 1]), float(steps[i])
        v0, v1 = float(values[i - 1]), float(values[i])
        if abs(v1 - v0) < 1e-12:
            return s1
        frac = (threshold - v0) / (v1 - v0)
        if s0 <= 0:
            return s0 + frac * (s1 - s0)
        log_s = np.log(s0) + frac * (np.log(s1) - np.log(s0))
        return float(np.exp(log_s))
    if direction == "above" and values[-1] >= threshold:
        return float(steps[np.argmax(values >= threshold)])
    if direction == "below" and values[-1] <= threshold:
        return float(steps[np.argmax(values <= threshold)])
    return None


def event_times(
    steps: np.ndarray,
    rank: np.ndarray,
    score: np.ndarray,
    n_baseline: int = 3,
    rank_fraction: float = 0.10,
    score_fraction: float = 0.50,
):
    """Time of the rank event and of the score event. None for a curve without a range.

    An event that already holds at an observed step zero occurs at zero.
    """
    lowest = float(rank.min())
    rank_range = float(rank.max()) - lowest
    start = float(np.mean(score[:n_baseline]))
    rise = float(score.max()) - start
    rank_time = score_time = None
    if rank_range > 1e-9:
        rank_time = crossing(steps, rank, lowest + rank_fraction * rank_range, direction="below")
    if rise > 1e-9:
        score_time = crossing(steps, score, start + score_fraction * rise, direction="above")
    if float(steps[0]) == 0.0:
        if rank_range > 1e-9 and float(rank[0]) <= float(rank.min()) + rank_fraction * rank_range:
            rank_time = 0.0
        if rise > 1e-9 and float(score[0]) >= start + score_fraction * rise:
            score_time = 0.0
    return rank_time, score_time


def event_pair(curve, rule):
    """Time at which the rank has fallen to a level, and the midpoint of the score's rise.

    `default` places the level a tenth of the range above the lowest rank. `halfBase` places
    it halfway from the mean of the first three ranks to the lowest rank.
    """
    steps = np.array(list(curve))
    rank, score = np.array(list(curve.values()), dtype=float).T
    require(np.isfinite(rank).all() and np.isfinite(score).all(), "nonfinite observation")
    if rule == "halfBase":
        drop = rank[:3].mean() - rank.min()
        require(drop > 1e-9, "no drop below the internal baseline")
        fraction = 0.5 * drop / np.ptp(rank)
    else:
        require(rule == "default", f"unknown rule {rule}")
        fraction = 0.1
    internal, midpoint = event_times(steps, rank, score, rank_fraction=fraction)
    require(None not in (internal, midpoint), f"undefined event for {rule}")
    return internal, midpoint


def detect_emergence(
    steps: np.ndarray,
    performance: np.ndarray,
    n_baseline: int = 3,
    emergence_frac: float = 0.50,
) -> Dict[str, Optional[float]]:
    """First checkpoint at which the score has covered half of its rise.

    `src/main.py` uses it to choose the checkpoints of its second, denser pass.
    """
    l0 = float(np.mean(performance[:n_baseline]))
    l_star = float(performance.max())
    l_range = l_star - l0

    emergence_step = None
    emergence_idx = None

    if l_range > 1e-9:
        emerge_level = l0 + emergence_frac * l_range
        for i in range(n_baseline, len(performance)):
            if performance[i] >= emerge_level:
                emergence_step = int(steps[i])
                emergence_idx = int(i)
                break

    return {
        "emergence_step": emergence_step,
        "emergence_idx": emergence_idx,
        "baseline_mean": l0,
        "baseline_std": float(np.std(performance[:n_baseline])),
        "threshold": l0 + emergence_frac * l_range if l_range > 1e-9 else l0,
        "final_performance": float(np.mean(performance[-3:])),
    }
