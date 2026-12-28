"""Ordered task pairs and run-level bootstrap intervals shared by the intervention analyses."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

SEED, DRAWS = 20261223, 10_000
CONTRASTS = ("whole", "unique", "unique_minus_whole")


def check(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Direction:
    run: str
    target: str
    source: str
    whole: float
    unique: float

    @property
    def key(self):
        return self.run, self.target, self.source

    @property
    def contrasts(self):
        return self.whole, self.unique, self.unique - self.whole


def summarize(rows, single=False):
    """Bootstrap the paired differences, keeping both directions in the sampled run.

    With `single`, a model size that contributes one run keeps that run in every resample
    as long as at least five runs contribute in total.
    """
    check(rows, "empty subset")
    groups = defaultdict(list)
    for row in rows:
        groups[row.run].append(row.contrasts)
    strata = defaultdict(list)
    for run, values in sorted(groups.items()):
        # Sum contrasts and count eligible directions within the same sampled run.
        strata[run.split("-")[0]].append([*np.sum(values, axis=0), len(values)])
    sizes = {size: len(items) for size, items in strata.items()}
    report = {"n": len(rows), "runs": len(groups), "sizes": sizes}
    estimates = np.mean([r.contrasts for r in rows], axis=0)
    limits = None
    if min(sizes.values()) >= 2 or (single and len(groups) >= 5 and max(sizes.values()) >= 2):
        rng = np.random.default_rng(SEED)
        sample = np.zeros((DRAWS, 4))
        for items in strata.values():
            index = rng.integers(len(items), size=(DRAWS, len(items)))
            sample += np.asarray(items)[index].sum(axis=1)
        values = sample[:, :3] / sample[:, 3, None]
        limits = np.quantile(values, [0.025, 0.975], axis=0)
    if len(groups) == 1:
        report["only_run"] = next(iter(groups))
    for j, key in enumerate(CONTRASTS):
        report[key] = {
            "estimate": round(float(estimates[j]), 9),
            "interval": limits[:, j].round(9).tolist() if limits is not None else None,
        }
    return report
