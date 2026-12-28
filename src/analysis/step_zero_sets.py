"""Construct initialization and depth controls from per-prompt step-zero effect matrices."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHAPES = {"pythia-70m": (6, 8), "pythia-160m": (12, 12), "pythia-410m": (24, 16)}
TASKS = ["sva4", "induction", "ioi", "factual", "docstring"]


def inventory(size):
    layers, heads = SHAPES[size]
    return [("head", l, h) for l in range(layers) for h in range(heads)] + [
        ("mlp", l, -1) for l in range(layers)
    ]


def stratum(size, part):
    return part[0], 3 * part[1] // SHAPES[size][0]


def draw_controls(size, selected, rng, limit=5):
    """Sample distinct alternative sets with identical counts per component type and depth third."""
    counts = Counter(stratum(size, p) for p in selected)
    pools = [
        (sorted(p for p in inventory(size) if stratum(size, p) == group), n)
        for group, n in sorted(counts.items())
    ]
    total = math.prod(math.comb(len(pool), n) for pool, n in pools) - 1
    target = min(limit, total)
    alternatives = set()
    while len(alternatives) < target:
        parts = tuple(
            sorted(pool[i] for pool, n in pools for i in rng.choice(len(pool), n, replace=False))
        )
        if parts != tuple(sorted(map(tuple, selected))):
            alternatives.add(parts)
    return sorted(alternatives)


def build(sources):
    cases = []
    for line in (ROOT / "results/cross_task_ablation/ablations.jsonl").read_text().splitlines():
        rec = json.loads(line)
        size, seed = rec["size"], rec["seed"]
        parts = inventory(size)
        for task in TASKS:
            ident = f"{size}/{task}/seed{seed}"
            path = next(
                (
                    d / ident / "step0_P.npy"
                    for d in sources
                    if (d / ident / "step0_P.npy").is_file()
                ),
                None,
            )
            if not path:
                raise ValueError("Missing step-zero table for " + ident)
            matrix = np.load(path, allow_pickle=False)
            if matrix.shape != (100, len(parts)) or not np.isfinite(matrix).all():
                raise ValueError("Bad table for " + ident)
            norms = np.linalg.norm(matrix, axis=0)
            k = int(len(parts) * rec["top_fraction"])
            initial = [parts[i] for i in np.argsort(norms)[-k:][::-1]]
            selected = rec["selection"][task]["components"]
            rng = np.random.default_rng([0, list(SHAPES).index(size), seed, TASKS.index(task)])
            draws = draw_controls(size, selected, rng)
            cases.append(
                {"id": ident, "initial": initial, "depth": draws, "column_norms": norms.tolist()}
            )
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = build(args.sources)
    with args.output.open("x") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
