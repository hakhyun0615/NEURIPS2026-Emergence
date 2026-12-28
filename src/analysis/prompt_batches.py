"""Check the curves of three runs on three prompt batches and compare the batches.

The three runs of seed 1234 were measured again at all 34 checkpoints, with the prompts of
the primary curves (`py0`) and with two other prompt batches (`py3`, `py4`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(BASE))

from src.interventions.checkpoints import PY_STEPS, check

from src.analysis.events import event_times
from src.analysis.saved_curves import RESULTS, join_curve, read_json

B = BASE / "results" / "prompt_batches"
TASKS = ("sva4", "induction", "ioi", "factual", "docstring")
BATCHES = ("py0", "py3", "py4")
RUNS = ("70m", "160m", "410m")
WIDTH = {"70m": 54, "160m": 156, "410m": 408}
FIELDS = ("run", "task", "batch", "step", "rank", "score")


def series():
    for run, step in product(RUNS, PY_STEPS):
        yield f"{run}-1234" + ("" if step == 143000 else f"-{step}"), run, step


def erank(x):
    s = np.linalg.svd(x, compute_uv=False)
    s = s[s > 1e-12]
    check(len(s), "zero table")
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def from_raw(folder):
    for name, run, step in series():
        data = json.loads((folder / f"{name}.json").read_text())
        check(data["name"] == name, name)
        with np.load(folder / f"{name}.npz") as source:
            keys = {b + "_" + t for b, t in product(BATCHES, TASKS)}
            check(
                set(data["values"]) == keys
                and set(source.files) == keys | {k + "_clean" for k in keys},
                name,
            )
            for batch, task in product(BATCHES, TASKS):
                k = batch + "_" + task
                x = source[k].astype("float64")
                clean = source[k + "_clean"].astype("float64")
                check(x.shape == (100, WIDTH[run]) and clean.shape == (100,), k)
                check(np.isfinite(x).all() and np.isfinite(clean).all(), name)
                rank = erank(x)
                score = float(clean.mean())
                check(np.allclose([rank, score], data["values"][k], rtol=0, atol=1e-8), (name, k))
                yield (run, task, batch, step, rank, score)


def export(folder, output):
    rows = list(from_raw(folder))
    with output.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        for row in rows:
            w.writerow([*row[:4], *(f"{z:.9f}" for z in row[4:])])
    print(len(rows), "validated matrices", file=sys.stderr)


def read(folder=B):
    data = {}
    with (folder / "curves.csv").open() as f:
        for r in csv.DictReader(f):
            key = (r["run"], r["task"], r["batch"], int(r["step"]))
            check(key not in data, "duplicate")
            data[key] = {k: float(r[k]) for k in FIELDS[4:]}
            check(all(math.isfinite(n) for n in data[key].values()), key)
    check(set(data) == set(product(RUNS, TASKS, BATCHES, PY_STEPS)), "measurements")
    return data


def midpoint_interval(rank, score):
    """The checkpoint that closes the interval in which the score reaches half of its rise.

    None when the rank has no fall or the score has no rise to locate.
    """
    steps, rank, score = (np.asarray(x) for x in (PY_STEPS, rank, score))
    if None in event_times(steps, rank, score):
        return None
    reached = np.flatnonzero(score >= (score[:3].mean() + max(score)) / 2)
    return int(steps[reached[0]])


def validation(data):
    """The first batch against the primary curves, which another implementation measured."""
    tr = read_json(RESULTS)["trajectories"]
    diffs = []
    complete = 0
    for r in tr:
        if not r["id"].endswith("/seed1234"):
            continue
        run = r["model"].split("-")[-1]
        saved = join_curve(r)
        for step, (a, b) in saved.items():
            z = data[run, r["task"], "py0", step]
            diffs.append((abs(a - z["rank"]), abs(b - z["score"])))
        complete += set(saved) == set(PY_STEPS)
    check(len(diffs) == 500, "observations shared with the primary curves")
    check(complete == 14, "complete trajectories shared with the primary curves")
    return dict(
        n=len(diffs),
        complete=complete,
        ranks_over_milli=sum(int(a > 0.001) for a, _ in diffs),
        rank_max=round(max(a for a, b in diffs), 8),
        score_max=round(max(b for a, b in diffs), 8),
    )


def analyze(folder=B):
    data = read(folder)

    def curve(run, task, batch, field):
        return [data[run, task, batch, s][field] for s in PY_STEPS]

    def intervals(batch):
        return {
            (r, t): midpoint_interval(curve(r, t, batch, "rank"), curve(r, t, batch, "score"))
            for r, t in product(RUNS, TASKS)
        }

    result = {
        "trajectories": len(RUNS) * len(TASKS),
        "validation": validation(data),
        "batches": {},
    }
    first = intervals("py0")
    for b in BATCHES[1:]:
        correlations = [
            float(np.corrcoef(curve(r, t, "py0", "rank"), curve(r, t, b, "rank"))[0, 1])
            for r, t in product(RUNS, TASKS)
        ]
        other = intervals(b)
        located = [k for k in first if None not in (first[k], other[k])]
        result["batches"][b] = {
            "median_pearson": round(float(np.median(correlations)), 6),
            "midpoint_interval_changes": sum(first[k] != other[k] for k in located),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="directory of per-checkpoint NPZ/JSON files")
    parser.add_argument("--directory", type=Path, default=B)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.export:
        export(args.export, args.directory / "curves.csv")
    result = analyze(args.directory)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        check(result == json.loads((B / "summary.json").read_text()), "summary of the prompt batches")
        print(len(RUNS) * len(TASKS) * len(BATCHES) * len(PY_STEPS), "measurements checked")


if __name__ == "__main__":
    main()
