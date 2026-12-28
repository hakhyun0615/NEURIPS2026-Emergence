"""Control sets for the components selected at the lowest point of the rank.

For every target of the 30 Pythia runs the final model is tested with

* the set that the same rule selects at initialization;
* up to five sets with the same number of heads and MLPs in each third of the layers;
* for each of those, a set that keeps its exact overlap with the target's selection and
  redraws the rest by type from outside the selection;
* five sets drawn by type from outside the selection.

For every ordered pair of tasks with different selections in the 24 complete runs, the
components unique to the target are also replaced by random components that match them by
type and depth third (`src/interventions/matched_draws.py`).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analysis.step_zero_sets import SHAPES, draw_controls, inventory
from src.interventions import matched_draws
from src.interventions.landmark_plan import DATA, FOUR, TASKS, check, key, parts, profile

SEED = 20261227
PANELS = ("primary", "common")
KINDS = ("depth", "overlap", "random")


def initial_sets():
    """The selection at step zero for each run and task, from the saved step-zero norms."""
    out = {}
    for line in (DATA / "pilot/step_zero_sets.jsonl").read_text().splitlines():
        record = json.loads(line)
        model, task, seed = record["id"].split("/")
        names = [name(part) for part in inventory(model)]
        norms = np.asarray(record["column_norms"])
        top = [names[i] for i in np.argsort(norms)[-(len(names) // 40) :]]
        check(set(top) == {name(p) for p in record["initial"]}, record["id"])
        out[model[7:] + "-" + seed[4:], task] = key(top)
    return out


def name(part):
    kind, layer, head = part
    return f"m{layer}" if kind == "mlp" else f"h{layer}.{head}"


def triple(part):
    layer, *head = map(int, part[1:].split("."))
    return ("head", layer, head[0]) if part[0] == "h" else ("mlp", layer, -1)


def redraw(run, keep, own, rng):
    """Keep some components of a selection and redraw the others by type from outside it."""
    drawn = set(keep)
    names = [name(p) for p in inventory("pythia-" + run.split("-")[0])]
    for kind, n in sorted(Counter(p[0] for p in own - keep).items()):
        pool = [p for p in names if p[0] == kind and p not in own]
        drawn.update(pool[i] for i in rng.choice(len(pool), n, replace=False))
    return drawn


def draws(run, task, selected):
    size, seed = run.split("-")
    model = "pythia-" + size
    ids = [list(SHAPES).index(model), int(seed), TASKS.index(task)]

    def rng(n):
        return np.random.default_rng([SEED, n, *ids])

    own = set(selected)
    depth = [
        {name(p) for p in d} for d in draw_controls(model, sorted(map(triple, own)), rng(0))
    ]
    source = rng(1)
    overlap = [redraw(run, d & own, own, source) for d in depth]
    source = rng(2)
    outside = [redraw(run, set(), own, source) for _ in range(5)]
    for d, o in zip(depth, overlap, strict=True):
        check(d != own and profile(run, d) == profile(run, own), (run, task))
        check(o & own == d & own and profile(run, o, "type") == profile(run, own, "type"), run)
    check(not any(r & own for r in outside), run)
    return {"depth": [*map(key, depth)], "overlap": [*map(key, overlap)], "random": [*map(key, outside)]}


def build(plan):
    initial = initial_sets()
    targets = {
        panel: {
            run: {
                t: {
                    "own": key(tasks[t]["top"]),
                    "initial": initial[run, t],
                    **draws(run, t, tasks[t]["top"]),
                }
                for t in TASKS
            }
            for run, tasks in plan[panel]["bottom"].items()
        }
        for panel in PANELS
    }
    complete = {
        run: {
            "complete": True,
            "tasks": {t: {"aligned": {"selected": key(tasks[t]["top"])}} for t in TASKS},
        }
        for run, tasks in plan["primary"]["bottom"].items()
    }
    return {"targets": targets, "matched": matched_draws.build(complete)}


def queries(controls):
    """Sets to replace at step 143,000, by run, prompt batch and target task."""
    out = {}

    def add(run, task, items, sources=TASKS):
        for batch, valid in (("py0", TASKS), ("py3", FOUR)):
            if task in valid and any(s in valid for s in sources):
                out.setdefault(run, {}).setdefault(f"{batch}_{task}", set()).update(items)

    for runs in controls["targets"].values():
        for run, tasks in runs.items():
            for t, cell in tasks.items():
                add(run, t, [cell["own"], cell["initial"], *(s for k in KINDS for s in cell[k])])
                add(run, t, [tasks[u]["own"] for u in TASKS])
    for run, rows in controls["matched"].items():
        for row in rows:
            add(
                run,
                row["target"],
                [row["own"], row["unique"], *row["control"], *row["full"]],
                [row["source"]],
            )
    return out


__all__ = ["build", "queries", "parts"]
