"""When does an attention head first enter a task's selection?

The paired interventions select the components with the largest column norms at two
rank landmarks, which fall at different steps for different tasks. This analysis applies
the same rule to every saved effect matrix through step 9,000, where all 140 primary
trajectories have one. It reports the first checkpoint at which a selection contains an
attention head, how far the score has risen by then, how much the selections of two
tasks of one run overlap at the same checkpoint, and, for the landmark selections of the
paired interventions, which of two compared selections was made later.

Run without arguments to check the bundled summary. `--raw DIR` recomputes the saved
selections from the archived matrices, and `--json` prints a regenerated summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.analysis import midpoint_change, rank_diagnostics
from src.analysis.step_zero_sets import SHAPES, TASKS
from src.interventions.landmark_plan import LATE as EVALUATED
from src.interventions.landmark_plan import RULES

SAVED = ROOT / "results/diagnostics/selected.csv"
LANDMARKS = ROOT / "results/landmark_selections/selections.json"
EVIDENCE = ROOT / "paper/source/evidence/head_entry.json"
FRACTION = 0.025
# Heads enter the selections early in training, so the summary of entry uses the checkpoints through this step.
LAST = 9000
LARGER = ("pythia-160m", "pythia-410m")
# Steps for which the summary lists counts and overlaps.
SHOWN = (64, 128, 256, 512, 1000, 2000, 3000, 4000, 9000)
# Most first entries fall between these two steps.
WINDOW = (512, 2000)
# Landmark selections made from this step on come after the early rank drop.
LATE = 512
# The layers of the selected components are counted for the selections from this step on.
SPECIFIC = 1000
# Steps at which the figure of the paper shows the layers of the selections.
PICTURED = (128, 2000, 143000)
# Steps whose selections are compared with the selection at the final checkpoint.
KEPT = (512, 1000, 2000, 4000, 9000, 20000, 60000, 100000)
FINAL = EVALUATED[-1]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def label(model, index):
    """Name of a column. Heads come first, layer by layer, then one MLP per layer."""
    layers, heads = SHAPES[model]
    if index < layers * heads:
        return f"h{index // heads}.{index % heads}"
    return f"m{index - layers * heads}"


def is_head(part):
    check(part[0] in "hm", f"component ID {part}")
    return part[0] == "h"


def budget(model):
    layers, heads = SHAPES[model]
    return int(layers * (heads + 1) * FRACTION)


def select(matrix, model):
    """The components with the largest column norms, largest first."""
    layers, heads = SHAPES[model]
    p = np.asarray(matrix)
    check(p.shape == (100, layers * (heads + 1)), "matrix shape")
    norms = np.linalg.norm(p, axis=0)
    return [label(model, int(i)) for i in np.argsort(norms)[-budget(model) :][::-1]]


def compute(raw, curves):
    """One row per trajectory and checkpoint."""
    for ident, curve in curves.items():
        for step in curve:
            paths = (raw / source / f"{ident}/step{step}_P.npy" for source in rank_diagnostics.sources(step))
            path = next((p for p in paths if p.is_file()), None)
            check(path is not None, f"no matrix of {ident} at step {step}")
            chosen = select(np.load(path, allow_pickle=False), ident.split("/")[0])
            yield {"id": ident, "step": step, "components": " ".join(chosen)}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "step", "components"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    rows = defaultdict(dict)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows[row["id"]][int(row["step"])] = row["components"].split()
    return rows


def first_head(chosen, grid):
    """First step of the grid at which the selection contains a head. None if there is none."""
    return next((s for s in grid if any(map(is_head, chosen[s]))), None)


def share(score, k):
    """Part of the rise from the three-point baseline to the peak that the score has covered."""
    score = np.asarray(score, dtype=float)
    start = score[:3].mean()
    return float((score[k] - start) / (score.max() - start))


def jaccard(a, b):
    """Shared components over all components of two selections, as an exact fraction."""
    a, b = set(a), set(b)
    return Fraction(len(a & b), len(a | b))


def order(pairs):
    return {
        "before": sum(a < b for a, b in pairs),
        "same": sum(a == b for a, b in pairs),
        "after": sum(a > b for a, b in pairs),
    }


def counts(values):
    return {str(k): n for k, n in sorted(Counter(values).items())}


def cell(rows):
    """Summary of the trajectories of one task and model size."""
    entered = [r for r in rows if r["first"] is not None]
    report = {
        "n": len(rows),
        "first": counts(r["first"] for r in entered),
        "never": len(rows) - len(entered),
        "midpoint": counts(r["mid"] for r in rows),
        "midpoint_median": int(np.median([r["mid"] for r in rows])),
        **order([(r["first"], r["mid"]) for r in entered]),
        "below_tenth": sum(r["share"] < 0.1 for r in entered),
        "below_half": sum(r["share"] < 0.5 for r in entered),
    }
    report["share_median"] = round(float(np.median([r["share"] for r in entered])), 6) if entered else None
    return report


def layer_counts(rows):
    """Selected heads and MLPs by layer from step 1,000 on, for the trajectories of one task and size.

    Layers are counted from zero here, as in the component names. `modal` gives, per
    trajectory, the layer that holds most of its selected heads (the lowest one in a tie).
    """
    layers, _ = SHAPES[rows[0]["model"]]
    heads, mlps, modal = [0] * layers, [0] * layers, Counter()
    for r in rows:
        own = [0] * layers
        for step, chosen in r["chosen"].items():
            if step < SPECIFIC:
                continue
            for part in chosen:
                layer = int(part[1:].split(".")[0])
                if is_head(part):
                    heads[layer] += 1
                    own[layer] += 1
                else:
                    mlps[layer] += 1
        modal["none" if not any(own) else str(own.index(max(own)))] += 1
    return {"n": len(rows), "heads": heads, "mlps": mlps, "modal": dict(sorted(modal.items()))}


def layers_at(rows, step):
    """Selected heads and MLPs by layer at one step, for the trajectories of one task and size."""
    layers, _ = SHAPES[rows[0]["model"]]
    heads, mlps = [0] * layers, [0] * layers
    for r in rows:
        for part in r["whole"][step]:
            layer = int(part[1:].split(".")[0])
            (heads if is_head(part) else mlps)[layer] += 1
    return {"n": len(rows), "heads": heads, "mlps": mlps}


def overlap_curve(groups):
    """Mean overlap of two tasks' selections in the complete runs of one size, at every checkpoint."""
    return {
        str(s): round(
            float(np.mean([float(jaccard(g[a]["whole"][s], g[b]["whole"][s])) for g in groups for a, b in combinations(TASKS, 2)])),
            6,
        )
        for s in rank_diagnostics.STEPS
    }


def turnover(rows):
    """How much of a selection is still selected at the final checkpoint, by step of the selection.

    The overlap is the number of components in both selections over the number in either.
    """
    final = rank_diagnostics.STEPS[-1]

    def cell(group):
        return {
            "n": len(group),
            **{
                str(s): round(float(np.mean([float(jaccard(r["whole"][s], r["whole"][final])) for r in group])), 6)
                for s in KEPT
            },
            # Trajectories whose final selection contains a head.
            "final_with_head": sum(any(map(is_head, r["whole"][final])) for r in group),
        }

    return {
        "by_size": {model: cell([r for r in rows if r["model"] == model]) for model in SHAPES},
        "by_task": {task: cell([r for r in rows if r["task"] == task and r["model"] in LARGER]) for task in TASKS},
    }


def landmark_pairs(units):
    """For ordered pairs with a head among the unique components, which selection was made later.

    Pairs with a selection at the final checkpoint are left out, as in the interventions.
    """
    tally = Counter()
    for tasks in units.values():
        for target, source in permutations(TASKS, 2):
            own, other = (set(tasks[t]["top"]) for t in (target, source))
            if max(tasks[t]["step"] for t in (target, source)) >= FINAL:
                continue
            sides = (any(map(is_head, own - other)), any(map(is_head, other - own)))
            if not any(sides):
                tally["mlp"] += own != other
                continue
            tally["head"] += 1
            tally["with_induction"] += "induction" in (target, source)
            if all(sides):
                tally["both"] += 1
                continue
            with_head, without = (target, source) if sides[0] else (source, target)
            a, b = tasks[with_head]["step"], tasks[without]["step"]
            tally["later" if a > b else "same" if a == b else "earlier"] += 1
            tally["with_induction_later"] += with_head == "induction" and a > b
    return {k: tally[k] for k in ("head", "mlp", "later", "same", "earlier", "both", "with_induction", "with_induction_later")}


def reassignment(groups):
    """Leads of the first head over the midpoint checkpoint, for the own and for another task's head."""

    def leads(a, b):
        return a["first"] is not None and a["first"] < b["mid"]

    return {
        "runs": len(groups),
        "own": sum(leads(g[t], g[t]) for g in groups for t in TASKS),
        "own_n": len(groups) * len(TASKS),
        "other": sum(leads(g[u], g[t]) for g in groups for t in TASKS for u in TASKS if u != t),
        "other_n": len(groups) * len(TASKS) * (len(TASKS) - 1),
    }


def analyze():
    curves, _ = rank_diagnostics.load_curves()
    saved = read_csv(SAVED)
    check(saved.keys() == curves.keys(), "trajectories of the saved selections")
    grid = [s for s in rank_diagnostics.STEPS if s <= LAST]
    check(all(s in grid for s in SHOWN), "steps of the summary")
    rows, runs = [], defaultdict(dict)
    for ident, curve in curves.items():
        model, task, seed = ident.split("/")
        whole = saved[ident]
        check(list(whole) == rank_diagnostics.STEPS, f"selections of {ident}")
        # The summary of head entry uses the checkpoints through step 9,000.
        chosen = {s: whole[s] for s in grid}
        check(all(len(c) == len(set(c)) == budget(model) for c in chosen.values()), f"budget of {ident}")
        steps = list(curve)
        score = [v[1] for v in curve.values()]
        first = first_head(chosen, grid)
        row = {
            "id": ident,
            "model": model,
            "task": task,
            "first": first,
            # Checkpoint at which the score has reached its behavioral midpoint.
            "mid": steps[midpoint_change.midpoint_index(score)],
            "share": None if first is None else share(score, steps.index(first)),
            "chosen": chosen,
            "whole": whole,
        }
        rows.append(row)
        runs[model, seed][task] = row
    complete = {run: tasks for run, tasks in runs.items() if set(tasks) == set(TASKS)}

    # The saved table must reproduce every landmark selection of the paired interventions.
    landmarks = {rule: json.loads(LANDMARKS.read_text())["primary"][rule] for rule in RULES}
    reproduced = 0
    for rule, units in landmarks.items():
        check({("pythia-" + r.split("-")[0], "seed" + r.split("-")[1]) for r in units} == set(complete), "complete runs")
        for run, tasks in units.items():
            size, seed = run.split("-")
            for task, choice in tasks.items():
                if choice["step"] <= LAST:
                    mine = saved[f"pythia-{size}/{task}/seed{seed}"][choice["step"]]
                    check(sorted(mine) == sorted(choice["top"]), f"{rule} selection of {run}/{task}")
                    reproduced += 1

    larger = [r for r in rows if r["model"] in LARGER]
    small = [r for r in rows if r["model"] == "pythia-70m"]
    entered = [r for r in larger if r["first"] is not None]
    induction = [r for r in larger if r["task"] == "induction"]
    bottom = landmarks["bottom"]
    others = [c["step"] for tasks in bottom.values() for t, c in tasks.items() if t != "induction"]
    own = [tasks["induction"]["step"] for tasks in bottom.values()]
    report = {
        "last_step": LAST,
        "checkpoints": len(grid),
        "n": len(rows),
        "budget": {model: budget(model) for model in SHAPES},
        "landmarks_reproduced": reproduced,
        "cells": {
            task: {model: cell([r for r in rows if (r["task"], r["model"]) == (task, model)]) for model in SHAPES}
            for task in TASKS
        },
        "larger": {
            "n": len(larger),
            "entered": len(entered),
            "by_128": sum(r["first"] <= 128 for r in entered),
            "window": sum(WINDOW[0] <= r["first"] <= WINDOW[1] for r in entered),
            "window_steps": list(WINDOW),
            **order([(r["first"], r["mid"]) for r in entered]),
            "below_tenth": sum(r["share"] < 0.1 for r in entered),
            "below_half": sum(r["share"] < 0.5 for r in entered),
        },
        "induction": {
            "n": len(induction),
            "first": counts(r["first"] for r in induction),
            "midpoint": counts(r["mid"] for r in induction),
        },
        # At 70M the budget is one component.
        "small": {
            "n": len(small),
            "entered": {t: sum(r["first"] is not None for r in small if r["task"] == t) for t in TASKS},
            "selections": len(small) * len(grid),
            "mlp": sum(not is_head(c[0]) for r in small for c in r["chosen"].values()),
            "first_mlp": sum(c == ["m0"] for r in small for c in r["chosen"].values()),
        },
        "reassignment": reassignment([g for (m, _), g in complete.items() if m in LARGER]),
        # Trajectories whose selection contains a head, by model size and step.
        "with_head": {
            model: {
                "n": sum(r["model"] == model for r in rows),
                **{str(s): sum(any(map(is_head, r["chosen"][s])) for r in rows if r["model"] == model) for s in SHOWN},
            }
            for model in SHAPES
        },
        "overlap": {},
        # Which layers hold the selected components once the selections differ between tasks.
        "layers": {
            "from_step": SPECIFIC,
            "checkpoints": sum(s >= SPECIFIC for s in grid),
            "cells": {
                model: {task: layer_counts([r for r in rows if (r["model"], r["task"]) == (model, task)]) for task in TASKS}
                for model in SHAPES
            },
        },
        "turnover": turnover(rows),
        "overlap_curve": {
            model: overlap_curve([tasks for (m, _), tasks in complete.items() if m == model]) for model in SHAPES
        },
        "layers_at": {
            str(step): {
                model: {
                    task: layers_at([r for r in rows if (r["model"], r["task"]) == (model, task)], step)
                    for task in TASKS
                }
                for model in SHAPES
            }
            for step in PICTURED
        },
        "landmark_pairs": landmark_pairs(bottom),
        "landmark_steps": {
            "late_step": LATE,
            "runs": len(bottom),
            "induction_late": sum(s >= LATE for s in own),
            "others": len(others),
            "others_early": sum(s < LATE for s in others),
        },
    }
    for model in SHAPES:
        groups = [tasks for (m, _), tasks in complete.items() if m == model]
        by_step = {}
        for s in SHOWN:
            values = [jaccard(g[a]["chosen"][s], g[b]["chosen"][s]) for g in groups for a, b in combinations(TASKS, 2)]
            identical = sum(v == 1 for v in values)
            # A head counts once per run. It is shared when two or more tasks of the run select it.
            tally = [Counter(c for t in TASKS for c in g[t]["chosen"][s] if is_head(c)) for g in groups]
            by_step[str(s)] = {
                "mean": round(float(sum(values) / len(values)), 6),
                "identical": identical,
                "heads": sum(len(t) for t in tally),
                "heads_shared": sum(n > 1 for t in tally for n in t.values()),
            }
        report["overlap"][model] = {"runs": len(groups), "pairs": len(groups) * 10, **by_step}
    return json.loads(json.dumps(report))


def verify(raw=None):
    if raw:
        saved = read_csv(SAVED)
        for row in compute(raw, rank_diagnostics.load_curves()[0]):
            check(
                saved[row["id"]][row["step"]] == row["components"].split(),
                f"selection of {row['id']} at step {row['step']}",
            )
    report = analyze()
    check(report == json.loads(EVIDENCE.read_text(encoding="utf-8")), "head-entry summary drift")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="directory with the archived effect matrices")
    parser.add_argument("--write", action="store_true", help="with --raw, rewrite the saved table")
    parser.add_argument("--json", action="store_true", help="emit a regenerated summary")
    args = parser.parse_args()
    if args.write:
        check(args.raw is not None, "--write needs --raw")
        write_csv(SAVED, compute(args.raw, rank_diagnostics.load_curves()[0]))
    if args.json:
        print(json.dumps(analyze(), indent=2, allow_nan=False))
        return
    report = verify(args.raw)
    big = report["larger"]
    print(f"Selections on the {report['checkpoints']} checkpoints through step {LAST:,}")
    print(
        f"160M and 410M: a head enters in {big['entered']} of {big['n']} trajectories, "
        f"in {big['window']} of them between steps {WINDOW[0]} and {WINDOW[1]:,}, in none by step 128"
        if not big["by_128"]
        else "review the entries by step 128"
    )
    print(f"Score below a tenth of its rise at the first head: {big['below_tenth']} of {big['entered']}")
    print("Task        Size   First head at (trajectories)          Median midpoint checkpoint")
    for task, by_size in report["cells"].items():
        for model in LARGER:
            c = by_size[model]
            first = ", ".join(f"{int(s):,} ({n})" for s, n in c["first"].items()) or "never"
            print(f"{task:<11} {model[7:]:<6} {first:<37} {c['midpoint_median']:,}")
    for model in LARGER:
        o = report["overlap"][model]
        print(
            f"Mean overlap of two tasks' selections at {model[7:]}:",
            ", ".join(f"step {s} {o[str(s)]['mean']:.2f}" for s in (512, 1000, 2000)),
        )
    pairs = report["landmark_pairs"]
    print(f"Head pairs at Bottom in which the selection with the head was made later: {pairs['later']} of {pairs['head']}")


if __name__ == "__main__":
    main()
