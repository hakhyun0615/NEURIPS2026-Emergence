"""Does a task's own selection matter more when all tasks select at the same checkpoint?

The paired interventions of the paper select components at each task's own rank landmark,
so two compared selections are usually made at different steps. Here every task of a
complete run selects at the same checkpoint, for each of the 34 checkpoints of training,
with the rule of the paper (the largest 2.5% of the column norms). For every ordered
pair of tasks whose two selections differ, the final model of the run is evaluated with the
whole sets and with the components unique to each set replaced by their means.

`--plan` prints the list of component sets for `python -m src.experiments.bottom_selection`,
which measures them at the final checkpoint. Run without arguments to check the bundled
summary, or with `--json` to print a regenerated one.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.analysis import head_entry
from src.analysis.pair_bootstrap import Direction, summarize
from src.analysis.step_zero_sets import TASKS

SAVED = ROOT / "results/common_steps/scores.json"
EARLIER = ROOT / "results/landmark_selections/scores.json"
EVIDENCE = ROOT / "paper/source/evidence/common_steps.json"
# The second prompt batch has no new Factual prompts.
BATCHES = {"py0": TASKS, "py3": tuple(t for t in TASKS if t != "factual")}
SIZES = ("70m", "160m", "410m")
# Steps for which the summary lists every group.
SHOWN = (128, 512, 1000, 2000, 4000, 9000, 50000, 143000)
# Heads enter the selections from this step on.
LATE = 1000
# The interventions were measured for the selections through this step, the end of training.
LAST = 143000
TOLERANCE = 1e-3


def check(condition, message):
    if not condition:
        raise ValueError(message)


def part_order(part):
    return (part.startswith("m"), *map(int, part[1:].split(".")))


def label(parts):
    """Name of a component set in the intervention records: heads by layer, then MLPs."""
    return ",".join(sorted(parts, key=part_order))


def selections():
    """Selections of the complete runs: run, then task, then step."""
    runs = defaultdict(dict)
    for ident, series in head_entry.read_csv(head_entry.SAVED).items():
        model, task, seed = ident.split("/")
        runs[model[7:] + "-" + seed[4:]][task] = {s: set(parts) for s, parts in series.items() if s <= LAST}
    complete = {r: t for r, t in sorted(runs.items()) if set(t) == set(TASKS)}
    check(len(complete) == 24, "complete runs")
    return complete


def pairs(tasks, step):
    """Ordered pairs of tasks whose selections at the step differ: target, source, own set, other set."""
    for target in TASKS:
        for source in TASKS:
            own, other = tasks[target][step], tasks[source][step]
            if target != source and own != other:
                check(len(own) == len(other), "selection sizes")
                yield target, source, own, other


def plan():
    """Component sets to replace at the final checkpoint of each complete run."""
    jobs = {}
    for run, tasks in selections().items():
        wanted = defaultdict(set)
        for step in sorted(tasks[TASKS[0]]):
            for target, _, own, other in pairs(tasks, step):
                wanted[target].update(map(label, (own, other, own - other, other - own)))
        jobs[run] = {
            f"{batch}_{task}": ["", *sorted(wanted[task])]
            for batch, tasks_of_batch in BATCHES.items()
            for task in tasks_of_batch
            if wanted[task]
        }
    return {run: keys for run, keys in jobs.items() if keys}


def decrease(raw, parts):
    """Relative decrease of the clean score when the set is replaced by its means."""
    return (raw[""] - raw[label(parts)]) / abs(raw[""])


def directions(scores, batch, tasks_of_batch, steps):
    """One record per step and ordered pair with different selections."""
    rows = []
    for run, tasks in selections().items():
        for step in steps:
            for target, source, own, other in pairs(tasks, step):
                if target not in tasks_of_batch or source not in tasks_of_batch:
                    continue
                raw = scores[run][f"{batch}_{target}"]
                mine, theirs = decrease(raw, own - other), decrease(raw, other - own)
                rows.append(
                    {
                        "step": step,
                        "row": Direction(
                            run,
                            target,
                            source,
                            decrease(raw, own) - decrease(raw, other),
                            mine - theirs,
                        ),
                        "own": mine,
                        "other": theirs,
                        "induction": "induction" in (target, source),
                        "head": any(part[0] == "h" for part in (own ^ other)),
                    }
                )
    return rows


def cell(rows):
    """Mean contrasts with intervals that resample runs within model size."""
    if not rows:
        return {"n": 0, "runs": 0}
    s = summarize([r["row"] for r in rows], single=True)
    values = [r["row"].unique for r in rows]
    return {
        "n": len(rows),
        "runs": s["runs"],
        "unique": s["unique"],
        "whole": s["whole"],
        "own": round(sum(r["own"] for r in rows) / len(rows), 9),
        "other": round(sum(r["other"] for r in rows) / len(rows), 9),
        "positive": sum(v > 0 for v in values),
        "negative": sum(v < 0 for v in values),
        "median": round(median(values), 9),
    }


def groups(rows, tasks_of_batch):
    return {
        "all": cell(rows),
        "induction": cell([r for r in rows if r["induction"]]),
        "rest": cell([r for r in rows if not r["induction"]]),
        "head": cell([r for r in rows if r["head"]]),
        "mlp": cell([r for r in rows if not r["head"]]),
        "by_size": {
            size: cell([r for r in rows if r["row"].run.split("-")[0] == size]) for size in SIZES
        },
        # The same contrast without the pairs that involve one task, for every task in turn.
        "without": {
            t: cell([r for r in rows if t not in (r["row"].target, r["row"].source)]) for t in tasks_of_batch
        },
    }


def by_task(rows, tasks_of_batch):
    """The same contrast for each target, and for each ordered pair of target and source."""
    return {
        "by_target": {t: cell([r for r in rows if r["row"].target == t]) for t in tasks_of_batch},
        "by_pair": {
            t: {s: cell([r for r in rows if (r["row"].target, r["row"].source) == (t, s)]) for s in tasks_of_batch if s != t}
            for t in tasks_of_batch
        },
    }


def validate(data):
    """Coverage of the plan, and agreement with the sets that the landmark run also measured."""
    scores, jobs = data["scores"], plan()
    check(set(scores) == set(jobs) == set(data["checkpoints"]), "checkpoints of the saved scores")
    earlier = json.loads(EARLIER.read_text(encoding="utf-8"))
    recorded = json.loads((ROOT / "results/landmark_selections/checkpoints.json").read_text(encoding="utf-8"))
    shared, worst, values = 0, 0.0, 0
    for run, keys in jobs.items():
        check(data["checkpoints"][run] == recorded[run]["sha"], f"revision of {run}")
        check(set(scores[run]) == set(keys), f"prompt batches of {run}")
        for key, labels in keys.items():
            check(list(scores[run][key]) == labels, f"sets of {run} {key}")
            values += len(labels)
            for name in labels:
                if name in earlier[run].get(key, {}):
                    shared += 1
                    worst = max(worst, abs(scores[run][key][name] - earlier[run][key][name]))
    check(worst < TOLERANCE, "scores shared with the landmark run")
    return {"checkpoints": len(scores), "values": values, "shared": shared, "max_difference": round(worst, 9)}


def analyze():
    data = json.loads(SAVED.read_text(encoding="utf-8"))
    report = {"validation": validate(data), "panels": {}}
    chosen = selections()
    steps = sorted(next(iter(chosen.values()))[TASKS[0]])
    report["runs"], report["steps"] = len(chosen), steps
    for name, batch, tasks_of_batch in (("five", "py0", TASKS), ("four", "py0", BATCHES["py3"]), ("fresh", "py3", BATCHES["py3"])):
        rows = directions(data["scores"], batch, tasks_of_batch, steps)
        ordered = len(chosen) * len(tasks_of_batch) * (len(tasks_of_batch) - 1)
        report["panels"][name] = {
            "ordered_pairs": ordered,
            "by_step": {str(s): groups([r for r in rows if r["step"] == s], tasks_of_batch) for s in steps},
            # Selections made before and after heads enter, pooled over steps. Runs stay the unit.
            "early": groups([r for r in rows if r["step"] < LATE], tasks_of_batch),
            "late": {
                **groups([r for r in rows if r["step"] >= LATE], tasks_of_batch),
                **by_task([r for r in rows if r["step"] >= LATE], tasks_of_batch),
            },
        }
    return json.loads(json.dumps(report))


def verify():
    report = analyze()
    check(report == json.loads(EVIDENCE.read_text(encoding="utf-8")), "common-step summary drift")
    return report


def show(report):
    panel = report["panels"]["five"]
    print(f"Selections of all five tasks at one checkpoint, {report['runs']} complete runs, final-step effects")
    print("Step    Pairs   Own minus other [95% interval]     With Induction            Other pairs")

    def text(c):
        if not c["n"]:
            return f"{'none':<26}"
        u = c["unique"]
        span = "" if u["interval"] is None else f" [{u['interval'][0]:+.2f}, {u['interval'][1]:+.2f}]"
        return f"{c['n']:>4} {u['estimate']:+.2f}{span:<17}"

    for step, g in panel["by_step"].items():
        print(f"{int(step):>5}   {text(g['all'])}   {text(g['induction'])}   {text(g['rest'])}")
    for name in ("early", "late"):
        g = panel[name]
        print(f"{name:>5}   {text(g['all'])}   {text(g['induction'])}   {text(g['rest'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="print the sets to measure")
    parser.add_argument("--json", action="store_true", help="emit a regenerated summary")
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(plan(), sort_keys=True))
        return
    if args.json:
        print(json.dumps(analyze(), indent=2, allow_nan=False))
        return
    show(verify())


if __name__ == "__main__":
    main()
