"""Split the unique-component contrast by the type of the components that differ.

Two tasks in one run select equally many components. When their sets differ, the
components unique to each set are either all whole MLPs or include at least one
attention head. This script reports the final-checkpoint contrast separately for
those two kinds of ordered pairs, and counts the heads among the selections.

The only inputs are the saved selections and intervention scores. Run without
arguments to validate the bundled summary, or use --json to emit a fresh one.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.analysis.landmarks import B, describe, load, panel_result, row
from src.analysis.pair_bootstrap import summarize
from src.interventions.landmark_plan import (
    EARLIER,
    FOUR,
    LATE as EVALUATION_STEPS,
    RULES,
    TASKS,
    key,
    model_name,
)

EVIDENCE = ROOT / "paper/source/evidence/component_types.json"
PANELS = ("primary", "common", "full")
# Selections made at or after this step follow the early rank drop in every Pythia run.
LATE = 512


def check(condition, message):
    if not condition:
        raise ValueError(message)


def is_head(part):
    check(part[0] in "hm", f"component ID {part}")
    return part[0] == "h"


def stratum(run):
    return run.split("-")[0]


BATCHES = [("five", "py0", TASKS), ("four", "py0", FOUR), ("fresh", "py3", FOUR)]


def head_counts(units):
    """Heads among the selected components, by task, model family and selection step."""
    by_task, sets, by_stratum = Counter(), Counter(), Counter()
    late, early = Counter(), Counter()
    slots = 0
    for run, tasks in units.items():
        check(set(tasks) == set(TASKS), f"tasks of {run}")
        for task, choice in tasks.items():
            heads = sum(map(is_head, choice["top"]))
            slots += len(choice["top"])
            by_task[task] += heads
            sets[task] += heads > 0
            by_stratum[stratum(run)] += heads
            group = late if choice["step"] >= LATE else early
            group["n"] += 1
            group["with_heads"] += heads > 0
    return {
        "slots": slots,
        "heads": sum(by_task.values()),
        "by_task": {t: by_task[t] for t in TASKS},
        "sets_with_heads": {t: int(sets[t]) for t in TASKS},
        "sets": len(units),
        "by_stratum": dict(sorted(by_stratum.items())),
        "late": {"n": late["n"], "with_heads": int(late["with_heads"])},
        "early": {"n": early["n"], "with_heads": int(early["with_heads"])},
    }


def summary(rows, decreases, reciprocal=True):
    """Mean contrast with its run bootstrap, and the two mean relative decreases."""
    if not rows:
        return {"n": 0, "runs": 0, "estimate": None, "interval": None}
    if reciprocal:
        result = describe(rows)
    else:
        # A head on one side only puts the two directions of a pair in different groups.
        s = summarize(rows, single=True)
        result = {"n": len(rows), "runs": s["runs"], **s["unique"]}
    own, other = zip(*(decreases[r.run, r.target, r.source] for r in rows))
    result["own"] = round(sum(own) / len(own), 9)
    result["other"] = round(sum(other) / len(other), 9)
    check(abs(result["own"] - result["other"] - result["estimate"]) < 1e-8, "mean decreases")
    return result


def split(plan, scores, panel, rule, batch, tasks):
    units = plan[panel][rule]
    _, deltas = panel_result(units, batch, tasks, scores)
    final = EVALUATION_STEPS[-1]
    rows, decreases = [], {}
    for (run, target, source), (_, unique) in sorted(deltas.items()):
        own, other = (set(units[run][t]["top"]) for t in (target, source))
        raw = scores[model_name(run, final)][batch + "_" + target]
        mine, theirs = ((raw[""] - raw[key(s)]) / abs(raw[""]) for s in (own - other, other - own))
        check(abs(mine - theirs - unique) < 1e-9, f"unique contrast of {run}/{target}/{source}")
        record = row(run, target, source, unique)
        decreases[record.run, target, source] = (mine, theirs)
        sides = (any(map(is_head, own - other)), any(map(is_head, other - own)))
        rows.append(
            {
                "row": record,
                "head": any(sides),
                "side": {(True, False): "target", (False, True): "source", (True, True): "both"}.get(
                    sides
                ),
                "induction": "induction" in (target, source),
                "stratum": stratum(run),
            }
        )

    def group(test, reciprocal=True):
        return summary([r["row"] for r in rows if test(r)], decreases, reciprocal)

    report = {
        "all": group(lambda r: True),
        "mlp": group(lambda r: not r["head"]),
        "head": group(lambda r: r["head"]),
        "by_stratum": {},
        "induction": {},
    }
    check(report["mlp"]["n"] + report["head"]["n"] == report["all"]["n"], "partition by type")
    # Which selection holds the head. The two one-sided groups are mirror images.
    report["side"] = {
        name: group(lambda r, name=name: r["side"] == name, reciprocal=name == "both")
        for name in ("target", "source", "both")
    }
    check(report["side"]["target"]["n"] == report["side"]["source"]["n"], "one-sided head pairs")
    report["keys"] = {
        "head": sorted([r["row"].run, r["row"].target, r["row"].source] for r in rows if r["head"]),
        "mlp": sorted(
            [r["row"].run, r["row"].target, r["row"].source] for r in rows if not r["head"]
        ),
    }
    for name in sorted({r["stratum"] for r in rows}):
        report["by_stratum"][name] = {
            "mlp": group(lambda r: r["stratum"] == name and not r["head"]),
            "head": group(lambda r: r["stratum"] == name and r["head"]),
            "with_induction": group(lambda r: r["stratum"] == name and r["induction"]),
            "without_induction": group(lambda r: r["stratum"] == name and not r["induction"]),
        }
    for label, flag in (("with", True), ("without", False)):
        report["induction"][label] = {
            "mlp": group(lambda r: r["induction"] == flag and not r["head"]),
            "head": group(lambda r: r["induction"] == flag and r["head"]),
            "all": group(lambda r: r["induction"] == flag),
        }
    # Head pairs with Induction, by the side on which Induction stands.
    report["induction"]["with"]["head_by_side"] = {
        side: summary(
            [r["row"] for r in rows if r["head"] and getattr(r["row"], side) == "induction"],
            decreases,
            reciprocal=False,
        )
        for side in ("target", "source")
    }
    return report


def analyze():
    plan = load(B / "selections.json")
    scores = load(B / "scores.json")
    report = {"late_step": LATE, "heads": {}}
    for panel in PANELS:
        report["heads"][panel] = {rule: head_counts(plan[panel][rule]) for rule in RULES}
        report[panel] = {
            rule: {
                label: split(plan, scores, panel, rule, batch, tasks)
                for label, batch, tasks in BATCHES
            }
            for rule in RULES
        }
        # Pairs with different sets at Bottom, by whether their sets also differ at Half.
        support = {}
        for label, _, _ in BATCHES:
            bottom, half = (report[panel][rule][label].pop("keys") for rule in RULES)
            later = {tuple(k) for kind in half.values() for k in kind}
            support[label] = {
                kind: {
                    "bottom_only": sum(tuple(k) not in later for k in keys),
                    "both_rules": sum(tuple(k) in later for k in keys),
                }
                for kind, keys in bottom.items()
            }
        report[panel]["support"] = support
        # The first entry into the lowest tenth of the rank range, as a sensitivity check.
        earlier = {}
        for label, batch, tasks in BATCHES:
            cell = split(plan, scores, panel, EARLIER, batch, tasks)
            earlier[label] = {k: cell[k] for k in ("all", "mlp", "head")}
        report[panel]["earlier_rule"] = earlier
    return json.loads(json.dumps(report))


def verify():
    report = analyze()
    check(report == json.loads(EVIDENCE.read_text(encoding="utf-8")), "component type drift")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit a regenerated report")
    args = parser.parse_args()
    if args.json:
        print(json.dumps(analyze(), indent=2, allow_nan=False))
        return
    report = verify()
    print("Final checkpoint · own minus other relative decrease for the unique components")
    print("Panel    Rule  Prompts  Unique parts      Pairs  Runs    Mean     95% interval")
    for panel in PANELS:
        for rule in RULES:
            for label in ("five", "four", "fresh"):
                for kind, title in (("mlp", "MLPs only"), ("head", "include a head")):
                    cell = report[panel][rule][label][kind]
                    if not cell["n"]:
                        continue
                    low, high = cell["interval"] or (float("nan"), float("nan"))
                    print(
                        f"{panel:<8} {rule:<5} {label:<8} {title:<15} {cell['n']:>6} "
                        f"{cell['runs']:>5}  {cell['estimate']:+.4f}  [{low:+.4f}, {high:+.4f}]"
                    )


if __name__ == "__main__":
    main()
