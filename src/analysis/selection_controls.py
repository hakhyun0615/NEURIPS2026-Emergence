"""Controls for the components selected at the lowest rank, from saved batch means.

The report has five parts.

* `initial` compares, at step 143,000, the target's own set with the set that the same rule
  selects at initialization.
* `sets` counts how often two tasks select the same components.
* `late` averages the whole-set contrast over the late checkpoints after both selections.
* `composition` gives the unique-component contrast of the pairs with different selections
  and the whole-set contrast on the second prompt batch.
* `random` compares the components unique to the target with random components of the same
  types and depths while the shared components stay active.

Run without arguments to check the bundled summary, or with `--json` to print a new one.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.analysis.landmarks import B, load
from src.analysis.pair_bootstrap import Direction, summarize
from src.interventions.landmark_plan import FOUR, LATE, TASKS, check, key, model_name, parts, profile

EVIDENCE = ROOT / "paper/source/evidence/selection_controls.json"
BATCHES = (("five", "py0", TASKS), ("four", "py0", FOUR), ("fresh", "py3", FOUR))


def decrease(raw, sets):
    return (raw[""] - raw[sets]) / abs(raw[""])


def contrast(rows):
    """Mean of two decreases and of their difference, with the bootstrap over runs."""
    if not rows:
        return {"n": 0, "runs": 0}
    s = summarize([Direction(*k, a - b, a - b) for k, (a, b) in sorted(rows.items())], single=True)
    return {
        "n": s["n"],
        "runs": s["runs"],
        "a": round(mean(a for a, _ in rows.values()), 9),
        "b": round(mean(b for _, b in rows.values()), 9),
        "difference": s["whole"]["estimate"],
        "interval": s["whole"]["interval"],
    }


def before_the_end(units):
    """Tasks of a run whose selection was made before the final checkpoint."""
    return {t: c for t, c in units.items() if c["step"] < LATE[-1]}


def initial(plan, controls, scores):
    """The target's own set against the set selected at initialization, where they differ."""
    rows = {}
    for run, units in controls["targets"]["primary"].items():
        selected = before_the_end(plan["primary"]["bottom"][run])
        for t in (t for t in TASKS if t in selected):
            raw, cell = scores[run][f"py0_{t}"], units[t]
            if parts(cell["own"]) != parts(cell["initial"]):
                rows[run, t, "initial"] = (decrease(raw, cell["own"]), decrease(raw, cell["initial"]))
    return {**contrast(rows), "larger": sum(a > b for a, b in rows.values())}


def sets(plan, controls):
    """Overlap of the selections of two tasks, and with the selection at initialization."""
    chosen, pairs = Counter(), Counter()
    for run, units in plan["primary"]["bottom"].items():
        for t, c in units.items():
            mine = set(c["top"])
            first = parts(controls["targets"]["primary"][run][t]["initial"])
            chosen["initial_shared"] += len(mine & first)
            chosen["at_the_end"] += c["step"] == LATE[-1]
        for t, u in permutations(TASKS, 2):
            pairs["n"] += 1
            pairs["identical"] += set(units[t]["top"]) == set(units[u]["top"])
            pairs["at_the_end"] += max(units[t]["step"], units[u]["step"]) == LATE[-1]
    return {
        "targets": {k: int(v) for k, v in chosen.items()},
        "pairs": {k: int(v) for k, v in pairs.items()},
    }


def late(plan, scores):
    """Whole-set decreases averaged over the checkpoints after both selections."""
    rows, coverage = {}, Counter()
    different, matched = set(), set()
    for run, units in plan["primary"]["bottom"].items():
        for t, u in permutations(TASKS, 2):
            a, b = (set(units[x]["top"]) for x in (t, u))
            steps = [s for s in LATE if s > max(units[t]["step"], units[u]["step"])]
            coverage[len(steps)] += 1
            if not steps:
                continue
            values = [scores[model_name(run, s)][f"py0_{t}"] for s in steps]
            rows[run, t, u] = tuple(mean(decrease(raw, key(x)) for raw in values) for x in (a, b))
            if a != b:
                different.add((run, t, u))
                if profile(run, a) == profile(run, b):
                    matched.add((run, t, u))
    return {
        "by_steps": {str(k): n for k, n in sorted(coverage.items())},
        "all": contrast(rows),
        "different": contrast({k: v for k, v in rows.items() if k in different}),
        "depth": contrast({k: v for k, v in rows.items() if k in matched}),
    }


def composition(plan, scores):
    """Contrasts at the final checkpoint for the pairs of tasks selected before it."""

    def pairs(batch, tasks):
        unique, whole, matched = {}, {}, set()
        for run, units in plan["primary"]["bottom"].items():
            units = before_the_end(units)
            for t, u in permutations([x for x in tasks if x in units], 2):
                a, b = (set(units[x]["top"]) for x in (t, u))
                raw = scores[run][f"{batch}_{t}"]
                whole[run, t, u] = (decrease(raw, key(a)), decrease(raw, key(b)))
                if a != b:
                    unique[run, t, u] = (decrease(raw, key(a - b)), decrease(raw, key(b - a)))
                    if profile(run, a) == profile(run, b):
                        matched.add((run, t, u))
        return unique, whole, matched

    unique, _, matched = pairs("py0", TASKS)
    _, held, _ = pairs("py3", FOUR)
    return {
        "unique": contrast(unique),
        # Different selections with the same component types in each third of the layers.
        "depth_matched_with_induction": sum("induction" in k[1:] for k in matched),
        "held_out_whole": contrast(held),
    }


def drawn(plan, controls, scores):
    """The target's unique components against random ones of the same types and depths."""
    report, earlier = {"fresh_minus_original": {}}, {}
    for label, batch, tasks in BATCHES:
        report[label] = {}
        for mode in ("both", "target"):
            found, directions = {}, 0
            for run, rows in controls["matched"].items():
                for row in rows:
                    t, u = row["target"], row["source"]
                    if row["mode"] != mode or t not in tasks or u not in tasks:
                        continue
                    if not {t, u} <= before_the_end(plan["primary"]["bottom"][run]).keys():
                        continue
                    directions += 1
                    if not row["control"]:
                        continue
                    raw = scores[run][f"{batch}_{t}"]
                    own, common = parts(row["own"]), parts(row["common"])
                    for alone, full in zip(row["control"], row["full"], strict=True):
                        check(not parts(alone) & own and parts(full) == parts(alone) | common, run)
                        check(profile(run, parts(alone)) == profile(run, own - common), run)
                    whole = (
                        decrease(raw, row["own"]),
                        mean(decrease(raw, s) for s in row["full"]),
                    )
                    alone = (
                        decrease(raw, row["unique"]),
                        mean(decrease(raw, s) for s in row["control"]),
                    )
                    found[run, t, u] = (
                        Direction(run, t, u, whole[0] - whole[1], alone[0] - alone[1]),
                        len(row["control"]),
                    )

            def describe(chosen):
                if not chosen:
                    return {"n": 0, "runs": 0}
                out = summarize([d for d, _ in chosen], single=True)
                out["draws"] = sum(n for _, n in chosen)
                return out

            both = [v for (r, t, u), v in found.items() if (r, u, t) in found]
            report[label][mode] = {
                "directions": directions,
                "feasible": describe(list(found.values())),
                "reciprocal": describe(both),
            }
            if label == "four":
                earlier[mode] = found
            if label == "fresh":
                check(found.keys() == earlier[mode].keys(), "directions of the two prompt batches")
                report["fresh_minus_original"][mode] = summarize(
                    [
                        Direction(
                            *k,
                            new.whole - earlier[mode][k][0].whole,
                            new.unique - earlier[mode][k][0].unique,
                        )
                        for k, (new, _) in found.items()
                    ]
                )
    return report


def analyze():
    plan, scores, controls = (load(B / f"{n}.json") for n in ("selections", "scores", "controls"))
    return json.loads(
        json.dumps(
            {
                "initial": initial(plan, controls, scores),
                "sets": sets(plan, controls),
                "late": late(plan, scores),
                "composition": composition(plan, scores),
                "random": drawn(plan, controls, scores),
            }
        )
    )


def verify():
    report = analyze()
    check(report == json.loads(EVIDENCE.read_text(encoding="utf-8")), "selection controls drift")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit a regenerated report")
    if parser.parse_args().json:
        print(json.dumps(analyze(), indent=2, allow_nan=False))
        return
    report = verify()
    cell = report["composition"]["unique"]
    print(f"unique components, {cell['n']} pairs: own minus other {cell['difference']:+.4f}")
    for label in ("five", "four", "fresh"):
        random = report["random"][label]["both"]["feasible"]
        print(f"{label:<7} against random {random['unique']['estimate']:+.4f} ({random['n']} pairs)")


if __name__ == "__main__":
    main()
