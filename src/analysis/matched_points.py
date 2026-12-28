"""Compare matching points of the two curves: start with start, middle with middle, end with end.

Each curve gets three points. The start is the first crossing of a tenth of the change from
the initial mean (the mean of the first three observations) to the extreme, a fall for the
rank and a rise for the score. The middle is the first crossing of half of that change, which
is Half for the rank and the behavioral midpoint for the score. The end is the extreme
itself, the checkpoint with the lowest rank (Bottom) and the checkpoint with the highest
score (Top). Start and middle are interpolated in log step. The end is a checkpoint.

For each point the report counts the trajectories in which the rank comes first, the order
that the checkpoints resolve without interpolation, and the same count after every other
task's rank curve of the run takes the place of the task's own. The sensitivity section
repeats the counts under other thresholds, grids, baselines, interpolations and column
scales. The spread section compares, within each complete run, how far apart the five
tasks lie at each point: the latest time over the earliest, for the ranks and for the scores. The
first entry into the last tenth of the range is one of the alternatives for the end.

Run without arguments to check the bundled summary, or with `--json` to print a new one.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.analysis import midpoint_change, column_groups, rank_diagnostics, prompt_batches, spectral_summaries

EVIDENCE = ROOT / "paper/source/evidence/matched_points.json"
TASKS = prompt_batches.TASKS
POINTS = ("start", "middle", "end")
SEED, DRAWS = 20261223, 10_000
# The grid of 25 checkpoints omits steps 1,000 through 9,000.
OMITTED = range(1000, 10000, 1000)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def crossing(steps, values, level, sign, scale="log"):
    """Time of the first value at or beyond the level, and the index of its observation."""
    for i, value in enumerate(values):
        if sign * (value - level) >= 0:
            if i == 0:
                return 0.0, 0
            share = (level - values[i - 1]) / (value - values[i - 1])
            a, b = steps[i - 1], steps[i]
            if scale == "observed":
                return float(b), i
            if a == 0 or scale == "step":
                return a + share * (b - a), i
            return math.exp(math.log(a) + share * (math.log(b) - math.log(a))), i
    raise ValueError("the curve never reaches the level")


def points(steps, values, sign, start=0.1, middle=0.5, band=0.0, baseline=3, scale="log"):
    """Start, middle and end of a curve; sign is -1 for the fall of the rank and 1 for a rise.

    With band 0 the end is the first checkpoint at the extreme. A positive band moves it to
    the first entry into that fraction of the observed range next to the extreme.
    """
    base = sum(values[:baseline]) / baseline
    low, high = min(values), max(values)
    extreme = high if sign > 0 else low
    check(sign * (extreme - base) > 1e-9, "the curve never leaves its baseline")
    found = [
        crossing(steps, values, base + part * (extreme - base), sign, scale)
        for part in (start, middle)
    ]
    if band:
        found.append(crossing(steps, values, extreme - sign * band * (high - low), sign, scale))
    else:
        k = values.index(extreme)
        found.append((float(steps[k]), k))
    return dict(zip(POINTS, found))


def events(curves, **options):
    return {
        key: {
            "rank": points(c["steps"], list(c["rank"]), -1, **options),
            "score": points(c["steps"], list(c["score"]), 1, **options),
        }
        for key, c in curves.items()
    }


def compare(rows, point):
    pairs = [(r["rank"][point], r["score"][point]) for r in rows]
    return {
        "n": len(pairs),
        "first": sum(a[0] < b[0] for a, b in pairs),
        "before": sum(a[1] < b[1] for a, b in pairs),
        "same": sum(a[1] == b[1] for a, b in pairs),
        "after": sum(a[1] > b[1] for a, b in pairs),
        "rank_median": median(a[0] for a, _ in pairs),
        "score_median": median(b[0] for _, b in pairs),
    }


def complete_runs(found):
    runs = defaultdict(dict)
    for (_, run, task), value in found.items():
        runs[run][task] = value
    return [r for r in runs.values() if len(r) == len(TASKS)]


def factor(times):
    """Latest time over the earliest. A time before step one counts as step one."""
    floored = [max(float(t), 1.0) for t in times]
    return max(floored) / min(floored)


def spread(curves, **options):
    """How far apart the five tasks of a complete run lie at each point of the two curves.

    The spread of a run at a point is the latest time among its five tasks over the
    earliest, once for the ranks and once for the scores. The report gives the median of
    both spreads, the runs in which the ranks lie closer together, the geometric mean of
    the ratio of the score's spread to the rank's with an interval that resamples runs
    within model size, and the median number of distinct checkpoints at which the five
    curves first meet the condition.
    """
    runs = defaultdict(dict)
    for (size, run, task), value in events(curves, **options).items():
        runs[size, run][task] = value
    complete = {k: v for k, v in sorted(runs.items()) if len(v) == len(TASKS)}
    report = {"runs": len(complete)}
    for p in POINTS:
        rows = [
            {
                "size": size,
                **{
                    kind: factor([tasks[t][kind][p][0] for t in TASKS])
                    for kind in ("rank", "score")
                },
                **{
                    kind + "_checkpoints": len({tasks[t][kind][p][1] for t in TASKS})
                    for kind in ("rank", "score")
                },
            }
            for (size, _), tasks in complete.items()
        ]
        rng = np.random.default_rng(SEED)
        total = np.zeros(DRAWS)
        for size in sorted({r["size"] for r in rows}):
            gaps = np.asarray([math.log2(r["score"] / r["rank"]) for r in rows if r["size"] == size])
            total += gaps[rng.integers(len(gaps), size=(DRAWS, len(gaps)))].sum(axis=1)
        limits = np.quantile(total / len(rows), [0.025, 0.975])

        def cell(group):
            return {
                "runs": len(group),
                "rank": round(median(r["rank"] for r in group), 6),
                "score": round(median(r["score"] for r in group), 6),
                "closer": sum(r["rank"] < r["score"] for r in group),
            }

        report[p] = {
            **cell(rows),
            "ratio": round(2 ** float(np.mean([math.log2(r["score"] / r["rank"]) for r in rows])), 6),
            "interval": [round(2 ** float(x), 6) for x in limits],
            "rank_checkpoints": median(r["rank_checkpoints"] for r in rows),
            "score_checkpoints": median(r["score_checkpoints"] for r in rows),
            "by_size": {
                size: cell([r for r in rows if r["size"] == size])
                for size in sorted({r["size"] for r in rows})
            },
        }
    return report


def lead(run, source, target, point):
    return run[source]["rank"][point][0] < run[target]["score"][point][0]


def reassigned(runs, point):
    """Fewest and most leads over all ways to give every task another task's rank curve."""
    orders = [o for o in permutations(TASKS) if all(a != b for a, b in zip(o, TASKS))]
    counts = [[sum(lead(r, u, t, point) for u, t in zip(o, TASKS)) for o in orders] for r in runs]
    return [sum(map(min, counts)), sum(map(max, counts))]


def panel(curves):
    found = events(curves)
    complete = complete_runs(found)
    report = {
        "n": len(found),
        "complete": len(complete),
        "all_three": sum(
            all(v["rank"][p][0] < v["score"][p][0] for p in POINTS) for v in found.values()
        ),
        "points": {},
    }
    for p in POINTS:
        rank_times = [v["rank"][p][0] for v in found.values()]
        report["points"][p] = {
            "all": compare(list(found.values()), p),
            "by_task": {
                t: compare([v for k, v in found.items() if k[2] == t], p) for t in TASKS
            },
            "rank_range": [min(rank_times), max(rank_times)],
            "score_first": min(v["score"][p][0] for v in found.values()),
            "own": sum(lead(r, t, t, p) for r in complete for t in TASKS),
            "own_n": len(complete) * len(TASKS),
            "other": sum(lead(r, u, t, p) for r in complete for t in TASKS for u in TASKS if u != t),
            "other_n": len(complete) * len(TASKS) * (len(TASKS) - 1),
            "reassigned": reassigned(complete, p) if complete else None,
        }
    return report


def leads(curves, **options):
    """Counts of rank first at each point, and of the cases that share an observation."""
    rows = list(events(curves, **options).values())
    cells = {p: compare(rows, p) for p in POINTS}
    return {
        "n": len(rows),
        **{p: cells[p]["first"] for p in POINTS},
        "same": {p: cells[p]["same"] for p in POINTS},
    }


def without(curves, omitted):
    out = {}
    for key, c in curves.items():
        keep = [i for i, s in enumerate(c["steps"]) if s not in omitted]
        out[key] = {k: [v[i] for i in keep] for k, v in c.items() if k in ("steps", "rank", "score")}
    return out


def shares(curves):
    """Percentage of trajectories in which the rank comes first, resampling runs."""
    found = events(curves)
    by_run = defaultdict(list)
    for (size, run, _), v in found.items():
        by_run[size, run].append([v["rank"][p][0] < v["score"][p][0] for p in POINTS])
    strata = defaultdict(list)
    for (size, _), values in sorted(by_run.items()):
        strata[size].append([*np.sum(values, axis=0), len(values)])
    rng = np.random.default_rng(SEED)
    sample = np.zeros((DRAWS, 4))
    for items in strata.values():
        index = rng.integers(len(items), size=(DRAWS, len(items)))
        sample += np.asarray(items)[index].sum(axis=1)
    limits = np.quantile(sample[:, :3] / sample[:, 3, None], [0.025, 0.975], axis=0)
    report = {"intervals": {p: limits[:, i].round(6).tolist() for i, p in enumerate(POINTS)}}
    report["by_size"] = {
        size: {"n": sum(g[3] for g in items), **{p: int(sum(g[i] for g in items)) for i, p in enumerate(POINTS)}}
        for size, items in strata.items()
    }
    return json.loads(json.dumps(report, default=int))


def scaled(curves):
    """The same trajectories with raw, unit-norm and floored columns, where all matrices exist."""
    saved, _ = rank_diagnostics.load_curves()
    data = rank_diagnostics.read_csv(rank_diagnostics.SAVED / "spectra.csv", saved)
    keys = {f"{size}/{task}/{run.split('/')[-1]}": (size, run, task) for size, run, task in curves}
    check(keys.keys() == data.keys(), "trajectories of the scale diagnostics")
    out = {}
    for method in rank_diagnostics.METHODS:
        rows = {}
        for ident, series in data.items():
            if sorted(series) != rank_diagnostics.STEPS:
                continue
            curve = curves[keys[ident]]
            rows[keys[ident]] = {
                "steps": curve["steps"],
                "rank": [series[s][method + "_rank"] for s in curve["steps"]],
                "score": curve["score"],
            }
        out[method] = {
            **leads(rows),
            "by_task": {
                t: leads({k: v for k, v in rows.items() if k[2] == t})
                for t in TASKS
                if any(k[2] == t for k in rows)
            },
        }
    return out


def grouped(curves):
    """The rank of the whole matrix replaced by the rank of one group of its columns."""
    data = column_groups.read_csv(column_groups.SAVED)
    keys = {f"{size}/{task}/{run.split('/')[-1]}": (size, run, task) for size, run, task in curves}
    check(keys.keys() == data.keys(), "trajectories of the column groups")
    out = {}
    for group in column_groups.GROUPS:
        rows = {}
        for ident, series in data.items():
            curve = curves[keys[ident]]
            check(sorted(series) == list(curve["steps"]), f"group ranks of {ident}")
            rows[keys[ident]] = {
                "steps": curve["steps"],
                "rank": [series[s][group + "_rank"] for s in curve["steps"]],
                "score": curve["score"],
            }
        out[group] = {
            **leads(rows),
            "by_task": {t: leads({k: v for k, v in rows.items() if k[2] == t}) for t in TASKS},
        }
    return out


def other_summaries(curves):
    """The rank curve replaced by the participation ratio or by the rank that holds 90%."""
    saved, _ = rank_diagnostics.load_curves()
    data = spectral_summaries.load(saved)
    out = {}
    for i, name in enumerate(("participation", "variance_90")):
        rows = {}
        for (size, run, task), c in curves.items():
            series = data[f"{size}/{task}/{run.split('/')[-1]}"]
            rows[size, run, task] = {**c, "rank": [series[s][i] for s in c["steps"]]}
        out[name] = leads(rows)
    return out


def sensitivity(curves):
    steps = next(iter(curves.values()))["steps"]
    one_out = [leads(without(curves, {s})) for s in steps[1:-1]]
    return {
        "default": leads(curves),
        "observed": leads(curves, scale="observed"),
        "linear_step": leads(curves, scale="step"),
        "baseline_1": leads(curves, baseline=1),
        "baseline_5": leads(curves, baseline=5),
        "start": {str(x): leads(curves, start=x)["start"] for x in (0.05, 0.1, 0.2)},
        "middle": {str(x): leads(curves, middle=x)["middle"] for x in (0.4, 0.5, 0.6)},
        "end": {str(x): leads(curves, band=x)["end"] for x in (0.0, 0.05, 0.1, 0.2)},
        "grid_25": leads(without(curves, set(OMITTED))),
        "one_out": {p: [min(r[p] for r in one_out), max(r[p] for r in one_out)] for p in POINTS},
        "summaries": other_summaries(curves),
        "scaled": scaled(curves),
        "groups": grouped(curves),
    }


def bottom(curves):
    """Where the lowest rank and the highest score lie, and Bottom against the midpoint."""
    found = events(curves)
    counts = {
        kind: {
            t: {
                str(int(s)): n
                for s, n in sorted(
                    Counter(v[kind]["end"][0] for k, v in found.items() if k[2] == t).items()
                )
            }
            for t in TASKS
        }
        for kind in ("rank", "score")
    }

    def before(rows):
        return {
            "n": len(rows),
            "before": sum(v["rank"]["end"][0] < v["score"]["middle"][0] for v in rows),
            # The score passes its midpoint in the interval that ends at the Bottom checkpoint.
            "same": sum(v["rank"]["end"][1] == v["score"]["middle"][1] for v in rows),
        }

    def later(rows):
        """Share of the rise of the score, from its baseline to Top, that comes after Bottom."""
        shares = []
        for key in rows:
            score = list(curves[key]["score"])
            start = sum(score[:3]) / 3
            k = found[key]["rank"]["end"][1]
            shares.append((max(score) - score[k]) / (max(score) - start))
        return {
            "n": len(shares),
            "median": round(median(shares), 6),
            "most": sum(s >= 0.9 for s in shares),
            "half": sum(s >= 0.5 for s in shares),
        }

    return {
        "steps": counts,
        "rise_after": {
            "all": later(list(found)),
            "by_task": {t: later([k for k in found if k[2] == t]) for t in TASKS},
        },
        "midpoint": {
            "all": before(list(found.values())),
            "by_task": {t: before([v for k, v in found.items() if k[2] == t]) for t in TASKS},
        },
    }


def prompt_changes(first, second):
    """How far a second prompt batch moves the points of the same trajectories."""
    a, b = events(first), events(second)
    check(a.keys() == b.keys(), "trajectories of the prompt batches")

    def order(v, p):
        return v["rank"][p][0] < v["score"][p][0]

    return {
        "n": len(a),
        "bottom": sum(a[k]["rank"]["end"][1] != b[k]["rank"]["end"][1] for k in a),
        "top": sum(a[k]["score"]["end"][1] != b[k]["score"]["end"][1] for k in a),
        "order": {p: sum(order(a[k], p) != order(b[k], p) for k in a) for p in POINTS},
    }


def implementations(primary, batch):
    """The trajectories of seed 1234, measured with both implementations on the first batch."""
    shared = {}
    for (_, size, task), c in batch.items():
        key = (f"pythia-{size}", f"pythia-{size}/seed1234", task)
        if key in primary:
            shared[key] = c
    check(len(shared) == 14, "trajectories measured with both implementations")
    return prompt_changes({k: primary[k] for k in shared}, shared)


def analyze():
    primary = midpoint_change.primary_curves()
    batches = {name: midpoint_change.replication_curves(name) for name in prompt_batches.BATCHES}
    report = {
        "primary": panel(primary),
        "common": panel(midpoint_change.common_curves()),
        **{name: panel(curves) for name, curves in batches.items()},
    }
    report["primary"].update(shares(primary))
    return json.loads(
        json.dumps(
            {
                "panels": report,
                "sensitivity": sensitivity(primary),
                "bottom": bottom(primary),
                "implementations": implementations(primary, batches["py0"]),
                "prompts": {k: prompt_changes(batches["py0"], batches[k]) for k in ("py3", "py4")},
                "spread": {
                    "primary": spread(primary),
                    "observed": spread(primary, scale="observed"),
                    "start": {str(x): spread(primary, start=x)["start"] for x in (0.05, 0.2)},
                    "common": spread(midpoint_change.common_curves()),
                },
            }
        )
    )


def verify():
    report = analyze()
    saved = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    check(report == saved, "matched points summary drift")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit a regenerated report")
    args = parser.parse_args()
    if args.json:
        print(json.dumps(analyze(), indent=2, allow_nan=False))
        return
    report = verify()
    print("Rank first at the matching points of the two curves")
    print("Panel       N   Start  Middle  End   Same observation   Other tasks' rank curves")
    for name, r in report["panels"].items():
        cells = [r["points"][p] for p in POINTS]
        print(
            f"{name:<9} {r['n']:>3}   " + "   ".join(f"{c['all']['first']:>3}" for c in cells)
            + "    " + "/".join(str(c["all"]["same"]) for c in cells)
            + "        " + ", ".join(f"{c['other']}/{c['other_n']}" for c in cells)
        )
    wide = report["spread"]["primary"]
    print(f"\nLatest over earliest time among the five tasks of a run, median over {wide['runs']} complete runs")
    print("Point     Rank   Score   Ranks closer   Score spread over rank spread")
    for p in POINTS:
        c = wide[p]
        print(
            f"{p:<8} {c['rank']:>5.1f}  {c['score']:>6.1f}   {c['closer']:>2} of {c['runs']}       "
            f"{c['ratio']:.1f} ({c['interval'][0]:.1f} to {c['interval'][1]:.1f})"
        )


if __name__ == "__main__":
    main()
