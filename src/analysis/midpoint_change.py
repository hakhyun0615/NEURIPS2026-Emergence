"""Compare each task's rank change with other tasks' while its score crosses the midpoint.

For every trajectory we take the checkpoint interval in which the behavioral
score first reaches half its gain from baseline to peak. The change in effective
rank over that interval is a fraction of the curve's observed rank range, so a
negative value means that rank falls. In runs with all five tasks, the target's
own curve is compared with the other four rank curves over the same interval.

The same comparison is repeated for the intervals before and after that one, and
for ranks recomputed after scaling every column of the effect matrix to unit
norm. The report also holds a few descriptive facts about the primary
trajectories: Induction's leads by model size, the relation between drop time
and midpoint within tasks, the range of fixed steps that precede the same
midpoints, and the final scores below zero.

The only inputs are saved curves. Run without arguments to validate the bundled
summary, or use --json to emit a fresh one.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.analysis import prompt_batches
from src.analysis.events import event_pair
from src.analysis.saved_curves import RESULTS, join_curve, read_json

EVIDENCE = ROOT / "paper/source/evidence/midpoint_change.json"
HISTORY = ROOT / "results/coverage/curves.csv"
SPECTRA = ROOT / "results/diagnostics/spectra.csv"
TASKS = prompt_batches.TASKS
SEED, DRAWS = 20261223, 10_000
MEASURES = ("own", "others", "difference")
# Intervals relative to the one in which the score first reaches its midpoint.
LAGS = (-2, -1, 0, 1)
# Every primary trajectory has an effect matrix at each checkpoint through this step.
SCALED_LAST = 143000


def check(condition, message):
    if not condition:
        raise ValueError(message)


def midpoint_index(score):
    """First observation at or above half the gain from the three-point baseline to the peak."""
    score = np.asarray(score, dtype=float)
    start = score[:3].mean()
    gain = score.max() - start
    check(gain > 1e-9, "score never rises above its baseline")
    k = int(np.flatnonzero(score >= start + 0.5 * gain)[0])
    check(k > 0, "midpoint already met at the first observation")
    return k


def changes(rank):
    """Rank change over every checkpoint interval as a fraction of the observed range."""
    rank = np.asarray(rank, dtype=float)
    check(np.ptp(rank) > 1e-9, "constant rank curve")
    return np.diff(rank) / np.ptp(rank)


def records(curves, lag=0):
    """One record per trajectory. Runs with all five tasks also get the comparison.

    A lag of -1 moves from the interval of the behavioral midpoint to the one before it.
    Trajectories whose grid has no such interval are left out.
    """
    runs = defaultdict(dict)
    for (stratum, run, task), curve in curves.items():
        runs[stratum, run][task] = curve
    out = []
    for (stratum, run), group in sorted(runs.items()):
        steps = {tuple(c["steps"]) for c in group.values()}
        check(len(steps) == 1, f"grids differ within {run}")
        grid = list(steps.pop())
        delta = {task: changes(c["rank"]) for task, c in group.items()}
        for task in TASKS:
            if task not in group:
                continue
            score = np.asarray(group[task]["score"], dtype=float)
            j = midpoint_index(score) - 1 + lag
            if not 0 <= j < len(grid) - 1:
                continue
            own = float(delta[task][j])
            gain = float(score.max() - score[:3].mean())
            row = {
                "stratum": stratum,
                "run": run,
                "task": task,
                "interval": [grid[j], grid[j + 1]],
                "gain": gain,
                # Share of the score's rise that falls into this interval.
                "rise": float((score[j + 1] - score[j]) / gain),
                "own": own,
                "largest_drop": bool(delta[task][j] == delta[task].min()),
            }
            if set(group) == set(TASKS):
                rest = [float(delta[t][j]) for t in TASKS if t != task]
                row["others"] = float(np.mean(rest))
                row["difference"] = own - row["others"]
                row["falls_most"] = bool(own < min(rest))
            out.append(row)
    return out


def matrix(curves):
    """Mean rank change of every task over the interval of each target's midpoint, in complete runs.

    Rows are targets, whose score chooses the interval. Columns are the tasks whose rank changes.
    """
    runs = defaultdict(dict)
    for (stratum, run, task), curve in curves.items():
        runs[stratum, run][task] = curve
    cells = defaultdict(list)
    for group in runs.values():
        if set(group) != set(TASKS):
            continue
        delta = {task: changes(c["rank"]) for task, c in group.items()}
        for target in TASKS:
            j = midpoint_index(np.asarray(group[target]["score"], dtype=float)) - 1
            for task in TASKS:
                cells[target, task].append(float(delta[task][j]))
    return {
        target: {task: round(float(np.mean(cells[target, task])), 6) for task in TASKS}
        for target in TASKS
    }


def bootstrap(rows, fields):
    """Mean of each field. Intervals resample whole runs within each stratum."""
    values = np.array([[r[f] for f in fields] for r in rows], dtype=float)
    groups = defaultdict(list)
    for r, v in zip(rows, values):
        groups[r["stratum"], r["run"]].append(v)
    strata = defaultdict(list)
    for (stratum, _), items in sorted(groups.items()):
        strata[stratum].append([*np.sum(items, axis=0), len(items)])
    limits = None
    if min(map(len, strata.values())) >= 2:
        rng = np.random.default_rng(SEED)
        total = np.zeros((DRAWS, len(fields) + 1))
        for items in strata.values():
            index = rng.integers(len(items), size=(DRAWS, len(items)))
            total += np.asarray(items)[index].sum(axis=1)
        limits = np.quantile(total[:, :-1] / total[:, -1, None], [0.025, 0.975], axis=0)
    return {
        f: {
            "estimate": round(float(values[:, j].mean()), 6),
            "interval": None if limits is None else limits[:, j].round(6).tolist(),
        }
        for j, f in enumerate(fields)
    }, len(groups)


def summarize(rows, fields):
    check(rows, "empty group")
    report, runs = bootstrap(rows, fields)
    report.update(n=len(rows), runs=runs, falls=sum(r["own"] < 0 for r in rows))
    if "difference" in fields:
        report["falls_most"] = sum(r["falls_most"] for r in rows)
    else:
        report["largest_drop"] = sum(r["largest_drop"] for r in rows)
    return report


def grouped(rows, fields):
    out = {"all": summarize(rows, fields), "by_task": {}, "by_stratum": {}}
    for task in TASKS:
        out["by_task"][task] = summarize([r for r in rows if r["task"] == task], fields)
    for stratum in sorted({r["stratum"] for r in rows}):
        group = [r for r in rows if r["stratum"] == stratum]
        out["by_stratum"][stratum] = {
            "all": summarize(group, fields),
            **{t: summarize([r for r in group if r["task"] == t], fields) for t in TASKS},
        }
    return out


def panel(curves, detail=False):
    """The pooled contrast of a sample. With `detail`, also by task, size and neighboring interval."""
    rows = records(curves)
    paired = [r for r in rows if "difference" in r]
    if not detail:
        return {"paired": {"all": summarize(paired, MEASURES)}}
    report = {
        "own": grouped(rows, ("own",)),
        "complete_runs": len({(r["stratum"], r["run"]) for r in paired}),
        "paired": grouped(paired, MEASURES),
        "lags": {},
    }
    fields = (*MEASURES, "rise")
    for lag in LAGS:
        shifted = [r for r in records(curves, lag) if "difference" in r]
        groups = {"all": shifted, **{t: [r for r in shifted if r["task"] == t] for t in TASKS}}
        # A short grid may hold no interval at this distance from the midpoint.
        report["lags"][str(lag)] = {
            name: summarize(rows, fields) if rows else None for name, rows in groups.items()
        }
    return report


def primary_curves():
    """The 140 complete trajectories on the 34-checkpoint grid."""
    cohort = [t for t in read_json(RESULTS)["trajectories"] if t["complete"]]
    curves = {}
    for t in cohort:
        curve = join_curve(t)
        rank, score = zip(*curve.values())
        _, midpoint = event_pair(curve, "default")
        steps = list(curve)
        k = midpoint_index(score)
        check(steps[k - 1] < midpoint <= steps[k], f"midpoint interval of {t['id']}")
        curves[t["model"], t["run"], t["task"]] = {
            "steps": steps,
            "rank": rank,
            "score": score,
        }
    check(len(curves) == 140, "primary cohort")
    return curves


def common_curves():
    """All 30 runs on the 33 checkpoints with weights for every run."""
    table = defaultdict(dict)
    with HISTORY.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["step"]) != 40000:
                table[row["id"]][int(row["step"])] = (
                    float(row["erank"]),
                    float(row["performance"]),
                )
    curves = {}
    for key, curve in table.items():
        model, task, seed = key.split("/")
        steps = sorted(curve)
        check(steps == [s for s in prompt_batches.PY_STEPS if s != 40000], f"common grid of {key}")
        curves[model, f"{model}/{seed}", task] = {
            "steps": steps,
            "rank": [curve[s][0] for s in steps],
            "score": [curve[s][1] for s in steps],
        }
    check(len(curves) == 150, "common cohort")
    return curves


def replication_curves(batch):
    """Curves of the three runs of seed 1234, measured again on one prompt batch."""
    data = prompt_batches.read()
    steps = prompt_batches.PY_STEPS
    curves = {}
    for run in prompt_batches.RUNS:
        for task in TASKS:
            values = [data[run, task, batch, s] for s in steps]
            # One Pythia run per size leaves a single run in each stratum.
            curves[run, run, task] = {
                "steps": list(steps),
                "rank": [v["rank"] for v in values],
                "score": [v["score"] for v in values],
            }
    return curves


def rank_tolerance(step):
    """Largest accepted difference between a recomputed rank and the saved curve."""
    return 0.001 if step < 10000 else 0.01


def scaled_panel(curves):
    """Repeat the comparison with ranks from unit-norm columns.

    Both versions use the matrices recorded for the scale diagnostics, the same
    targets and the range of each rank curve over all checkpoints.
    """
    spectra = defaultdict(dict)
    with SPECTRA.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["step"]) <= SCALED_LAST:
                spectra[row["id"]][int(row["step"])] = (
                    float(row["raw_rank"]),
                    float(row["unit_rank"]),
                )
    runs = defaultdict(dict)
    for (stratum, run, task), curve in curves.items():
        runs[stratum, run][task] = curve
    rows = {kind: {lag: [] for lag in LAGS} for kind in ("raw", "unit")}
    for (stratum, run), group in sorted(runs.items()):
        if set(group) != set(TASKS):
            continue
        ranks = {}
        for task, curve in group.items():
            saved = spectra[f"{stratum}/{task}/{run.split('/')[1]}"]
            steps = [s for s in curve["steps"] if s <= SCALED_LAST]
            check(sorted(saved) == steps, f"scaled matrices of {run}/{task}")
            recorded = dict(zip(curve["steps"], curve["rank"]))
            # The matrices of the late checkpoints that were measured later differ slightly more.
            check(
                all(abs(saved[s][0] - recorded[s]) < rank_tolerance(s) for s in steps),
                f"recorded rank of {run}/{task}",
            )
            ranks[task] = {
                kind: changes([saved[s][i] for s in steps]) for i, kind in enumerate(("raw", "unit"))
            }
        for task in TASKS:
            k = midpoint_index(group[task]["score"])
            for lag in LAGS:
                j = k - 1 + lag
                if not 0 <= j < len(steps) - 1:
                    continue
                for kind in ("raw", "unit"):
                    own = float(ranks[task][kind][j])
                    rest = [float(ranks[t][kind][j]) for t in TASKS if t != task]
                    rows[kind][lag].append(
                        {
                            "stratum": stratum,
                            "run": run,
                            "task": task,
                            "own": own,
                            "others": float(np.mean(rest)),
                            "difference": own - float(np.mean(rest)),
                            "falls_most": bool(own < min(rest)),
                            "largest_drop": False,
                        }
                    )
    report = {"last_step": SCALED_LAST}
    for kind, by_lag in rows.items():
        report[kind] = {}
        for lag, group in by_lag.items():
            report[kind][str(lag)] = {
                "all": summarize(group, MEASURES),
                **{
                    task: summarize([r for r in group if r["task"] == task], MEASURES)
                    for task in TASKS
                },
            }
    return report


def average_ranks(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and values[order[end + 1]] == values[order[start]]:
            end += 1
        ranks[order[start : end + 1]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def spearman(x, y):
    """Rank correlation with average ranks for ties. None when one side is constant."""
    a, b = average_ranks(x), average_ranks(y)
    if a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 6)


def first_trough(rank, drop=0.1):
    """Index of the first checkpoint at the bottom of the early fall of a rank curve.

    From the fifth checkpoint on, it is the first one that lies at least `drop` below
    the mean of the first three and is not above the next one. None without such a point.
    """
    start = float(np.mean(rank[:3]))
    for k in range(4, len(rank) - 1):
        if rank[k] <= (1 - drop) * start and rank[k] <= rank[k + 1]:
            return k
    return None


def early_spectra(ids):
    """Rank, leading share, its loading on early MLPs and the unit-norm rank through step 512."""
    spectra = defaultdict(dict)
    with SPECTRA.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["step"]) <= 512:
                spectra[row["id"]][int(row["step"])] = (
                    float(row["raw_rank"]),
                    float(row["raw_top_energy"]),
                    float(row["raw_early_mlp"]),
                    float(row["unit_rank"]),
                )
    check(all(len(spectra[i]) == 11 for i in ids), "matrices through step 512")
    return spectra


def leading_direction(ids, sizes, spectra):
    """Growth of the largest singular direction of the effect matrix through step 512."""

    def median(values):
        return round(float(np.median(list(values))), 6)

    correlation = []
    for i in ids:
        rank, share, _, _ = zip(*(spectra[i][s] for s in sorted(spectra[i])))
        correlation.append(float(np.corrcoef(rank, share)[0, 1]))
    return {
        "share": {str(s): median(spectra[i][s][1] for i in ids) for s in (0, 16, 64)},
        "share_by_size": {
            size: {str(s): median(spectra[i][s][1] for i in ids if sizes[i] == size) for s in (0, 64)}
            for size in sorted(set(sizes.values()), key=lambda name: int(name.split("-")[1][:-1]))
        },
        "rises": sum(spectra[i][64][1] > spectra[i][0][1] for i in ids),
        "rank_correlation": {
            "median": median(correlation),
            "below_minus_0.9": sum(c < -0.9 for c in correlation),
        },
    }


def primary_facts():
    """Descriptive facts about the 140 primary trajectories that the text cites."""
    cohort = [t for t in read_json(RESULTS)["trajectories"] if t["complete"]]
    spectra = early_spectra([t["id"] for t in cohort])
    rows = []
    for t in cohort:
        curve = join_curve(t)
        steps = list(curve)
        rank, score = (np.array(v, dtype=float) for v in zip(*curve.values()))
        _, midpoint = event_pair(curve, "default")
        drop = next(s for s, r in zip(steps[4:], rank[4:]) if r <= 0.9 * rank[:3].mean())
        trough = first_trough(rank)
        check(trough is not None, f"early trough of {t['id']}")
        check(drop <= 128, f"drop of {t['id']} by step 128")
        rows.append(
            {
                "id": t["id"],
                "task": t["task"],
                "size": t["model"],
                "trough": steps[trough],
                "trough_is_minimum": trough == int(np.argmin(rank)),
                "midpoint": midpoint,
                "drop": drop,
                "final": float(score[-1]),
            }
        )
    check(sum(r["drop"] < r["midpoint"] for r in rows) == 137, "drops before the midpoint")
    return {
        "trough": {
            "steps": {str(s): n for s, n in sorted(Counter(r["trough"] for r in rows).items())},
            "is_minimum": sum(r["trough_is_minimum"] for r in rows),
            "by_task": {
                task: {
                    "n": sum(r["task"] == task for r in rows),
                    "first": min(r["trough"] for r in rows if r["task"] == task),
                    "last": max(r["trough"] for r in rows if r["task"] == task),
                }
                for task in TASKS
            },
        },
        "leading": leading_direction(
            [r["id"] for r in rows], {r["id"]: r["size"] for r in rows}, spectra
        ),
        "negative_final": {"n": sum(r["final"] < 0 for r in rows)},
    }


def analyze():
    primary = primary_curves()
    report = {
        "primary": {**panel(primary, detail=True), "matrix": matrix(primary)},
        "common": panel(common_curves()),
        "scaled": scaled_panel(primary),
        "facts": primary_facts(),
    }
    for batch in prompt_batches.BATCHES:
        report[batch] = panel(replication_curves(batch))
    return json.loads(json.dumps(report))


def verify():
    report = analyze()
    check(report == json.loads(EVIDENCE.read_text(encoding="utf-8")), "midpoint_change summary drift")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit a regenerated report")
    args = parser.parse_args()
    if args.json:
        print(json.dumps(analyze(), indent=2, allow_nan=False))
        return
    report = verify()
    print("Rank change in the interval of the behavioral midpoint, as a fraction of the rank range")
    print("Panel     Task         Targets   Own      Others   Difference   Own falls most")
    for name in ("primary", "common", *prompt_batches.BATCHES):
        paired = report[name]["paired"]
        for task, row in [("all", paired["all"]), *paired.get("by_task", {}).items()]:
            own, others, diff = (row[m]["estimate"] for m in MEASURES)
            print(
                f"{name:<9} {task:<12} {row['n']:>5}   {own:+.3f}   {others:+.3f}   {diff:+.3f}"
                f"        {row['falls_most']:>3}"
            )


if __name__ == "__main__":
    main()
