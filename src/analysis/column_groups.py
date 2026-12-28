"""Effective rank and effect share of groups of columns in the saved effect matrices.

The rank of the whole matrix falls early because a few early MLP columns dominate it.
This analysis asks what the other columns show. For every saved matrix it computes the
rank of the attention-head columns alone, of the MLP columns alone and of the matrix
without the MLPs of the first third of the layers, and the share of the squared effects
that the head columns and the early MLP columns hold.

Three omissions serve as comparisons for the curves over training. Each leaves out as many
columns as the early MLPs. Two leave out the MLPs of the middle third and of the last third
of the layers. The third leaves out attention heads, one in each layer of a third of the
layers, with the fixed permutations of `layer_omissions`. Every head of the model is left out
once, and the rank is the mean over these omissions.

The summary uses all 34 checkpoints of the 140 primary trajectories. The lowest value of
a rank is compared with the first checkpoint at which the score has reached its
behavioral midpoint.

Run without arguments to check the bundled summary. `--raw DIR` recomputes the table of
group ranks from the archived matrices, and `--json` prints a regenerated summary.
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

from src.analysis import midpoint_change, layer_omissions, rank_diagnostics
from src.analysis.step_zero_sets import SHAPES, TASKS

SAVED = ROOT / "results/diagnostics/groups.csv"
EVIDENCE = ROOT / "paper/source/evidence/column_groups.json"
LAST = 143000
GROUPS = ("heads", "mlps", "no_early_mlps")
# Omissions that should leave the early fall in place. They enter only the curves.
CONTROLS = ("no_late_mlps", "no_early_heads", "no_late_heads", "no_middle_mlps", "no_middle_heads")
# The head omissions of the three thirds of the layers, which the curves average.
HEAD_THIRDS = ("no_early_heads", "no_middle_heads", "no_late_heads")
# The four curves with one group of columns left out, in the order of the groups of the shares.
OMITTED = ("no_early_mlps", "no_middle_mlps", "no_late_mlps", "no_matched_heads")
FIELDS = [
    "id",
    "step",
    *(g + "_rank" for g in GROUPS),
    "head_share",
    "early_mlp_share",
    *(g + "_rank" for g in CONTROLS[:2]),
    "late_mlp_share",
    *(g + "_rank" for g in CONTROLS[2:]),
]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def columns(model):
    """Column indices of each group. Heads come first, layer by layer, then one MLP per layer."""
    layers, heads = SHAPES[model]
    mlps = np.arange(layers * heads, layers * (heads + 1))
    early = mlps[: layers // 3]
    return {
        "heads": np.arange(layers * heads),
        "mlps": mlps,
        "no_early_mlps": np.setdiff1d(np.arange(layers * (heads + 1)), early),
        "early_mlps": early,
    }


def controls(ident):
    """Columns of the comparison omissions of a trajectory, by the name of their rank.

    `no_late_mlps` and `no_middle_mlps` hold the MLPs of the last and of the middle third of
    the layers. Each of the three head entries holds, for every position of the fixed
    permutation of the run, one head in each layer of one third.
    """
    layers = SHAPES[ident.split("/")[0]][0]
    third = layers // 3
    check(layers == 3 * third, "the layers divide into three thirds")
    middle = slice(third, layers - third)
    found = {"no_early_heads": [], "no_middle_heads": [], "no_late_heads": []}
    for side, position, ids in layer_omissions.omissions(ident):
        ids = np.asarray(ids)
        if position == "mlps":
            if side == "late":
                found["no_late_mlps"] = ids
            elif side == "all":
                found["no_middle_mlps"] = ids[middle]
        elif side == "all":
            # One head in every layer. The middle third is the part that no other side holds.
            found["no_middle_heads"].append(ids[middle])
        else:
            found[f"no_{side}_heads"].append(ids)
    return found


def without(p, ids):
    return rank_diagnostics.rank(np.linalg.svd(np.delete(p, ids, axis=1), compute_uv=False))


def measure(matrix, ident):
    """Group ranks and shares of one matrix of the trajectory `ident`."""
    group = columns(ident.split("/")[0])
    p = np.asarray(matrix, dtype=np.float64)
    check(p.shape == (100, sum(len(group[g]) for g in ("heads", "mlps"))), "matrix shape")
    energy = (p**2).sum(axis=0)
    values = {
        g + "_rank": rank_diagnostics.rank(np.linalg.svd(p[:, group[g]], compute_uv=False))
        for g in GROUPS
    }
    values["head_share"] = float(energy[group["heads"]].sum() / energy.sum())
    values["early_mlp_share"] = float(energy[group["early_mlps"]].sum() / energy.sum())
    left_out = controls(ident)
    late = left_out["no_late_mlps"]
    for name in CONTROLS:
        sets = left_out[name] if name in HEAD_THIRDS else [left_out[name]]
        check(all(len(ids) == len(group["early_mlps"]) for ids in sets), f"columns of {name}")
        values[name + "_rank"] = float(np.mean([without(p, ids) for ids in sets]))
    values["late_mlp_share"] = float(energy[late].sum() / energy.sum())
    return values


def compute(raw, curves):
    """One row per saved matrix, in the order of the scale diagnostics."""
    for ident, curve in curves.items():
        for step in curve:
            for source in rank_diagnostics.sources(step):
                path = raw / source / f"{ident}/step{step}_P.npy"
                if path.is_file():
                    values = measure(np.load(path, allow_pickle=False), ident)
                    yield {"id": ident, "step": step, **{k: round(v, 9) for k, v in values.items()}}
                    break


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    rows = defaultdict(dict)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows[row["id"]][int(row["step"])] = {k: float(v) for k, v in row.items() if k not in ("id", "step")}
    return rows


def lowest(rank):
    """Index of the lowest value of a rank on its grid."""
    return int(np.argmin(np.asarray(rank, dtype=float)))


def first_drop(rank):
    """Index of the first value, from the fifth on, at least 10% below the initial mean."""
    rank = np.asarray(rank, dtype=float)
    hits = np.flatnonzero(rank[4:] <= 0.9 * rank[:3].mean())
    return int(hits[0]) + 4 if hits.size else None


def order(pairs):
    """How often the first index comes before, with and after the second."""
    return {
        "before": sum(a < b for a, b in pairs),
        "same": sum(a == b for a, b in pairs),
        "after": sum(a > b for a, b in pairs),
    }


def median(values):
    return round(float(np.median(list(values))), 6)


def analyze():
    curves, _ = rank_diagnostics.load_curves()
    saved = read_csv(SAVED)
    check(saved.keys() == curves.keys(), "trajectories of the group ranks")
    grid = [s for s in rank_diagnostics.STEPS if s <= LAST]
    early = [s for s in grid if s <= 512]
    rows = []
    for ident, curve in curves.items():
        check(all(s in saved[ident] for s in grid), f"matrices of {ident} through step {LAST}")
        model, task, seed = ident.split("/")
        score = [v[1] for v in curve.values()]
        mid = midpoint_change.midpoint_index(score)
        series = {"all": [curve[s][0] for s in grid]}
        series.update({g: [saved[ident][s][g + "_rank"] for s in grid] for g in GROUPS})
        rows.append(
            {
                "id": ident,
                "task": task,
                "run": (model, seed),
                # Position of the midpoint on the grid. None when the score reaches it later.
                "mid": mid if rank_diagnostics.STEPS[mid] <= LAST else None,
                "bottom": {g: lowest(r) for g, r in series.items()},
                "drop": {g: first_drop(r[: len(early)]) for g, r in series.items()},
                "share": {s: saved[ident][s]["head_share"] for s in grid},
                "early": {s: saved[ident][s]["early_mlp_share"] for s in grid},
            }
        )
    known = [r for r in rows if r["mid"] is not None]
    runs = defaultdict(dict)
    for r in rows:
        runs[r["run"]][r["task"]] = r
    complete = [g for g in runs.values() if set(g) == set(TASKS) and all(r["mid"] is not None for r in g.values())]
    report = {
        "last_step": LAST,
        "checkpoints": len(grid),
        "n": len(rows),
        "with_midpoint": {"n": len(known), **{t: sum(r["task"] == t for r in known) for t in TASKS}},
        "shares": {
            name: {
                key: {str(s): median(r[field][s] for r in rows if key in ("all", r["task"])) for s in (0, 64, 256, 512, 1000, 2000, 9000)}
                for key in ("all", *TASKS)
            }
            for name, field in (("heads", "share"), ("early_mlps", "early"))
        },
        "drops_by_512": {
            g: {"n": sum(r["drop"][g] is not None for r in rows), **{t: sum(r["drop"][g] is not None for r in rows if r["task"] == t) for t in TASKS}}
            for g in ("all", *GROUPS)
        },
        "bottom": {},
    }
    for g in ("all", *GROUPS):
        pairs = [(r["bottom"][g], r["mid"]) for r in known]
        report["bottom"][g] = {
            "steps": {str(grid[k]): n for k, n in sorted(Counter(r["bottom"][g] for r in rows).items())},
            **order(pairs),
            "by_task": {t: order([(r["bottom"][g], r["mid"]) for r in known if r["task"] == t]) for t in TASKS},
            "association": midpoint_change.spearman(*zip(*pairs)),
            "reassignment": {
                "runs": len(complete),
                "own": sum(run[t]["bottom"][g] < run[t]["mid"] for run in complete for t in TASKS),
                "own_n": len(complete) * len(TASKS),
                "other": sum(run[u]["bottom"][g] < run[t]["mid"] for run in complete for t in TASKS for u in TASKS if u != t),
                "other_n": len(complete) * len(TASKS) * (len(TASKS) - 1),
            },
        }
    # Curves over all checkpoints. Shares are means over the trajectories of a task, so the
    # four groups add up to one. Relative ranks are medians of the rank over its initial mean.
    def relative(group, ids=None):
        ids = list(curves) if ids is None else ids
        if group == "all":
            series = [[curves[i][s][0] for s in grid] for i in ids]
        elif group == "no_matched_heads":
            # As many heads as there are early MLPs, averaged over the three thirds of the layers.
            series = [[np.mean([saved[i][s][g + "_rank"] for g in HEAD_THIRDS]) for s in grid] for i in ids]
        else:
            series = [[saved[i][s][group + "_rank"] for s in grid] for i in ids]
        scaled = np.asarray(series) / np.asarray(series)[:, :3].mean(axis=1, keepdims=True)
        return np.median(scaled, axis=0).round(6).tolist()

    def share(ids, field):
        return np.mean([[saved[i][s][field] for s in grid] for i in ids], axis=0)

    def shares(ids):
        """Share of the four groups of columns, for each task among the trajectories `ids`."""
        cells = {}
        for task in TASKS:
            chosen = [i for i in ids if i.split("/")[1] == task]
            heads, early_mlps, late_mlps = (share(chosen, f) for f in ("head_share", "early_mlp_share", "late_mlp_share"))
            cells[task] = {
                "early_mlps": early_mlps.round(6).tolist(),
                "middle_mlps": (1 - heads - early_mlps - late_mlps).round(6).tolist(),
                "late_mlps": late_mlps.round(6).tolist(),
                "heads": heads.round(6).tolist(),
            }
        return cells

    # The same curves within each model size, for the two figures on the early fall.
    sizes = {}
    for model in SHAPES:
        ids = [i for i in curves if i.split("/")[0] == model]
        sizes[model] = {
            "n": len(ids),
            "trajectories": {task: sum(i.split("/")[1] == task for i in ids) for task in TASKS},
            "share": shares(ids),
            "relative": {g: relative(g, ids) for g in ("all", *OMITTED)},
        }
    check(sum(cell["n"] for cell in sizes.values()) == len(rows), "trajectories by model size")
    report["curves"] = {
        "steps": grid,
        "share": shares(list(curves)),
        "relative": {g: relative(g) for g in ("all", *OMITTED, "no_early_heads", "heads", "mlps")},
        "by_size": sizes,
    }
    return json.loads(json.dumps(report))


def verify(raw=None):
    curves, _ = rank_diagnostics.load_curves()
    if raw:
        rows = read_csv(SAVED)
        for row in compute(raw, curves):
            saved = rows[row["id"]][row["step"]]
            check(
                all(abs(saved[k] - row[k]) < 1e-8 for k in saved),
                f"group ranks of {row['id']} at step {row['step']}",
            )
    report = analyze()
    check(report == json.loads(EVIDENCE.read_text(encoding="utf-8")), "group summary drift")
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
    print(f"Group ranks on the {report['checkpoints']} checkpoints through step {LAST:,}")
    print("Rank of          Drops by 512    Bottom before / with / after the midpoint   Correlation")
    for g in ("all", *GROUPS):
        cell = report["bottom"][g]
        print(
            f"{g:<16} {report['drops_by_512'][g]['n']:>6}          "
            f"{cell['before']:>4} / {cell['same']:>3} / {cell['after']:>3}"
            f"                     {cell['association']:+.2f}"
        )
    share = report["shares"]["heads"]["all"]
    print("Median share of the squared effects in head columns:", ", ".join(f"step {s} {v:.2f}" for s, v in share.items()))


if __name__ == "__main__":
    main()
