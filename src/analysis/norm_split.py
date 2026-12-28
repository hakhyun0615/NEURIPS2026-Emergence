"""How much of the early fall in rank comes from column norms, and how much from directions?

Every effect matrix is the product of the directions of its columns and their norms. This
analysis recomputes the effective rank of all 140 primary trajectories on all 34
checkpoints in two ways. The first keeps the column directions of
initialization and takes the norms of each checkpoint. The second keeps the norms of
initialization and takes the directions of each checkpoint. It also splits the change
of the rank between two consecutive checkpoints into a part of the norms and a part of
the directions. Each part is the mean over the two orders in which norms and directions
can be exchanged, so the two parts add up to the change.

Run without arguments to check the bundled summary. `--raw DIR` recomputes the saved
table from the archived matrices, and `--json` prints a regenerated summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.analysis import rank_diagnostics
from src.analysis.step_zero_sets import SHAPES, TASKS

SAVED = ROOT / "results/diagnostics/norm_split.csv"
EVIDENCE = ROOT / "paper/source/evidence/norm_split.json"
COLUMNS = ["id", "step", "norms_rank", "directions_rank", "norms_part", "directions_part", "largest", "early_mlp"]
CURVES = ("raw", "norms", "directions")
# Steps at which the summary reports the decline, and the deadline of the 10% drop.
SHOWN = (64, 128)
DEADLINE = 512
# Steps around the entry of the heads, at which the summary also gives the shares of the squared norms.
SPREAD = (512, 2000)
DROP = 0.1
TOLERANCE = 1e-7


def check(condition, message):
    if not condition:
        raise ValueError(message)


def erank(matrix):
    return rank_diagnostics.rank(np.linalg.svd(matrix, compute_uv=False))


def factors(matrix):
    """Column directions with unit norm, and the column norms. A zero column stays zero."""
    p = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(p, axis=0)
    return p / np.where(norms > 0, norms, 1.0), norms


def exchange(before, after):
    """Parts of the change in rank between two matrices that the norms and the directions carry.

    Moving from one matrix to the other, either the norms or the directions can change
    first. Each part is the mean of its two possible steps, and the parts sum to the change.
    """
    (u0, d0), (u1, d1) = factors(before), factors(after)
    start, end = erank(u0 * d0), erank(u1 * d1)
    new_norms, new_directions = erank(u0 * d1), erank(u1 * d0)
    norms = 0.5 * ((new_norms - start) + (end - new_directions))
    directions = 0.5 * ((new_directions - start) + (end - new_norms))
    return norms, directions


def shares(norms, model):
    """Shares of the squared column norms: the largest column, and the MLPs of the first third of the layers."""
    layers, _ = SHAPES[model]
    squared = np.asarray(norms) ** 2
    return squared.max() / squared.sum(), squared[-layers:][: layers // 3].sum() / squared.sum()


def compute(raw, curves):
    """One row per trajectory and checkpoint."""
    for ident, curve in curves.items():
        model = ident.split("/")[0]
        steps = list(curve)
        matrices = []
        for step in steps:
            paths = (raw / source / f"{ident}/step{step}_P.npy" for source in rank_diagnostics.sources(step))
            path = next((p for p in paths if p.is_file()), None)
            check(path is not None, f"no matrix of {ident} at step {step}")
            matrix = np.load(path, allow_pickle=False)
            layers, heads = SHAPES[model]
            check(matrix.shape == (100, layers * (heads + 1)), "matrix shape")
            matrices.append(matrix)
        first_directions, first_norms = factors(matrices[0])
        for k, step in enumerate(steps):
            directions, norms = factors(matrices[k])
            parts = exchange(matrices[k - 1], matrices[k]) if k else (0.0, 0.0)
            largest, early = shares(norms, model)
            yield {
                "id": ident,
                "step": step,
                "norms_rank": erank(first_directions * norms),
                "directions_rank": erank(directions * first_norms),
                "norms_part": parts[0],
                "directions_part": parts[1],
                "largest": largest,
                "early_mlp": early,
            }


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".11g") if isinstance(v, float) else v for k, v in row.items()})


def read_csv(path):
    rows = {}
    with path.open(newline="") as f:
        records = csv.DictReader(f)
        check(records.fieldnames == COLUMNS, "columns of the saved table")
        for row in records:
            series = rows.setdefault(row["id"], {})
            step = int(row["step"])
            check(step not in series, "duplicate step")
            series[step] = {k: float(row[k]) for k in COLUMNS[2:]}
    return rows


def decline(ranks, k):
    """Fall of the rank at observation k as a fraction of the mean of the first three observations."""
    return 1 - ranks[k] / (sum(ranks[:3]) / 3)


def drop(steps, ranks):
    """First step, from the fifth observation on, with the rank at least 10% below its initial mean."""
    start = sum(ranks[:3]) / 3
    return next((s for s, r in zip(steps[4:], ranks[4:]) if r <= (1 - DROP) * start), None)


def load():
    """Raw rank from the scale diagnostics next to the two recomputed ranks, per trajectory."""
    saved, _ = rank_diagnostics.load_curves()
    spectra = rank_diagnostics.read_csv(rank_diagnostics.SAVED / "spectra.csv", saved)
    table = read_csv(SAVED)
    check(table.keys() == spectra.keys() and len(table) == 140, "trajectories of the saved table")
    rows = {}
    for ident, series in table.items():
        steps = sorted(series)
        check(steps == rank_diagnostics.STEPS, f"checkpoints of {ident}")
        raw = [spectra[ident][s]["raw_rank"] for s in steps]
        first = series[steps[0]]
        # At initialization both recomputed matrices are the matrix itself.
        check(abs(first["norms_rank"] - raw[0]) < TOLERANCE, f"norms at initialization, {ident}")
        check(abs(first["directions_rank"] - raw[0]) < TOLERANCE, f"directions at initialization, {ident}")
        parts = np.cumsum([[series[s]["norms_part"], series[s]["directions_part"]] for s in steps], axis=0)
        # The two parts add up to the change of the raw rank.
        check(np.allclose(parts.sum(axis=1), np.asarray(raw) - raw[0], atol=1e-6), f"parts of {ident}")
        rows[ident] = {
            "steps": steps,
            "raw": raw,
            "norms": [series[s]["norms_rank"] for s in steps],
            "directions": [series[s]["directions_rank"] for s in steps],
            "parts": parts,
            "largest": [series[s]["largest"] for s in steps],
            "early_mlp": [series[s]["early_mlp"] for s in steps],
        }
    return rows


def cell(rows):
    steps = rows[0]["steps"]
    out = {"n": len(rows), "decline": {}, "parts": {}}
    for step in SHOWN:
        k = steps.index(step)
        out["decline"][str(step)] = {
            name: round(median(decline(r[name], k) for r in rows), 6) for name in CURVES
        }
        out["parts"][str(step)] = {
            # Median change of the rank from initialization as a fraction of the initial rank.
            "norms": round(median(r["parts"][k][0] / r["raw"][0] for r in rows), 6),
            "directions": round(median(r["parts"][k][1] / r["raw"][0] for r in rows), 6),
            # Trajectories in which the norms lower the rank more than the directions do.
            "norms_larger": sum(bool(r["parts"][k][0] < r["parts"][k][1]) for r in rows),
        }
    drops = {name: [drop(steps, r[name]) for r in rows] for name in CURVES}
    out["drop"] = {
        name: sum(s is not None and s <= DEADLINE for s in found) for name, found in drops.items()
    }
    return out


def rise(rows):
    """Rise of the rank from its lowest value to the final checkpoint, split as above."""
    found = []
    for r in rows:
        k = int(np.argmin(r["raw"]))
        if k < len(r["raw"]) - 1:
            norms, directions = r["parts"][-1] - r["parts"][k]
            found.append((r["raw"][-1] - r["raw"][k], norms, directions))
    out = {"n": len(rows), "rising": len(found)}
    if found:
        total, norms, directions = map(np.asarray, zip(*found))
        check((total > 0).all(), "the rank lies above its lowest value at the last checkpoint")
        out.update(
            share=round(float(np.median(norms / total)), 6),
            norms_larger=int(np.sum(norms > directions)),
            # Medians in rank units: the rise, and the parts of the norms and of the directions.
            total=round(float(np.median(total)), 6),
            norms=round(float(np.median(norms)), 6),
            directions=round(float(np.median(directions)), 6),
        )
    return out


def analyze():
    rows = load()
    values = list(rows.values())
    steps = values[0]["steps"]
    report = {
        "n": len(rows),
        "checkpoints": len(steps),
        "last": steps[-1],
        "deadline": DEADLINE,
        "all": cell(values),
        "by_task": {t: cell([r for k, r in rows.items() if k.split("/")[1] == t]) for t in TASKS},
        "by_size": {m: cell([r for k, r in rows.items() if k.split("/")[0] == m]) for m in SHAPES},
        # After its lowest value on the grid the rank rises again.
        "rise": {
            "all": rise(values),
            "by_task": {t: rise([r for k, r in rows.items() if k.split("/")[1] == t]) for t in TASKS},
            "by_size": {m: rise([r for k, r in rows.items() if k.split("/")[0] == m]) for m in SHAPES},
            "cells": {
                t: {m: rise([r for k, r in rows.items() if k.split("/")[:2] == [m, t]]) for m in SHAPES}
                for t in TASKS
            },
        },
        # Median shares of the squared column norms over all trajectories.
        "norm_shares": {
            str(s): {
                "largest": round(median(r["largest"][steps.index(s)] for r in values), 6),
                "early_mlp": round(median(r["early_mlp"][steps.index(s)] for r in values), 6),
            }
            for s in (0, *SHOWN, *SPREAD)
        },
    }
    report["curves"] = {
        "steps": steps,
        **{
            name: np.median([np.asarray(r[name]) / (sum(r[name][:3]) / 3) for r in values], axis=0).round(6).tolist()
            for name in CURVES
        },
    }
    return json.loads(json.dumps(report))


def verify(raw=None):
    if raw:
        saved = read_csv(SAVED)
        for row in compute(raw, rank_diagnostics.load_curves()[0]):
            old = saved[row["id"]][row["step"]]
            check(
                all(abs(old[k] - row[k]) < TOLERANCE for k in COLUMNS[2:]),
                f"saved values of {row['id']} at step {row['step']}",
            )
    report = analyze()
    check(report == json.loads(EVIDENCE.read_text(encoding="utf-8")), "norm-split summary drift")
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
    print(f"Fall of the rank on the {report['checkpoints']} checkpoints through step {report['last']:,}")
    print("Median decline at step 64 and trajectories with a 10% drop by step 512")
    print("Group        N   Data            Norms only      Directions only")
    groups = {"all": report["all"], **report["by_task"], **report["by_size"]}
    for name, c in groups.items():
        fall = c["decline"]["64"]
        print(
            f"{name:<11} {c['n']:>3}   "
            + "   ".join(f"{100 * fall[k]:>5.1f}%  {c['drop'][k]:>3}" for k in CURVES)
        )
    part = report["all"]["parts"]["64"]
    print(
        f"Through step 64 the norms lower the rank more than the directions in "
        f"{part['norms_larger']} of {report['n']} trajectories"
    )


if __name__ == "__main__":
    main()
