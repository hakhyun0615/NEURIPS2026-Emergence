"""What happens to a task's largest components after its score has peaked?

For every primary trajectory, the reference checkpoint is Top, the checkpoint with the
highest score. A trajectory whose Top is the final checkpoint has no later phase. For the
others, this analysis takes the attention head and the whole MLP with the largest column
at Top and follows both to the final checkpoint. The mean of a column is the fall of the
score when the component is replaced by its mean, so the clean score minus that mean is
the score of the model without the component.

Top is chosen with hindsight, so the score cannot rise after it. A second panel therefore
uses step 10,000 as the reference for every trajectory.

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

SAVED = ROOT / "results/diagnostics/after_top.csv"
EVIDENCE = ROOT / "paper/source/evidence/after_top.json"
FIXED = 10000
PANELS = ("top", "fixed")
KINDS = ("head", "mlp")
COLUMNS = ["id", "panel", "step", "head", "head_start", "head_final", "mlp", "mlp_start", "mlp_final"]
TOLERANCE = 1e-3


def check(condition, message):
    if not condition:
        raise ValueError(message)


def top_step(curve):
    """First checkpoint with the highest score."""
    steps = list(curve)
    scores = [curve[s][1] for s in steps]
    return steps[scores.index(max(scores))]


def references(curve):
    """Reference checkpoint of each panel, or None when no later checkpoint follows it."""
    final = list(curve)[-1]
    top = top_step(curve)
    return {"top": top if top < final else None, "fixed": FIXED if FIXED < final else None}


def largest(matrix, model):
    """Indexes of the attention head and of the MLP with the largest column norm."""
    layers, heads = SHAPES[model]
    p = np.asarray(matrix, dtype=np.float64)
    check(p.shape == (100, layers * (heads + 1)), "matrix shape")
    norms = np.linalg.norm(p, axis=0)
    split = layers * heads
    return int(np.argmax(norms[:split])), split + int(np.argmax(norms[split:]))


def name(model, index):
    layers, heads = SHAPES[model]
    return f"h{index // heads}.{index % heads}" if index < layers * heads else f"m{index - layers * heads}"


def load(raw, ident, step):
    paths = (raw / source / f"{ident}/step{step}_P.npy" for source in rank_diagnostics.sources(step))
    path = next((p for p in paths if p.is_file()), None)
    check(path is not None, f"no matrix of {ident} at step {step}")
    return np.load(path, allow_pickle=False).astype(np.float64)


def compute(raw, curves):
    """One row per trajectory and panel with a later phase."""
    for ident, curve in curves.items():
        model = ident.split("/")[0]
        final = list(curve)[-1]
        end = None
        for panel, step in references(curve).items():
            if step is None:
                continue
            start = load(raw, ident, step)
            end = load(raw, ident, final) if end is None else end
            head, mlp = largest(start, model)
            yield {
                "id": ident,
                "panel": panel,
                "step": step,
                "head": name(model, head),
                "head_start": float(start[:, head].mean()),
                "head_final": float(end[:, head].mean()),
                "mlp": name(model, mlp),
                "mlp_start": float(start[:, mlp].mean()),
                "mlp_final": float(end[:, mlp].mean()),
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
        for r in records:
            key = (r["id"], r["panel"])
            check(key not in rows, "duplicate row")
            rows[key] = {
                "step": int(r["step"]),
                "head": (r["head"], float(r["head_start"]), float(r["head_final"])),
                "mlp": (r["mlp"], float(r["mlp_start"]), float(r["mlp_final"])),
            }
    return rows


def middle(values):
    return round(median(values), 6)


def cell(rows):
    """Summary of the trajectories of one group. Only those with a later phase enter the medians."""
    later = [r for r in rows if r["later"]]
    out = {"n": len(rows), "later": len(later)}
    if not later:
        return out
    out["score"] = [middle(r["score"][i] for r in later) for i in (0, 1)]
    out["score_lower"] = sum(r["score"][1] < r["score"][0] for r in later)
    # Fall of the score as a share of its rise from the baseline to the reference.
    out["fall"] = middle((r["score"][0] - r["score"][1]) / r["rise"] for r in later)
    for kind in KINDS:
        effect = [r[kind] for r in later]
        without = [(r["score"][0] - r[kind][0], r["score"][1] - r[kind][1]) for r in later]
        out[kind] = {
            "effect": [middle(e[i] for e in effect) for i in (0, 1)],
            "without": [middle(w[i] for w in without) for i in (0, 1)],
            # The component still supports the score at the end.
            "supports": sum(e[1] > 0 for e in effect),
            "effect_smaller": sum(e[1] < e[0] for e in effect),
            # The score of the model without the component is lower at the end.
            "without_lower": sum(w[1] < w[0] for w in without),
        }
    return out


def analyze():
    curves, _ = rank_diagnostics.load_curves()
    saved = read_csv(SAVED)
    report = {"fixed_step": FIXED, "trajectories": len(curves), "panels": {}}
    for panel in PANELS:
        rows = []
        for ident, curve in curves.items():
            model, task, _ = ident.split("/")
            steps = list(curve)
            step = references(curve)[panel]
            row = {"model": model, "task": task, "later": step is not None}
            check(((ident, panel) in saved) == row["later"], f"saved row of {ident}, {panel}")
            if step is not None:
                record = saved[ident, panel]
                check(record["step"] == step, f"reference step of {ident}, {panel}")
                scores = [curve[s][1] for s in steps]
                row.update(
                    score=(curve[step][1], curve[steps[-1]][1]),
                    rise=curve[step][1] - sum(scores[:3]) / 3,
                    head=record["head"][1:],
                    mlp=record["mlp"][1:],
                )
            rows.append(row)
        report["panels"][panel] = {
            "all": cell(rows),
            "by_task": {t: cell([r for r in rows if r["task"] == t]) for t in TASKS},
            "by_size": {m: cell([r for r in rows if r["model"] == m]) for m in SHAPES},
            "cells": {
                t: {m: cell([r for r in rows if (r["task"], r["model"]) == (t, m)]) for m in SHAPES}
                for t in TASKS
            },
        }
    return json.loads(json.dumps(report))


def verify(raw=None):
    if raw:
        saved = read_csv(SAVED)
        rows = list(compute(raw, rank_diagnostics.load_curves()[0]))
        check({(r["id"], r["panel"]) for r in rows} == set(saved), "trajectories with a later phase")
        for row in rows:
            old = saved[row["id"], row["panel"]]
            for kind in KINDS:
                check(
                    old[kind][0] == row[kind]
                    and abs(old[kind][1] - row[kind + "_start"]) < TOLERANCE
                    and abs(old[kind][2] - row[kind + "_final"]) < TOLERANCE,
                    f"saved values of {row['id']}, {row['panel']}",
                )
    report = analyze()
    check(report == json.loads(EVIDENCE.read_text(encoding="utf-8")), "summary drift after the highest score")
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
    panel = report["panels"]["top"]
    print("From the highest score to the final checkpoint (medians, in logits)")
    print("Task        Size    N  Later  Score            Largest head: effect, score without it")
    for task, cells in panel["cells"].items():
        for model, c in cells.items():
            line = f"{task:<11} {model[7:]:<6} {c['n']:>2}  {c['later']:>4}"
            if c["later"]:
                h = c["head"]
                line += (
                    f"   {c['score'][0]:6.2f} -> {c['score'][1]:6.2f}   "
                    f"{h['effect'][0]:5.2f} -> {h['effect'][1]:5.2f},  {h['without'][0]:6.2f} -> {h['without'][1]:6.2f}"
                )
            print(line)


if __name__ == "__main__":
    main()
