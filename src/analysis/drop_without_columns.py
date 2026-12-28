"""Does the rank still drop early when columns are left out of the effect table?

Usage: python src/analysis/drop_without_columns.py outputs/early_tables

The internal score is the effective rank of the effect table (prompts x parts). The drop is
dated at the first checkpoint, from the fifth on, where the rank is at least 10% below the mean
of its first three values. For every primary trajectory whose tables are saved on the eleven
shared checkpoints up to step 512 (every saved drop comes by step 128), the rank curve is
recomputed with groups of columns left out and the same rule is applied. A drop that has not
come by step 512 counts as later.

Pass one or more directories produced by step_measurements.py using
--steps 0 1 2 4 8 16 32 64 128 256 512. The first complete set of tables for
each trajectory is used.

Groups left out:

* nothing left out (must reproduce the saved step of the drop);
* the MLPs of the first third of the layers;
* the MLPs of the last third of the layers (same number of columns, late instead of early);
* as many randomly drawn attention heads;
* every MLP.

Coverage is whatever is saved locally and is printed with the result.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHAPE = {"pythia-70m": (6, 8), "pythia-160m": (12, 12), "pythia-410m": (24, 16)}
GRID = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
DROP, BASELINE, FIRST_CHECK = 0.10, 3, 4


def erank(table: np.ndarray) -> float:
    values = np.linalg.svd(table, compute_uv=False)
    share = values / values.sum()
    share = share[share > 0]
    return float(np.exp(-(share * np.log(share)).sum()))


def first_drop(curve) -> float | None:
    start = float(np.mean(curve[:BASELINE]))
    for k in range(FIRST_CHECK, len(curve)):
        if curve[k] <= (1 - DROP) * start:
            return float(GRID[k])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/drop_without_columns.json")
    args = parser.parse_args()
    paper = json.loads((ROOT / "results/trajectories.json").read_text())
    points = paper["first_drop"]
    rng = np.random.default_rng(0)
    rows = []
    for ident, saved in points.items():
        model, task, seed = ident.split("/")
        layers, heads = SHAPE[model]
        files = None
        for source in args.sources:
            candidate = [source / model / task / seed / f"step{step}_P.npy" for step in GRID]
            if all(f.exists() for f in candidate):
                files, origin = candidate, source.name
                break
        if files is None:
            continue
        tables = [np.load(f) for f in files]
        n = layers * (heads + 1)
        if any(t.shape[1] != n for t in tables):
            continue
        third = math.ceil(layers / 3)
        groups = {
            "nothing": [],
            "early_mlps": [layers * heads + l for l in range(third)],
            "late_mlps": [layers * heads + l for l in range(layers - third, layers)],
            "random_heads": sorted(rng.choice(layers * heads, third, replace=False).tolist()),
            "all_mlps": list(range(layers * heads, n)),
        }
        row = {
            "id": ident,
            "model": model,
            "task": task,
            "saved": saved,
            "tables": origin,
        }
        for name, columns in groups.items():
            keep = [i for i in range(n) if i not in set(columns)]
            curve = [erank(t[:, keep]) for t in tables]
            row[name] = first_drop(curve)
            row[name + "_fall"] = 1 - min(curve[FIRST_CHECK:]) / float(
                np.mean(curve[:BASELINE])
            )  # deepest fall up to step 512
        rows.append(row)

    if not rows:
        parser.error("no complete early effect tables found")
    names = ["nothing", "early_mlps", "late_mlps", "random_heads", "all_mlps"]
    print(
        f"{len(rows)} of {len(points)} primary trajectories have all {len(GRID)} tables saved; "
        f"per task: {dict(Counter(r['task'] for r in rows))}; per model: {dict(Counter(r['model'] for r in rows))}"
    )
    print(
        f"the drop with nothing left out equals the saved step in {sum(r['nothing'] == r['saved'] for r in rows)}/{len(rows)}"
    )

    def moved(r, name) -> str:
        if r[name] == r["nothing"]:
            return "same"
        return "later" if r[name] is None or r[name] > r["nothing"] else "earlier"

    def describe(sub, name) -> dict:
        early = [r for r in sub if r[name] is not None and r[name] <= 512]
        shifts = Counter(moved(r, name) for r in sub)
        return {
            "n": len(sub),
            "by_512": len(early),
            "same_step_as_full": sum(r[name] == r["nothing"] for r in sub),
            "later": shifts["later"],
            "earlier": shifts["earlier"],
            "median_step": float(np.median([r[name] for r in sub if r[name] is not None]))
            if any(r[name] is not None for r in sub)
            else None,
            "not_by_512": sum(r[name] is None for r in sub),
            "median_fall_by_512": float(np.median([r[name + "_fall"] for r in sub])),
        }

    out = {
        "note": "Computed from the effect tables that are saved locally.",
        "coverage": {
            "n": len(rows),
            "of": len(points),
            "by_task": dict(Counter(r["task"] for r in rows)),
            "by_model": dict(Counter(r["model"] for r in rows)),
            "by_source": dict(Counter(r["tables"] for r in rows)),
        },
        "reproduces_saved_drop": sum(r["nothing"] == r["saved"] for r in rows),
        "all": {name: describe(rows, name) for name in names},
        "by_task": {
            t: {name: describe([r for r in rows if r["task"] == t], name) for name in names}
            for t in sorted({r["task"] for r in rows})
        },
        "by_model": {
            m: {name: describe([r for r in rows if r["model"] == m], name) for name in names}
            for m in SHAPE
        },
        "rows": rows,
    }
    print(
        f"\n{'left out':14s}{'by step 512':>14s}{'same step':>11s}{'median step':>13s}{'never':>7s}{'deepest fall by 512':>21s}"
    )
    for name in names:
        d = out["all"][name]
        print(
            f"{name:14s}{d['by_512']:>10d}/{d['n']:<3d}{d['same_step_as_full']:>11d}{str(d['median_step']):>13s}{d['not_by_512']:>7d}{d['median_fall_by_512']:>20.0%}"
        )
    for label, table in (("task", out["by_task"]), ("model", out["by_model"])):
        for key, block in table.items():
            if block["nothing"]["n"]:
                e, l, h, a = (
                    block["early_mlps"],
                    block["late_mlps"],
                    block["random_heads"],
                    block["all_mlps"],
                )
                print(
                    f"  {label} {key:12s} n={block['nothing']['n']:3d}  early MLPs out: later {e['later']}, same {e['same_step_as_full']}, earlier {e['earlier']}"
                    f" | late MLPs out: same {l['same_step_as_full']} | random heads out: same {h['same_step_as_full']} | all MLPs out: later {a['later']}"
                    f" | fall: full {block['nothing']['median_fall_by_512']:.0%}, no early MLPs {e['median_fall_by_512']:.0%}"
                )
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
