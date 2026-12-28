"""Two other summaries of the effect matrices at every checkpoint of the primary sample.

The participation ratio is the squared sum of the squared singular values over the sum of
their fourth powers. The 90% rank is the smallest number of singular values that hold 90%
of the sum of squares. Both were recorded with the effective rank when the matrices were
measured. The table keeps them for the 140 primary trajectories and 34 checkpoints, and
`src/analysis/matched_points.py` repeats the comparison of the curves with each.

Run without arguments to check the table. `--raw DIR` rebuilds it from the measurement
folder, after matching every recorded effective rank to the released trajectories.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.analysis import rank_diagnostics

SAVED = ROOT / "results/diagnostics/summaries.csv"
FIELDS = ["id", "step", "participation", "variance_90"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def recorded(folder, ident):
    """All records of one trajectory, by step, from the summary and the single-step files."""
    found = defaultdict(list)
    for source in (*rank_diagnostics.FOLDERS, rank_diagnostics.DENSE):
        path = folder / source / ident
        if (path / "summary.json").is_file():
            for row in json.loads((path / "summary.json").read_text())["results"]:
                found[row["step"]].append(row)
        for item in sorted(path.glob("step*.json")):
            row = json.loads(item.read_text())
            found[row["step"]].append(row)
    return found


def compute(folder, curves):
    for ident, curve in curves.items():
        records = recorded(folder, ident)
        for step, (rank, _) in curve.items():
            row = next((r for r in records[step] if abs(r["erank"] - rank) < 1e-4), None)
            check(row is not None, f"no record of {ident} at step {step} with rank {rank}")
            yield {
                "id": ident,
                "step": step,
                "participation": format(row["participation_ratio"], ".9g"),
                "variance_90": row["s_90"],
            }


def load(curves):
    data = defaultdict(dict)
    with SAVED.open(newline="") as f:
        for row in csv.DictReader(f):
            data[row["id"]][int(row["step"])] = (float(row["participation"]), int(row["variance_90"]))
    check(
        data.keys() == curves.keys() and all(list(data[k]) == list(curves[k]) for k in curves),
        "coverage of the spectral summaries",
    )
    check(all(p >= 1 and k >= 1 for rows in data.values() for p, k in rows.values()), "range")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="measurement folder, to rebuild the table")
    args = parser.parse_args()
    curves, _ = rank_diagnostics.load_curves()
    if args.raw:
        with SAVED.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(compute(args.raw, curves))
    data = load(curves)
    print(sum(map(len, data.values())), "records of", len(data), "trajectories")


if __name__ == "__main__":
    main()
