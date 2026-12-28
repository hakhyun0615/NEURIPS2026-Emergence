"""Check how component scales affect rank, leading singular vectors and event timing.

Run without arguments to check the compact measurements. Pass --matrices outputs
and --output <directory> to rebuild them from the archived effect tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.analysis.step_zero_sets import SHAPES, TASKS
from src.analysis.saved_curves import WINDOW, join_curve

SAVED = ROOT / "results" / "diagnostics"
BASE = ROOT / "results" / "trajectories.json"
EARLY = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
COMMON = EARLY + WINDOW
STEPS = COMMON + list(range(10_000, 140_000, 10_000)) + [143_000]
FOLDERS = (
    "polypythias",
    "early_tables_20261210",
    "early_tables_20261210b",
    "revision_20261106/component_matrices",
    # Matrices of the late checkpoints for the trajectories that had none, measured on 28 December 2026.
    "late_tables_20261228",
)
LATE = FOLDERS[-1]
# The matrices measured later repeat the measurement behind the saved curves on other hardware.
LATE_TOLERANCE = 0.01
DENSE = "dense_window_20261209"
METHODS = ("raw", "unit", "floor")
VECTOR_METRICS = ("top_energy", "early_mlp", "all_mlp", "uniform", "gap")
COLUMNS = ["id", "step", "source", "zero_columns"] + [m + "_rank" for m in METHODS]
COLUMNS += [m + "_" + k for m in ("raw", "unit") for k in VECTOR_METRICS]


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_curves():
    archive = json.loads((ROOT / "results/checksums.json").read_text())
    require(digest(BASE) == archive[BASE.name], "trajectory checksum")
    data = json.loads(BASE.read_text())
    curves = {t["id"]: join_curve(t) for t in data["trajectories"] if t["complete"]}
    drops = data["first_drop"]
    require(len(curves) == 140 and curves.keys() == drops.keys(), "trajectory cohort")
    require(all(list(c) == STEPS for c in curves.values()), "checkpoint grid")
    return curves, drops


def rank(s):
    """Exponentiated entropy using singular values rather than squared values."""
    positive = s[s > 1e-12]
    require(positive.size > 0, "no nonzero singular values")
    p = positive / positive.sum()
    return float(np.exp(-np.dot(p, np.log(p))))


def spectrum(matrix, layers):
    # Columns are ordered by layer within heads, followed by all MLPs by layer.
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    require(s[0] > s[1] > 0, "leading singular vector is not unique")
    v2 = vt[0] ** 2
    return {
        "rank": rank(s),
        "top_energy": s[0] ** 2 / np.dot(s, s),
        "early_mlp": v2[-layers:][: layers // 3].sum(),
        "all_mlp": v2[-layers:].sum(),
        "uniform": u[:, 0].sum() ** 2 / len(u),
        "gap": s[0] / s[1],
    }


def measure(matrix, model):
    layers, heads = SHAPES[model]
    require(matrix.shape == (100, layers * (heads + 1)), "matrix shape")
    require(np.isfinite(matrix).all(), "nonfinite matrix")
    p = matrix.astype(np.float64)
    norms = np.linalg.norm(p, axis=0)
    require(np.any(norms > 0), "zero matrix")
    unit = p / np.where(norms > 0, norms, 1.0)
    floor = p / np.maximum(norms, np.median(norms[norms > 0]))
    values = {"zero_columns": int(np.sum(norms == 0))}
    for mode, a in (("raw", p), ("unit", unit)):
        values.update({mode + "_" + k: v for k, v in spectrum(a, layers).items()})
    values["floor_rank"] = rank(np.linalg.svd(floor, compute_uv=False))
    return values


def sources(step):
    return (DENSE,) if step in WINDOW else FOLDERS


def compute(folder, curves):
    for ident, curve in curves.items():
        for step in curve:
            name = f"{ident}/step{step}_P.npy"
            for source in sources(step):
                path = folder / source / name
                if path.is_file():
                    values = measure(np.load(path, allow_pickle=False), ident.split("/")[0])
                    yield dict(id=ident, step=step, source=source, **values)
                    break


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            for key in COLUMNS[4:]:
                row[key] = format(row[key], ".11g")
            writer.writerow(row)


def read_csv(path, curves):
    data = {ident: {} for ident in curves}
    with path.open(newline="") as f:
        records = csv.DictReader(f)
        require(records.fieldnames == COLUMNS, "spectra columns")
        for row in records:
            key, step = row["id"], int(row["step"])
            require(step not in data[key] and step in curves[key], "duplicate or extra step")
            require(row["source"] in sources(step), "unexpected source")
            record = {k: float(row[k]) for k in COLUMNS[4:]}
            require(np.isfinite(list(record.values())).all(), "nonfinite spectrum")
            require(all(1 <= record[m + "_rank"] <= 100 for m in METHODS), "rank range")
            for m in ("raw_", "unit_"):
                require(0 <= record[m + "early_mlp"] <= record[m + "all_mlp"] <= 1, "loadings")
                require(0 <= record[m + "uniform"] <= 1, "left loading")
                require(0 < record[m + "top_energy"] <= 1 and record[m + "gap"] > 1, "gap")
            record["source"] = row["source"]
            record["zero_columns"] = int(row["zero_columns"])
            data[key][step] = record
    return data


def profile(ident, records, saved_drop):
    steps = sorted(records)
    require(steps in [STEPS, COMMON], "incomplete matrix series " + ident)
    model, task, seed = ident.split("/")
    out = {"model": model, "task": task, "run": (model, seed), "complete": steps == STEPS}
    for m in METHODS:
        ranks = [records[s][m + "_rank"] for s in steps]
        start = np.mean(ranks[:3])
        crossing = next((s for s, r in zip(steps[4:], ranks[4:]) if r <= 0.9 * start), None)
        out[m] = {"drop": crossing, "fall": 1 - min(ranks[4 : len(EARLY)]) / start}
    require(out["raw"]["drop"] == saved_drop, "raw drop mismatch " + ident)
    return out


def drop_counts(rows):
    result = {}
    for m in METHODS:
        drops = [r[m]["drop"] for r in rows]
        result[m] = {
            "by_512": sum(a is not None and a <= 512 for a in drops),
            "by_9000": sum(a is not None and a <= 9000 for a in drops),
            "median_peak_drop_to_512": round(median(r[m]["fall"] for r in rows), 6),
        }
    return result


def panel(rows):
    return {
        "n": len(rows),
        "drops": drop_counts(rows),
        "n_full": sum(r["complete"] for r in rows),
    }


def summarize(path, curves, drops):
    data = read_csv(path, curves)
    profiles = [profile(key, rows, drops[key]) for key, rows in data.items()]
    values = [row for rows in data.values() for row in rows.values()]
    errors = {False: [], True: []}
    for key, rows in data.items():
        for step, row in rows.items():
            errors[row["source"] == LATE].append(abs(row["raw_rank"] - curves[key][step][0]))
    require(max(errors[False]) < 0.0005, "raw effective rank mismatch")
    require(max(errors[True]) < LATE_TOLERANCE, "rank of a matrix that was measured later")
    require(len(values) == len(curves) * len(STEPS), "one matrix per trajectory and checkpoint")
    vectors = {}
    for s in (0, 32, 64, 512, 1000, 9000):
        vectors[str(s)] = {
            k: round(median(records[s][k] for records in data.values()), 6) for k in COLUMNS[4:]
        }
    return {
        "spectra_sha256": digest(path),
        "matrices": len(values),
        "max_abs_rank_error": round(max(errors[False]), 9),
        "late": {"matrices": len(errors[True]), "max_abs_rank_error": round(max(errors[True]), 9)},
        "medians": vectors,
        "all": panel(profiles),
        "by_task": {t: panel([r for r in profiles if r["task"] == t]) for t in TASKS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, help="recalculate from raw matrix archive")
    parser.add_argument("--output", type=Path, help="directory for recalculated spectra and report")
    parser.add_argument("--json", action="store_true", help="print the full report")
    args = parser.parse_args()
    if bool(args.output) != bool(args.matrices):
        parser.error("use --matrices and --output together")
    curves, drops = load_curves()
    directory = args.output or SAVED
    path = directory / "spectra.csv"
    if args.matrices:
        directory.mkdir(parents=True, exist_ok=True)
        write_csv(path, compute(args.matrices, curves))
    report = summarize(path, curves, drops)
    body = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        (directory / "summary.json").write_text(body)
    else:
        require(report == json.loads((SAVED / "summary.json").read_text()), "diagnostic report")
    if args.json:
        print(body, end="")
        return
    all_rows = report["all"]
    print(
        f"{report['matrices']:,} matrices, {all_rows['n']} series to 9,000, "
        f"{all_rows['n_full']} to 143,000, {report['late']['matrices']} of them measured later"
    )
    for m in METHODS:
        print(f"{m:>6}  10% fall by step 512 in {all_rows['drops'][m]['by_512']}/{all_rows['n']}")


if __name__ == "__main__":
    main()
