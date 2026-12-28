"""Verify the manuscript uses the exact tables computed from the bundled records."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper" / "source"
if not __package__:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PAPER / "tools"))

import make_overview
import verify_numbers
from src.analysis import (
    after_top,
    landmarks,
    midpoint_change,
    column_groups,
    common_steps,
    component_types,
    early_mlps,
    head_entry,
    grid_coverage,
    layer_omissions,
    matched_points,
    norm_split,
    rank_diagnostics,
    prompt_batches,
    selection_controls,
)
from src.analysis.events import check_number, event_pair
from src.analysis.saved_curves import RESULTS, join_curve
from src.interventions import checkpoints


def check(test, message):
    if not test:
        raise ValueError(message)


def parse(p):
    return json.loads(p.read_text())


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timing_figure_data():
    """Recover every plotted value from the saved curves."""
    records = [r for r in parse(RESULTS)["trajectories"] if r["complete"]]
    rows = {}
    for r in records:
        key = r["id"]
        curve = join_curve(r)
        check(list(curve) == list(grid_coverage.STEPS), f"figure grid {key}")
        half, midpoint = event_pair(curve, "halfBase")
        rank, behavior = zip(*curve.values())
        rows[key] = dict(
            rank=list(rank),
            behavior=list(behavior),
            bottom=min(curve, key=lambda step: curve[step][0]),
            half=float(half),
            midpoint=float(midpoint),
        )
    return {"steps": list(grid_coverage.STEPS), "rows": rows}


def check_timing_figure(actual, saved):
    """Check samples exactly and apply the saved-event tolerance only to crossings."""
    check(actual.keys() == saved.keys() and actual["steps"] == saved["steps"], "figure grid")
    check(actual["rows"].keys() == saved["rows"].keys(), "figure trajectory IDs")
    for key, row in actual["rows"].items():
        expected = saved["rows"][key]
        check(row.keys() == expected.keys(), f"figure fields {key}")
        for field, value in row.items():
            if field in ("half", "midpoint"):
                # Log-step interpolation can differ by a few ulps across math libraries.
                check_number(value, expected[field], f"figure {key} {field}")
            else:
                check(value == expected[field], f"figure {key} {field}")
        check(
            (row["half"] < row["midpoint"]) == (expected["half"] < expected["midpoint"]),
            f"figure lead {key}",
        )


def check_primary(evidence):
    check_timing_figure(timing_figure_data(), parse(evidence / "primary_curves.json"))
    check(
        {rule: parse(landmarks.B / "selections.json")["primary"][rule] for rule in landmarks.RULES}
        == parse(evidence / "primary_sets.json"),
        "component selection figure",
    )


def check_example_matrix(raw, evidence):
    """Recompute the rank of the matrix drawn in the overview figure from its stored entries."""
    example = parse(evidence / "matrix_example.json")
    make_overview.validate(example, parse(evidence / "primary_curves.json"))
    check(
        abs(make_overview.erank(example["values"]) - example["erank"]) < 1e-4,
        "rank of the example matrix",
    )
    if raw:
        folder = (
            raw
            / "historical"
            / "dense_window_20261209"
            / example["model"]
            / example["task"]
            / f"seed{example['seed']}"
        )
        check(make_overview.extract(folder) == example, "example matrix against the archive")


def verify(raw=None, landmark_raw=None):
    evidence = PAPER / "evidence"
    check_primary(evidence)
    check_example_matrix(raw, evidence)
    if landmark_raw:
        check(raw is not None, "provide --raw along with --landmark-raw")
    report = landmarks.verify(landmark_raw, raw if landmark_raw else None)
    check(report == parse(evidence / "landmarks.json"), "landmark evidence drift")
    grid_coverage.verify(raw=landmark_raw)
    if landmark_raw:
        check(layer_omissions.verify(raw / "historical") == report["layer_omissions"], "layer omissions")
    print(
        "Verified both selection times, reciprocal controls, repaired trajectories and layer omissions."
    )
    # Both summaries are recomputed from the saved curves, selections and scores.
    midpoint_change.verify()
    component_types.verify()
    selection_controls.verify()
    column_groups.verify(raw / "historical" if raw else None)
    head_entry.verify(raw / "historical" if raw else None)
    norm_split.verify(raw / "historical" if raw else None)
    common_steps.verify()
    after_top.verify(raw / "historical" if raw else None)
    matched_points.verify()
    early_mlps.verify()
    print(
        "Verified the rank change at the behavioral midpoint, the contrasts by component type, "
        "the ranks of column groups, the entry of heads into the selections, the split into column norms and directions, "
        "the matching points of the two curves and their spread across tasks, the interventions for selections at one "
        "common checkpoint, the scores after their highest values and the state of the "
        "early MLPs."
    )
    data = ROOT / "results" / "prompt_batches"
    if raw and (raw / "SHA256SUMS").is_file():
        for line in (raw / "SHA256SUMS").read_text().splitlines():
            expected, name = line.split("  ", 1)
            path = (raw / name).resolve()
            check(path.is_relative_to(raw.resolve()) and digest(path) == expected, name)
    hashes = parse(data / "checksums.json")
    actual = {
        p.relative_to(data).as_posix(): digest(p)
        for p in data.rglob("*")
        if p.is_file() and p.name != "checksums.json" and not p.name.startswith(".")
    }
    check(actual == hashes, "files of the prompt batches or their checksums changed")
    curves, drops = rank_diagnostics.load_curves()
    spectra = ROOT / "results/diagnostics/spectra.csv"
    report = rank_diagnostics.summarize(spectra, curves, drops)
    check(
        report == parse(evidence / "rank_diagnostics.json") == parse(spectra.with_name("summary.json")),
        "scale evidence",
    )
    baseline = parse(data / "summary.json")
    check(baseline == parse(evidence / "prompt_batches.json"), "evidence of the prompt batches")
    compute = parse(data / "compute.json")
    check(compute["checkpoints"] == {"py": 102}, "checkpoint measurement count")
    check(
        abs(compute["total_worker_hours"] - sum(compute["worker_hours"].values())) < 0.00001,
        "worker hours",
    )
    if raw:
        elapsed = sum(
            parse(raw / "ranks" / f"{name}.json")["elapsed"] for name in sorted(checkpoints.jobs("py"))
        )
        check(
            {"py": round(elapsed / 3600, 6)} == compute["worker_hours"], "recorded worker hours"
        )
    check(json.loads(json.dumps(prompt_batches.analyze())) == baseline, "prompt batches")
    if raw:
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder)
            prompt_batches.export(raw / "ranks", dst / "curves.csv")
            new = prompt_batches.read(dst)
            for row, measurements in prompt_batches.read().items():
                for k, v in measurements.items():
                    check(np.isclose(new[row][k], v, atol=1e-6, rtol=0), f"raw {row} {k}")
    if raw:
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder) / "spectra.csv"
            rank_diagnostics.write_csv(tmp, rank_diagnostics.compute(raw / "historical", curves))
            replay = rank_diagnostics.summarize(tmp, curves, drops)
            for key in ["matrices", "medians", "all", "by_task"]:
                check(report[key] == replay[key], key + " differs from the matrix archive")
            # Check individual ranks and loadings even when aggregates are unchanged.
            old_rows, new_rows = (rank_diagnostics.read_csv(p, curves) for p in [spectra, tmp])
            for run, trace in old_rows.items():
                check(trace.keys() == new_rows[run].keys(), run + " checkpoints in the matrix archive")
                for step, values in trace.items():
                    calc = new_rows[run][step]
                    check(values["source"] == calc["source"], "source of a matrix")
                    metrics = [k for k in values if k != "source"]
                    check(
                        np.allclose(
                            [values[k] for k in metrics],
                            [calc[k] for k in metrics],
                            atol=1e-7,
                            rtol=1e-8,
                        ),
                        f"matrix of {run} at step {step}",
                    )
    verify_numbers.verify(PAPER)
    print(
        "Verified the column scales of the rank, the three prompt batches and the number lock of the paper."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, help="Optional directory of extracted raw measurements")
    p.add_argument(
        "--landmark-raw",
        type=Path,
        help="Balanced results directory including history and joint arrays",
    )
    args = p.parse_args()
    verify(args.raw, args.landmark_raw)
