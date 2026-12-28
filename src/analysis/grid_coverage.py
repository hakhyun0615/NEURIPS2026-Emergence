"""Rebuild and verify the curves of all 30 runs, with the source of every observation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.analysis import prompt_batches
from src.analysis.saved_curves import WINDOW, join_curve

DATA = ROOT / "results"
HISTORY = DATA / "coverage"
STEPS = prompt_batches.PY_STEPS
TASKS = prompt_batches.TASKS
REPLACE = "pythia-410m/docstring/seed8"
RECOVER = {"pythia-70m/sva4/seed5", "pythia-70m/sva4/seed1234", "pythia-410m/docstring/seed5"}
DOC4 = "pythia-410m/docstring/seed4"
NINE = {f"pythia-410m/{t}/seed9" for t in TASKS}
FIELDS = ("id", "step", "erank", "performance", "origin")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records():
    return {r["id"]: r for r in read(DATA / "trajectories.json")["trajectories"]}


def primary(d):
    ids = [k for k, r in d.items() if r["complete"]]
    check(
        len(ids) == 140 and (set(d) - set(ids)) == RECOVER | NINE | {REPLACE, DOC4},
        "trajectory IDs",
    )
    return {k: {s: v for s, v in join_curve(d[k]).items() if s in WINDOW} for k in ids}


def base_curve(r):
    """The observations of a trajectory outside steps 1,000 through 9,000."""
    return {s: v for s, v in join_curve(r).items() if s not in WINDOW}


def measured_name(k, s):
    m, t, seed = k.split("/")
    name = m.removeprefix("pythia-") + "-" + seed.removeprefix("seed")
    return name + (f"-{s}" if s != 143000 else ""), "py0_" + t


def local_value(path, s):
    x = read(path / f"step{s}.json")
    check(x["step"] == s, f"{path} step {s}")
    return x["erank"], x["performance"]


def prepare(outputs):
    """Collect additions from the research archive without modifying any original file."""
    d = records()
    windows = primary(d)
    values = {}
    references = {"summary_models": {}, "early": {}, "independent_clean": {}}
    for k, r in d.items():
        summary = outputs / "polypythias" / k / "summary.json"
        if summary.exists():
            data = read(summary)
            references["summary_models"][k] = data["model"]
            if k == REPLACE:
                check(
                    {e["step"]: (e["erank"], e["performance"]) for e in data["results"]}
                    == base_curve(r),
                    "uncertain source",
                )
        if k in RECOVER | {DOC4, REPLACE}:
            references["early"][k] = {
                str(s): local_value(outputs / "early_tables_20261210" / k, s) for s in STEPS[:11]
            }
        if k == REPLACE:
            continue
        curve = base_curve(r)
        for s, (a, b) in curve.items():
            values[k, s] = (a, b, "canonical")
        for s in WINDOW:
            a, b = (
                windows[k][s]
                if k in windows
                else local_value(outputs / "dense_window_20261209" / k, s)
            )
            values[k, s] = (a, b, "window")
        for s in set(STEPS[:11]) - curve.keys():
            values[k, s] = (*references["early"][k][str(s)], "recovered")
    for method in ["causal_multiseed", "causal_random_control"]:
        x = read(outputs / method / "seed8/docstring/causal_results.json")
        check(x["model"] == "pythia-410m-seed8" and x["task"] == "docstring", method)
        references["independent_clean"][method] = {
            str(row["step"]): row["clean_perf"] for row in x["test_results"]
        }
    return values, references


def save(values, references, folder):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "curves.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for (k, s), value in sorted(values.items()):
            writer.writerow((k, s, *value))
    (folder / "references.json").write_text(
        json.dumps(references, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )


def parse_curves(folder):
    curves = {}
    with (folder / "curves.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        check(tuple(reader.fieldnames) == FIELDS, "curve header")
        for row in reader:
            key = row["id"], int(row["step"])
            rank, perf = float(row["erank"]), float(row["performance"])
            check(
                key not in curves and math.isfinite(rank) and math.isfinite(perf) and rank > 0, key
            )
            curves[key] = (rank, perf, row["origin"])
    return curves


def clean_comparison(d, curves, refs):
    prior = {k: base_curve(v) for k, v in d.items()}
    anchor = {}
    with (DATA / "cross_task_ablation/ablations.jsonl").open() as stream:
        for r in map(json.loads, stream):
            check(r["M"] == 100 and r["prompt_seed"] == 0, "prompts of the intervention records")
            for s, tasks in r["evaluations"].items():
                for t in TASKS:
                    i = (f"{r['size']}/{t}/seed{r['seed']}", int(s))
                    check(i not in anchor, "repeated clean reference")
                    anchor[i] = tasks[t]["clean"]
    after = {i: abs(v - curves[i][1]) for i, v in anchor.items()}
    before = {(k, s): abs(v - prior[k][s][1]) for (k, s), v in anchor.items() if s in prior[k]}
    flagged = [i for i, v in before.items() if v > 0.001]
    check(
        len(before) == 1192 and len(flagged) == 7 and all(i[0] == REPLACE for i in flagged),
        "clean scores before the repair",
    )
    check(len(after) == 1195 and max(after.values()) <= 0.001, "new clean mismatch")
    checks = {}
    for key, row in refs["independent_clean"].items():
        check(
            set(map(int, row)) == {50000, 60000, 70000, 80000, 100000, 110000, 120000, 143000}, key
        )
        errors = [abs(curves[REPLACE, int(s)][1] - v) for s, v in row.items()]
        check(max(errors) <= 0.001, key)
        checks[key] = max(errors)
    return {
        "before": len(before),
        "after": len(after),
        "after_max_error": max(after.values()),
        "independent_max_error": checks,
        "flagged": [
            {
                "step": s,
                "original": prior[k][s][1],
                "intervention": anchor[k, s],
                "remeasured": curves[k, s][1],
                "abs_difference": after[k, s],
            }
            for k, s in sorted(flagged)
        ],
    }


def compare_early(d, curves, refs):
    def error(deltas):
        check(len(deltas) > 0, "no shared observations")
        return {
            "n": len(deltas),
            "max_rank": max(v[0] for v in deltas),
            "max_score": max(v[1] for v in deltas),
        }

    out = {}
    for k, table in refs["early"].items():
        check(set(map(int, table)) == set(STEPS[:11]), k)
        shared = base_curve(d[k])
        diffs = [
            (abs(a - shared[int(s)][0]), abs(b - shared[int(s)][1]))
            for s, (a, b) in table.items()
            if int(s) in shared
        ]
        out[k] = error(diffs)
        if k != REPLACE:
            check(max(map(max, diffs)) < 0.001, k)
        else:
            check(len(diffs) == 9 and all(min(v) > 0.001 for v in diffs), "original seed 8")
    original = base_curve(d[REPLACE])
    check(len(original) == 20, "original curve")
    out["remeasured_vs_original"] = error(
        [
            (abs(a - curves[REPLACE, s][0]), abs(b - curves[REPLACE, s][1]))
            for s, (a, b) in original.items()
        ]
    )
    check(set(map(int, refs["window_seed8"])) == set(WINDOW), "later seed 8 window")
    old = refs["early"][REPLACE] | refs["window_seed8"]
    out["remeasured_vs_later_archive"] = error(
        [
            (abs(a - curves[REPLACE, int(s)][0]), abs(b - curves[REPLACE, int(s)][1]))
            for s, (a, b) in old.items()
        ]
    )
    check(out["remeasured_vs_later_archive"]["max_score"] < 0.001, "later seed 8 scores")
    return out


NEW = {(REPLACE, s) for s in STEPS} | {(DOC4, 10000), (DOC4, 60000)}
MISSING = {(k, 40000) for k in NINE}


def source_check(d, curves, refs):
    windows = primary(d)
    mismatches = {}
    for k, name in refs["summary_models"].items():
        model, _, seed = k.split("/")
        expected = model if seed == "seed1234" else model + "-" + seed
        if expected != name:
            mismatches[k] = name
    check(
        len(refs["summary_models"]) == 108 and mismatches == {REPLACE: "pythia-410m"},
        "model metadata",
    )
    check(set(curves) == {(k, s) for k in d for s in STEPS} - MISSING, "unexpected grid")
    for k, r in d.items():
        base = base_curve(r)
        for s in STEPS:
            if (k, s) in MISSING:
                continue
            rank, score, origin = curves[k, s]
            if (k, s) in NEW:
                check(origin == "remeasured", k)
                continue
            if s in WINDOW:
                check(origin == "window", k)
                if k in windows:
                    check(windows[k][s] == (rank, score), k)
            elif s in base:
                check(origin == "canonical" and base[s] == (rank, score), k)
            else:
                check(origin == "recovered" and tuple(refs["early"][k][str(s)]) == (rank, score), k)
    return {
        "n": len(curves),
        "sources": dict(Counter(v[2] for v in curves.values())),
        "summaries": len(refs["summary_models"]),
        "mismatches": mismatches,
    }


def analyze(folder=HISTORY):
    d = records()
    curves = parse_curves(folder)
    refs = read(folder / "references.json")
    result = {
        "sha256": {
            f: hashlib.sha256((folder / f).read_bytes()).hexdigest()
            for f in ("curves.csv", "references.json")
        },
        "provenance": source_check(d, curves, refs),
        "early": compare_early(d, curves, refs),
        "clean": clean_comparison(d, curves, refs),
    }
    return result


def fresh_values(results):
    values = {}
    for k, s in sorted(NEW):
        name, key = measured_name(k, s)
        row = read(results / f"{name}.json")
        check(row["name"] == name and set(row["values"]) == {key}, name)
        rank, score = row["values"][key]
        with np.load(results / f"{name}.npz", allow_pickle=False) as data:
            matrix = data[key].astype("float64")
            clean = data[key + "_clean"].astype("float64")
            check(matrix.shape == (100, 408) and clean.shape == (100,), name)
            check(np.isfinite(matrix).all() and np.isfinite(clean).all(), name)
            check(
                abs(prompt_batches.erank(matrix) - rank) < 1e-8
                and abs(float(clean.mean()) - score) < 1e-10,
                name,
            )
        values[k, s] = (rank, score, "remeasured")
    return values


def meta_check(refs):
    missing = refs["unavailable"]
    check(
        missing["repo"] == "EleutherAI/pythia-410m-seed9"
        and missing["revision"] == "db4323e5d96ae607d64df2a06154076cda03f5f7"
        and missing["files"]
        == [".gitattributes", "special_tokens_map.json", "tokenizer_config.json"],
        "40k inventory",
    )
    revisions = refs["revisions"]
    check(
        set(revisions) == {measured_name(k, s)[0] for k, s in NEW}
        and all(len(x) == 40 for x in revisions.values()),
        "history revisions",
    )


def export(outputs, folder):
    extra = outputs / "symmetry_completion"
    values, refs = prepare(outputs)
    metadata = read(extra / "meta/410m-9-40000.json")
    refs["unavailable"] = {
        "repo": metadata["id"],
        "revision": metadata["sha"],
        "files": sorted(r["rfilename"] for r in metadata["siblings"]),
    }
    refs["window_seed8"] = {
        str(s): local_value(outputs / "dense_window_20261209" / REPLACE, s) for s in WINDOW
    }
    refs["revisions"] = {}
    for k, s in sorted(NEW):
        name, _ = measured_name(k, s)
        m = read(extra / "meta" / f"{name}.json")
        check(m["id"] == "EleutherAI/pythia-410m-" + k.split("/")[-1], name)
        refs["revisions"][name] = m["sha"]
    meta_check(refs)
    measured = fresh_values(extra / "results")
    check(not values.keys() & measured.keys(), "overlap between repairs and original inputs")
    save(values | measured, refs, folder)
    report = analyze(folder)
    (folder / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def verify(folder=HISTORY, raw=None):
    meta_check(read(folder / "references.json"))
    if raw is not None:
        rows = parse_curves(folder)
        check(all(rows[key] == x for key, x in fresh_values(raw).items()), "raw records")
    report = analyze(folder)
    check(report == read(folder / "summary.json"), "history summary changed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Directory containing the 36 measurement pairs")
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--export", type=Path, metavar="OUTPUTS", help="Rebuild using the complete research archive"
    )
    parser.add_argument(
        "--folder", type=Path, default=HISTORY, help="Folder containing the curves of all runs"
    )
    args = parser.parse_args()
    if args.export:
        export(args.export, args.folder)
    report = verify(args.folder, args.raw)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    print(
        "Verified",
        report["provenance"]["n"],
        "measurements and",
        report["clean"]["after"],
        "clean scores.",
    )


if __name__ == "__main__":
    main()
