"""Check trajectories, set membership, all reverse directions and final-step contrasts.

The two landmarks are the lowest rank (`bottom`) and the first crossing halfway down
(`half`). The first entry into the lowest tenth of the rank range (`low`) is reported as a
sensitivity check.
"""

import argparse
import csv
import hashlib
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.interventions.landmark_plan import (
    B,
    DATA,
    EARLIER,
    FOUR,
    LATE,
    RULES,
    TASKS,
    catalog,
    check,
    inputs,
    key,
    model_name,
    norms_from_matrices,
    parts,
    profile,
    queries,
    save,
    select,
    trim,
)
from src.analysis.pair_bootstrap import Direction, summarize
from src.interventions import bottom_controls


def load(path):
    return json.loads(path.read_text())


def hashes():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(B.iterdir())
        if p.is_file() and p.name != "checksums.json" and not p.name.startswith(".")
    }


def verify_measurements(jobs, raw=None):
    scores = load(B / "scores.json")
    check(set(jobs) == set(scores), "checkpoint coverage")
    for r, targets in jobs.items():
        saved = scores[r]
        check(set(saved) == set(targets), r)
        if raw:
            p = raw / ("joint-" + r)
            item = load(raw / ("joint-" + r + ".json"))
            check(item["name"] == r and item["values"] == saved, r)
            with np.load(raw / (p.name + ".npz"), allow_pickle=False) as z:
                check(set(z.files) == set(targets), r)
                for k, labels in targets.items():
                    x = z[k]
                    check(x.shape == (len(labels), 100) and np.isfinite(x).all(), (r, k))
                    check(
                        np.array_equal(
                            x.mean(axis=1, dtype="float64"), [saved[k][v] for v in labels]
                        ),
                        (r, k),
                    )
        for k, labels in targets.items():
            check(
                set(labels) == set(saved[k])
                and abs(saved[k][""]) > 0
                and np.isfinite(list(saved[k].values())).all(),
                (r, k),
            )
    return scores


def diff(raw, a, b):
    return (raw[b] - raw[a]) / abs(raw[""])


def row(r, t, u, whole, unique=None):
    return Direction(r, t, u, whole, whole if unique is None else unique)


def describe(rows, metric="unique"):
    if not rows:
        return {"n": 0, "runs": 0, "estimate": None, "interval": None}
    ks = {x.key for x in rows}
    check(
        len(rows) == len(ks) and all((r, u, t) in ks for r, t, u in ks),
        "incomplete reciprocal comparison",
    )
    s = summarize(rows, single=True)
    return {"n": len(rows), "runs": s["runs"], **s[metric]}


def panel_result(runs, batch, choices, sc):
    """Final-step contrasts for the ordered task pairs whose selections precede the final step.

    Returns the summary and, for each pair with different selections, the contrast of the
    whole sets and of the components unique to each set.
    """
    final = LATE[-1]
    groups = defaultdict(list)
    changes = {}
    for r, targets in runs.items():
        for t, u in itertools.combinations(choices, 2):
            left, right = targets[t], targets[u]
            if max(left["step"], right["step"]) >= final:
                continue
            x, y = left["top"], right["top"]
            a, b = set(x), set(y)
            check(len(a) == len(b) == len(catalog(r)) // 40 and a | b <= set(catalog(r)), r)
            exact = trim(r, x, y, "layer")
            for j, (target, source) in enumerate([(t, u), (u, t)]):
                own, other = (a, b) if j == 0 else (b, a)
                raw = sc[model_name(r, final)][batch + "_" + target]
                z = diff(raw, key(own), key(other))
                groups["all"].append(row(r, target, source, z))
                if a == b:
                    continue
                value = diff(raw, key(own - other), key(other - own))
                changes[(r, target, source)] = (z, value)
                groups["different"].append(row(r, target, source, z, value))
                if exact[j]:
                    A, C = parts(exact[j]), parts(exact[1 - j])
                    check(
                        A <= own - other
                        and C <= other - own
                        and profile(r, A, "layer") == profile(r, C, "layer"),
                        r,
                    )
                    groups["exact_subset"].append(
                        row(r, target, source, diff(raw, exact[j], exact[1 - j]))
                    )
    result = {
        "different": describe(groups["different"]),
        "whole_different": describe(groups["different"], "whole"),
        # Pairs whose unique components can be trimmed to the same layers on both sides.
        "exact_subset": describe(groups["exact_subset"]),
        "identical": len(groups["all"]) - len(groups["different"]),
    }
    return result, changes


def paired_shift(left, right):
    rows = []
    for k in sorted(left.keys() & right.keys()):
        x, y = left[k], right[k]
        rows.append(row(*k, y[0] - x[0], y[1] - x[1]))
    return describe(rows)


def reference_check(plan, sc):
    original = list(csv.DictReader(open(DATA / "cross_task_ablation/scores.csv")))
    targets = {
        (r["run"], r["target"], int(r["step"])): r for r in original if r["target"] == r["source"]
    }
    errors = defaultdict(list)
    for x in original:
        r, t, u, s = x["run"], x["target"], x["source"], int(x["step"])
        if t == u:
            continue
        rec = plan["primary"][EARLIER][r]
        if s <= max(rec[t]["step"], rec[u]["step"]):
            continue
        v = sc[model_name(r, s)]["py0_" + t]
        check(x["key"] == key(rec[u]["top"]), r)
        clean = float(x["clean"])
        own = targets[r, t, s]
        check(clean == float(own["clean"]) and own["key"] == key(rec[t]["top"]), r)
        for metric, vv, ww in [
            ("clean", v[""], clean),
            ("cross", v[x["key"]], float(x["score"])),
            ("own", v[own["key"]], float(own["score"])),
        ]:
            errors[metric].append(abs(vv - ww))
    maximum = {k: max(x) for k, x in errors.items()}
    check(len(errors["cross"]) == 3248, "scores of the first implementation")
    check(max(maximum.values()) < 0.001, maximum)
    return {"post": len(errors["cross"]), "max_abs_difference": maximum}


def validate_inputs(jobs, sc):
    batches = load(DATA / "prompt_batches/batches.json")
    for task in FOUR:
        x, y = [batches[name][task] for name in ("py0", "py3")]
        check(
            len(x) == len(y) == 100
            and not {tuple(r["clean_tokens"]) for r in x} & {tuple(r["clean_tokens"]) for r in y},
            task,
        )
    meta = load(B / "checkpoints.json")
    check(
        set(meta) == set(jobs) | set((B / "curve_checkpoints.txt").read_text().split()),
        "checkpoint pin coverage",
    )
    from src.interventions.checkpoints import repo_tag

    for n, m in meta.items():
        check(m["id"] == repo_tag(n)[0] and len(m["sha"]) == 40, n)
    refs = load(DATA / "prompt_batches/checkpoints.json")
    check(
        all(refs[k]["sha"] == m["sha"] for k, m in meta.items() if k in refs),
        "model revision changed",
    )
    internal = []
    for rec in csv.DictReader(open(DATA / "coverage/curves.csv")):
        m, t, s = rec["id"].split("/")
        step = int(rec["step"])
        if step in LATE:
            v = sc[model_name(m[7:] + "-" + s[4:], step)]["py0_" + t]
            internal.append(abs(v[""] - float(rec["performance"])))
    check(len(internal) == 1050 and max(internal) < 0.001, "clean scores against the curves")


def changed(first, second):
    chosen = [(first[r][t], second[r][t]) for r in first for t in TASKS]
    return {
        "step_changed": sum(a["step"] != b["step"] for a, b in chosen),
        "set_changed": sum(set(a["top"]) != set(b["top"]) for a, b in chosen),
        "replaced": sum(len(set(a["top"]) - set(b["top"])) for a, b in chosen),
    }


def partition(bottom, half):
    def subset(items, ks):
        return describe([row(*k, items[k][1]) for k in sorted(ks)])

    overlap = bottom.keys() & half.keys()
    return {
        "bottom_only": subset(bottom, bottom.keys() - half.keys()),
        "half_only": subset(half, half.keys() - bottom.keys()),
        "shared_bottom": subset(bottom, overlap),
        "shared_half": subset(half, overlap),
    }


def analyze(plan, scores):
    """Contrasts of the complete runs for the selections at the two landmarks."""
    units = plan["primary"]
    batches = [("five", "py0", TASKS), ("four", "py0", FOUR), ("fresh", "py3", FOUR)]
    result, deltas = {}, {}
    for rule in RULES:
        result[rule] = {}
        for label, batch, tasks in batches:
            result[rule][label], deltas[rule, label] = panel_result(units[rule], batch, tasks, scores)
        check(deltas[rule, "four"].keys() == deltas[rule, "fresh"].keys(), "prompt pairing")
    bottom, half = deltas["bottom", "five"], deltas["half", "five"]
    result["half_minus_bottom"] = {
        "five": {"different": paired_shift(bottom, half), "support": partition(bottom, half)}
    }
    result["selection"] = changed(units["bottom"], units["half"])
    # The same comparison between the lowest rank and its first entry into the lowest tenth.
    result["earlier_selection"] = changed(units["bottom"], units[EARLIER])
    return {"primary": result}


def export(raw, results):
    curves = inputs()
    norms = norms_from_matrices(curves, raw, results)
    plan = select(curves, norms)
    controls = bottom_controls.build(plan)
    jobs = queries(plan, bottom_controls.queries(controls))
    save(B / "norms.json", norms)
    save(B / "selections.json", plan)
    save(B / "controls.json", controls)
    save(B / "queries.json", jobs)
    save(B / "scores.json", {r: load(results / ("joint-" + r + ".json"))["values"] for r in jobs})
    report = verify(results, raw, export=True)
    (B / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    save(B / "checksums.json", hashes())
    return report


def verify(raw=None, matrices=None, export=False):
    if not export:
        check(hashes() == load(B / "checksums.json"), "hashes of the landmark files")
    curves = inputs()
    norms = load(B / "norms.json")
    if matrices is not None:
        check(raw is not None, "supply both raw and matrix roots")
        rebuilt = norms_from_matrices(curves, matrices, raw)
        check(
            rebuilt.keys() == norms.keys()
            and all(np.allclose(x, norms[k], rtol=2e-6, atol=1e-6) for k, x in rebuilt.items()),
            "selected matrix norms",
        )
    plan = select(curves, norms)
    check(plan == load(B / "selections.json"), "selection rule")
    controls = bottom_controls.build(plan)
    check(controls == load(B / "controls.json"), "control sets")
    jobs = queries(plan, bottom_controls.queries(controls))
    check(jobs == load(B / "queries.json"), "intervention plan")
    sc = verify_measurements(jobs, raw)
    validate_inputs(jobs, sc)
    result = analyze(plan, sc)
    from src.analysis import layer_omissions

    result["layer_omissions"] = layer_omissions.verify()
    result["checks"] = reference_check(plan, sc)
    if not export:
        check(result == load(B / "summary.json"), "landmark summary drift")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, help="Balanced results directory with per-prompt arrays")
    p.add_argument("--matrices", type=Path, help="Directory of the per-prompt effect matrices")
    p.add_argument(
        "--export", action="store_true", help="Regenerate compact records from raw evidence"
    )
    args = p.parse_args()
    if args.export:
        check(args.raw and args.matrices, "supply both data roots")
    z = export(args.matrices, args.raw) if args.export else verify(args.raw, args.matrices)
    print(z["checks"])
    for rule in RULES:
        g = z["primary"][rule]["five"]
        print(rule, [(k, g[k]["n"], g[k]["estimate"]) for k in ["different", "whole_different"]])
