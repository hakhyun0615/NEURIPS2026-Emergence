"""Construct fixed selections and bidirectional joint interventions at the rank landmarks.

`bottom` selects at the checkpoint with the lowest rank and `half` at the checkpoint nearest
to the first crossing halfway from the baseline to that minimum. `low` selects at the
checkpoint nearest to the first entry into the lowest tenth of the range, as a sensitivity
check.
"""

import csv
import itertools
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.interventions.checkpoints import check, PY_STEPS
from src.interventions.matched_draws import key, parts as parts

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results"
B = DATA / "landmark_selections"
TASKS = ("sva4", "induction", "ioi", "factual", "docstring")
FOUR = tuple(t for t in TASKS if t != "factual")
LATE = [10000, 20000, 60000, 80000, 100000, 120000, 143000]
SHAPE = {"70m": (6, 8), "160m": (12, 12), "410m": (24, 16)}
PANELS = ("primary", "common", "full")
RULES = ("bottom", "half")
EARLIER = "low"
EVERY_RULE = (*RULES, EARLIER)


def config(r):
    return SHAPE[r.split("-")[0]]


def catalog(r):
    n, h = config(r)
    return [f"h{i}.{j}" for i in range(n) for j in range(h)] + [f"m{i}" for i in range(n)]


def model_name(r, step):
    return r if step == 143000 else f"{r}-{step}"


def inputs(file=None):
    curves = defaultdict(dict)
    records = csv.DictReader(open(file or DATA / "coverage/curves.csv"))
    for row in records:
        m, t, s = row["id"].split("/")
        r = m[7:] + "-" + s[4:]
        curves[r, t][int(row["step"])] = (float(row["erank"]), row["origin"], row["id"])
    return curves


def schedule(curves, partial=False):
    runs = json.loads((DATA / "landmark_selections/complete_runs.json").read_text())
    for panel in PANELS:
        for r in sorted({r for r, t in curves}):
            if (panel == "primary" and r not in runs) or (panel == "full" and r == "410m-9"):
                continue
            if partial and r == "410m-8":
                continue
            steps = [s for s in PY_STEPS if s != 40000] if panel == "common" else PY_STEPS
            for rule in EVERY_RULE:
                chosen = {}
                for t in TASKS:
                    curve = curves[r, t]
                    check(set(steps) <= curve.keys(), (r, t, set(steps) - curve.keys()))
                    a = [curve[s][0] for s in steps]
                    if rule == "bottom":
                        chosen[t] = steps[a.index(min(a))]
                        continue
                    level = (
                        (sum(a[:3]) / 3 + min(a)) / 2
                        if rule == "half"
                        else min(a) + 0.1 * (max(a) - min(a))
                    )
                    j = next(i for i, x in enumerate(a) if x <= level)
                    time = steps[j]
                    if j:
                        frac = (a[j - 1] - level) / (a[j - 1] - a[j])
                        lo = steps[j - 1]
                        time = lo * (time / lo) ** frac if lo else time * frac
                    chosen[t] = min(steps, key=lambda s: abs(s - time))
                yield panel, rule, r, chosen


def norms_from_matrices(curves, raw, new, partial=False):
    norms = {}
    for panel, rule, r, chosen in schedule(curves, partial):
        for t, s in chosen.items():
            i = f"{r}/{t}/{s}"
            if i in norms:
                continue
            rank, origin, ident = curves[r, t][s]
            if origin == "remeasured":
                with np.load(new / (model_name(r, s) + ".npz")) as f:
                    x = f["py0_" + t]
            else:
                folders = (
                    ["dense_window_20261209"]
                    if 1000 <= s <= 9000
                    else [
                        "polypythias",
                        "early_tables_20261210",
                        "early_tables_20261210b",
                        "revision_20261106/component_matrices",
                    ]
                )
                paths = [
                    base / k / ident / f"step{s}_P.npy"
                    for base in (raw / "historical", new / "historical")
                    for k in folders
                ]
                # Matrices that were not archived and were measured again on 27 December 2026.
                paths.append(new / "matrices" / f"{r}-{s}_{t}.npy")
                path = next((p for p in paths if p.is_file()), None)
                check(path is not None, ("missing", i))
                x = np.load(path, allow_pickle=False)
            check(x.shape == (100, len(catalog(r))), i)
            d = np.linalg.svd(x.astype(float), compute_uv=False)
            p = d[d > 1e-12] / d[d > 1e-12].sum()
            check(
                abs(np.exp(-p @ np.log(p)) - rank) < 0.001, (i, path, rank, np.exp(-p @ np.log(p)))
            )
            norms[i] = np.linalg.norm(x, axis=0).tolist()
    return norms


def select(curves, norms, partial=False):
    out = {}
    for panel, rule, r, chosen in schedule(curves, partial):
        tasks = {}
        for t, s in chosen.items():
            names = catalog(r)
            w = norms[f"{r}/{t}/{s}"]
            check(len(w) == len(names) and np.isfinite(w).all(), (r, t, s))
            k = len(names) // 40
            ids = np.argsort(np.asarray(w))[-k:][::-1]
            tasks[t] = {"step": s, "top": [names[i] for i in ids]}
        out.setdefault(panel, {}).setdefault(rule, {})[r] = tasks
    return out


def cell(run, x, mode="depth"):
    layer = int(x[1:].split(".")[0])
    return (x[0], {"depth": 3 * layer // config(run)[0], "layer": layer, "type": 0}[mode])


def profile(run, a, mode="depth"):
    return Counter(cell(run, x, mode) for x in a)


def trim(run, a, b, mode):
    left, right = set(a) - set(b), set(b) - set(a)
    target = profile(run, left, mode) & profile(run, right, mode)

    def keep(order, unique):
        remain = target.copy()
        items = set()
        for x in order:
            c = cell(run, x, mode)
            if x in unique and remain[c] > 0:
                items.add(x)
                remain[c] -= 1
        check(profile(run, items, mode) == target, run)
        return key(items)

    return keep(a, left), keep(b, right)


def balanced_draw(run, a, b):
    pool = set(catalog(run)) - (a | b)

    def groups(x):
        return [
            (sorted(p for p in pool if cell(run, p) == c), n)
            for c, n in sorted(profile(run, x).items())
        ]

    def capacity(g):
        return math.prod(math.comb(len(items), n) for items, n in g)

    ga, gb = groups(a - b), groups(b - a)
    n = min(5, capacity(ga), capacity(gb))
    if not n:
        return [], []

    def draw(g):
        rng = random.Random("|".join(["balanced-20261223", run, *sorted((key(a), key(b))), str(g)]))
        choices = set()
        while len(choices) < n:
            choices.add(key(set.union(*(set(rng.sample(items, k)) for items, k in g))))
        return sorted(choices)

    return draw(ga), draw(gb)


def queries(plan, *lists):
    """Component sets per checkpoint and prompt batch, with any further lists merged in."""
    jobs = defaultdict(lambda: defaultdict(set))
    for extra in lists:
        for name, groups in extra.items():
            for batch, items in groups.items():
                jobs[name][batch].update(["", *items])
    steps, batches = LATE, [("py0", TASKS), ("py3", FOUR)]
    for panel, tests in plan.items():
        for rule, units in tests.items():
            for r, tasks in units.items():
                for t, u in itertools.combinations(TASKS, 2):
                    x, y = tasks[t], tasks[u]
                    a, b = map(set, (x["top"], y["top"]))
                    selected = max(x["step"], y["step"])
                    ab, ba = balanced_draw(r, a, b) if a != b else ([], [])
                    trimmed = [trim(r, x["top"], y["top"], m) for m in ("depth", "layer")]
                    for batch, valid in batches:
                        if t not in valid or u not in valid:
                            continue
                        for s in steps:
                            final = s == steps[-1]
                            if not final and batch == "py3":
                                continue
                            if s <= selected:
                                continue
                            q = jobs[model_name(r, s)]
                            for task, draws in [(t, ab), (u, ba)]:
                                items = q[batch + "_" + task]
                                items.update(["", key(a), key(b)])
                                if final and a != b:
                                    items.update([key(a - b), key(b - a), *draws])
                                    for pair in trimmed:
                                        items.update(pair)
    return {r: {k: sorted(v) for k, v in sorted(g.items())} for r, g in sorted(jobs.items())}


def save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    raw, new, dst = map(Path, sys.argv[1:4])
    curves = inputs()
    dst.mkdir(parents=True, exist_ok=True)
    norms = norms_from_matrices(curves, raw, new)
    plan = select(curves, norms)
    from src.interventions import bottom_controls

    controls = bottom_controls.build(plan)
    save(dst / "norms.json", norms)
    save(dst / "selections.json", plan)
    save(dst / "controls.json", controls)
    save(dst / "queries.json", queries(plan, bottom_controls.queries(controls)))
