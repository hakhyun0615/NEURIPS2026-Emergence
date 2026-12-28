"""Compare omission of one column per layer, balancing the inclusion of every head."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results"
STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
SIZES = {"70m": (6, 8), "160m": (12, 12), "410m": (24, 16)}
OUT = DATA / "diagnostics" / "layer_omissions.json"
GROUPS = ["early", "late", "all"]


def check(cond, label):
    if not cond:
        raise ValueError(label)


def omissions(name):
    size, task, seed = name.split("/")
    layers, heads = SIZES[size[7:]]
    rng = np.random.default_rng([20261223, int(size[7:-1]), int(seed[4:])])
    picks = (
        np.stack([rng.permutation(heads) for _ in range(layers)], axis=1)
        + np.arange(layers) * heads
    )
    check(np.array_equal(np.sort(picks.ravel()), np.arange(layers * heads)), name)
    for side, ids in zip(
        GROUPS,
        [np.arange(layers // 3), np.arange(layers - layers // 3, layers), np.arange(layers)],
        strict=True,
    ):
        yield side, "mlps", layers * heads + ids
        for j, p in enumerate(picks):
            yield side, str(j), p[ids]


def erank(x):
    d = np.linalg.svd(x.astype("float64"), compute_uv=False)
    p = d[d > 1e-12] / d[d > 1e-12].sum()
    return float(np.exp(-p @ np.log(p)))


def compute(raw):
    d = {}
    for r in csv.DictReader(open(DATA / "diagnostics/drops_without_columns.csv")):
        name = r["id"]
        folders = [
            raw / base / name
            for base in [
                "polypythias",
                "early_tables_20261210",
                "early_tables_20261210b",
                "revision_20261106/component_matrices",
            ]
        ]
        folder = next(f for f in folders if all((f / f"step{s}_P.npy").is_file() for s in STEPS))
        arr = [np.load(folder / f"step{s}_P.npy", allow_pickle=False) for s in STEPS]
        d[name] = {}
        for side, j, ids in omissions(name):
            d[name].setdefault(side, {})[j] = [erank(np.delete(a, ids, axis=1)) for a in arr]
    return d


def first_drop(seq):
    threshold = sum(seq[:3]) / 3 * 0.9
    return next((s for s, v in zip(STEPS[4:], seq[4:]) if v <= threshold), None)


def verify(raw=None):
    d = json.loads(OUT.read_text())
    if raw:
        rebuilt = compute(raw)
        check(
            all(
                np.allclose(rebuilt[k][side][j], s, atol=1e-7, rtol=1e-8)
                for k, q in d.items()
                for side, g in q.items()
                for j, s in g.items()
            ),
            "drop spectra",
        )
    sums = {k: {"mlps": Counter(), "heads": Counter()} for k in GROUPS}
    rows = {r["id"]: r for r in csv.DictReader(open(DATA / "diagnostics/drops_without_columns.csv"))}
    check(len(d) == 140 and d.keys() == rows.keys(), "trajectory coverage")
    for k, r in rows.items():
        base = int(float(r["nothing"]))
        check(set(d[k]) == set(GROUPS), "layer ranges")
        for side, j, _ in omissions(k):
            v = d[k][side][j]
            check(len(v) == len(STEPS) and np.isfinite(v).all(), "grid")
            step = first_drop(v)
            if j == "mlps":
                old = r[side + "_mlps"]
                check(step == (int(float(old)) if old else None), k)
            name = (
                "never"
                if step is None
                else "earlier"
                if step < base
                else "later"
                if step > base
                else "same"
            )
            sums[side]["mlps" if j == "mlps" else "heads"][name] += (
                1 if j == "mlps" else 1 / (len(d[k][side]) - 1)
            )
    return {
        k: {z: {m: round(n, 6) for m, n in vals.items()} for z, vals in q.items()}
        for k, q in sums.items()
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        OUT.write_text(json.dumps(compute(Path(sys.argv[1])), separators=(",", ":")) + "\n")
    print(verify())
