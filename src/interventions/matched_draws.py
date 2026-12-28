"""Control the intersection exactly and match type and depth of each replacement."""

import itertools
import math
import random
import sys
from collections import Counter
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.interventions.checkpoints import check


def parts(s):
    return set(s.split(",")) if s else set()


def key(xs):
    return ",".join(sorted(xs, key=lambda s: (s[0], *map(int, s[1:].split(".")))))


def draw(run, a, b, mode):
    n, h = {"70m": (6, 8), "160m": (12, 12), "410m": (24, 16)}[run.split("-")[0]]

    def cell(p):
        return p[0], 3 * int(p[1:].split(".")[0]) // n

    def profile(x):
        return Counter(map(cell, x))

    all_parts = {f"h{i}.{j}" for i in range(n) for j in range(h)} | {f"m{i}" for i in range(n)}
    target = a - b
    pool = all_parts - (a | b if mode == "both" else a)
    groups = [
        (sorted(p for p in pool if cell(p) == c), k) for c, k in sorted(profile(target).items())
    ]
    total = math.prod(math.comb(len(g), k) for g, k in groups)
    if not total:
        return [], 0
    rng = random.Random("|".join(["20261223", run, mode, key(a), key(b)]))
    draws = set()
    while len(draws) < min(5, total):
        selected = set().union(*(rng.sample(g, k) for g, k in groups))
        check(profile(selected) == profile(target) and not selected & a, run)
        if mode == "both":
            check(not selected & b, "overlap")
        draws.add(key(selected))
    return sorted(draws), total


def build(plan):
    out = {}
    for run, v in plan.items():
        if not v["complete"]:
            continue
        selected = {t: parts(r["aligned"]["selected"]) for t, r in v["tasks"].items()}
        out[run] = []
        for t, s in itertools.permutations(selected, 2):
            a, b = selected[t], selected[s]
            if a == b:
                continue
            for mode in ["both", "target"]:
                draws, space = draw(run, a, b, mode)
                out[run].append(
                    dict(
                        target=t,
                        source=s,
                        mode=mode,
                        own=key(a),
                        common=key(a & b),
                        unique=key(a - b),
                        alternatives=space,
                        control=draws,
                        full=[key((a & b) | parts(x)) for x in draws],
                    )
                )
    return out
