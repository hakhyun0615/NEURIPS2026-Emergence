"""Summarize the saved checks on initialization, depth and the induction cue in three runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.analysis.step_zero_sets import SHAPES, TASKS, draw_controls, inventory, stratum

DATA = ROOT / "results/pilot"
FINAL = 143000
STEPS = (0, 512, 1000, FINAL)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def part_set(parts):
    return frozenset(map(tuple, parts))


def validate_alternatives(size, selected, alternatives):
    def levels(parts):
        return Counter(stratum(size, p) for p in parts)

    valid = set(inventory(size))
    reference = part_set(selected)
    seen = {reference}
    overlaps = []
    for parts in alternatives:
        other = part_set(parts)
        require(other <= valid and other not in seen, "Invalid, unchanged or duplicate control set")
        require(
            len(other) == len(parts) and levels(reference) == levels(other), "Composition mismatch"
        )
        overlaps.append(len(reference & other))
        seen.add(other)
    require(0 < len(overlaps) <= 5, "Expected one to five depth controls")
    return overlaps


def selection_summary():
    import numpy as np

    records = [
        json.loads(line)
        for line in (ROOT / "results/cross_task_ablation/ablations.jsonl").read_text().splitlines()
    ]
    sources = {(r["size"], r["seed"]): r for r in records}
    cases = list(map(json.loads, (DATA / "step_zero_sets.jsonl").read_text().splitlines()))
    plans = {r["id"]: r for r in cases}
    require(len(sources) == 30 and len(plans) == len(cases) == 150, "Incomplete selection panel")
    primary = {
        t["id"]
        for t in json.loads((ROOT / "results/trajectories.json").read_text())["trajectories"]
        if t["complete"]
    }
    counts = Counter()
    for (size, seed), record in sources.items():
        for task in TASKS:
            name = f"{size}/{task}/seed{seed}"
            item = plans[name]
            selected = record["selection"][task]["components"]
            left, right = part_set(item["initial"]), part_set(selected)
            require(
                len(left) == len(right) == int(len(inventory(size)) * 0.025)
                and left <= set(inventory(size)),
                name,
            )
            norms = np.asarray(item["column_norms"], dtype=np.float32)
            parts = inventory(size)
            require(norms.shape == (len(parts),) and np.isfinite(norms).all(), name + " norms")
            rank = np.argsort(norms)[-len(right) :][::-1]
            require(
                [parts[i] for i in rank] == list(map(tuple, item["initial"])),
                name + " initialization rank",
            )
            overlaps = validate_alternatives(size, selected, item["depth"])
            rng = np.random.default_rng([0, list(SHAPES).index(size), seed, TASKS.index(task)])
            expected = draw_controls(size, selected, rng)
            require(
                list(map(part_set, expected)) == list(map(part_set, item["depth"])), name + " draws"
            )
            counts["cases"] += 1
            counts["identical"] += int(left == right)
            counts["identical_complete"] += int(left == right and name in primary)
            counts["shared"] += len(left & right)
            counts["entries"] += len(right)
            counts["first_mlp"] += int(("mlp", 0, -1) in left)
            counts["first_mlp_top"] += int(item["initial"][0] == ["mlp", 0, -1])
            counts["alternatives"] += len(overlaps)
    return dict(counts), sources, plans


def describe(rows):
    summary = {"conditions": len(rows), "identical": sum(row["identical"] for row in rows)}
    for field in ("selected", "initial", "depth", "random"):
        vals = [r[field] for r in rows]
        summary[field] = {"mean": mean(vals), "median": median(vals)}
    for field in ("depth", "initial", "random"):
        summary["selected_larger_than_" + field] = sum(r["selected"] > r[field] for r in rows)
    return summary


def summarise(folder=DATA):
    counts, records, plans = selection_summary()
    checkpoints = json.loads((DATA / "checkpoints.json").read_text())
    rows = []
    cues = {}
    errors = []
    for size in SHAPES:
        run = records[size, 1234]
        info = {}
        for step in STEPS:
            rec = json.loads((folder / f"{size}-{step}.json").read_text())
            require(
                (rec["model"], rec["step"], rec["training_seed"], rec["prompts"])
                == (size, step, 1234, 100),
                "Run mismatch",
            )
            require(
                rec["sha256"] == checkpoints[f"{size}-{step}"]["pytorch_model.bin"],
                "Checkpoint mismatch",
            )
            c = rec["cue"]
            info[step] = {
                "layer": c["layer"],
                "head": c["head"],
                "attention_gap": c["attention_clean"] - c["attention_changed"],
                "peer_gap": c["layer_peers_gap"],
                "positive_prompts": c["positive_prompts"],
                "score_gap": c["score_gap"],
            }
            if step == FINAL:
                info[step].update(
                    selected_drop=c["score_gap"] - c["selected_gap"],
                    neighbor_drop=c["score_gap"] - c["neighbor_gap"],
                )
        require(
            len({(c["layer"], c["head"]) for c in info.values()}) == 1,
            "Head varies across checkpoints",
        )
        cues[size] = info
        for task in TASKS:
            key = f"{size}/{task}/seed1234"
            plan = plans[key]
            original = run["evaluations"][str(FINAL)][task]
            chosen = run["selection"][task]["components"]
            overlap = validate_alternatives(size, chosen, plan["depth"])
            item = rec["tasks"][task]
            require(len(item["depth"]) == len(overlap), key + " draw count")
            errors.extend(
                [
                    abs(item["clean"] - original["clean"]),
                    abs(item["selected"] - original["full"][task]),
                ]
            )
            require(
                abs(item["clean"]) > 1e-9 and abs(original["clean"]) > 1e-9, key + " denominator"
            )

            def drop(score, clean=item["clean"]):
                return (clean - score) / abs(clean)

            same = part_set(chosen) == part_set(plan["initial"])
            if same:
                require(
                    item["initial"] == item["selected"],
                    key + " inconsistent scores for identical sets",
                )
            rows.append(
                dict(
                    size=size,
                    task=task,
                    identical=same,
                    selected=drop(item["selected"]),
                    initial=drop(item["initial"]),
                    depth=drop(mean(item["depth"])),
                    random=drop(mean(original["control"]), original["clean"]),
                    overlaps=overlap,
                    k=len(chosen),
                )
            )
    require(
        len(errors) == 30 and all(math.isfinite(e) and e <= 1e-3 for e in errors),
        "Stored clean/selected scores differ",
    )
    return {
        "selection": counts,
        "all": describe(rows),
        "distinct": describe([r for r in rows if not r["identical"]]),
        "by_size": {s: describe([r for r in rows if r["size"] == s]) for s in SHAPES},
        "max_reference_delta": max(errors),
        "cue": cues,
        "conditions": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=DATA, help="Directory containing the twelve measurement files"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.input == DATA:
        hashes = json.loads((DATA / "checksums.json").read_text())
        for filename, digest in hashes.items():
            require(hashlib.sha256((DATA / filename).read_bytes()).hexdigest() == digest, filename)
    r = summarise(args.input)
    if args.json:
        print(json.dumps(r, indent=2, allow_nan=False))
        return
    s = r["selection"]
    print(
        f"Identical initialization and threshold sets: {s['identical']}/{s['cases']} ({s['shared']}/{s['entries']} shared entries)"
    )
    print(
        "Final checkpoint, original training seed. Relative decreases averaged over task and model size."
    )
    print("                           n    Selected     Initial       Depth     Original random")
    for label, summary in [
        ("All", r["all"]),
        ("Different sets only", r["distinct"]),
        *r["by_size"].items(),
    ]:
        print(
            f"{label:<23s} {summary['conditions']:3d}"
            + "".join(
                f"{summary[k]['mean']:12.3f}" for k in ("selected", "initial", "depth", "random")
            )
        )
    print(
        "Medians across the 15 conditions          "
        + "  ".join(
            f"{field} {r['all'][field]['median']:.3f}"
            for field in ("selected", "initial", "depth", "random")
        )
    )
    overlaps = [n for row in r["conditions"] for n in row["overlaps"]]
    print(f"Depth controls sharing selected parts: {sum(n > 0 for n in overlaps)}/{len(overlaps)}")
    print(f"Maximum absolute change from the 30 reference scores: {r['max_reference_delta']:.6g}")
    print(
        "Induction: held-out attention difference on the successor under repeated vs. changed cue"
    )
    print(
        "Model                Head       Step 0     512    1000    143000   Score gap reduction after head ablation"
    )
    for size, info in r["cue"].items():
        c = info[FINAL]
        print(
            f"{size:<17s} L{c['layer']}H{c['head']}   "
            + "".join(f"{info[s]['attention_gap']:9.4f}" for s in STEPS)
            + f"   {c['selected_drop']:.3f}"
        )


if __name__ == "__main__":
    main()
