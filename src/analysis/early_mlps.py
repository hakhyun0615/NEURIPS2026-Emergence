"""Are the early MLPs finished when the effective rank reaches its early trough?

The measurement in src/experiments/early_mlp_completion.py covers every Pythia run
(three sizes, ten seeds) at the 34 checkpoints of the manuscript grid. For the MLPs of
the first third of the layers this summary reports, by training step,

- how far their weights are from the initial weights on the way to the final ones,
- how similar their outputs on the task prompts are to those of the final model (CKA),
- what share of its score the final model keeps when it receives these MLPs from the
  checkpoint, with the MLPs of the last third and the attention blocks of the first
  third as controls,

and the next-token loss on a fixed text sample with the full context, with only the
previous token and with no context. Medians are taken over runs.

Run without arguments to check the bundled summary, or with `--json` to print it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "results/early_mlp"
EVIDENCE = ROOT / "paper/source/evidence/early_mlps.json"
TASKS = ("sva4", "induction", "ioi", "factual", "docstring")
SIZES = ("70m", "160m", "410m")
STEPS = (0, 64, 128, 256, 512, 1000, 10000, 100000, 143000)
GROUPS = ("early_mlps", "late_mlps", "early_attention")
# A transplant is judged only where the final model solves the task.
SOLVED = 1.0
# Step at which most rank curves are at their early trough.
TROUGH = 128


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load():
    runs = {}
    for path in sorted(DATA.glob("*.json")):
        data = json.loads(path.read_text())
        check(data["run"] == path.stem, path.name)
        data["by_step"] = {r["step"]: r for r in data["records"]}
        runs[data["run"]] = data
    check(len(runs) == 30 and Counter(r.split("-")[0] for r in runs) == dict.fromkeys(SIZES, 10), "runs")
    return runs


def median(values):
    values = [v for v in values if v is not None]
    return round(float(np.median(values)), 6) if values else None


def state(run, step):
    """Weights and outputs of one run at one step. None for a missing checkpoint."""
    record = run["by_step"].get(step)
    if record is None:
        return None
    early = run["early_layers"]
    rest = [l for l in range(run["layers"]) if l not in early]
    progress = record["progress"]
    return {
        "early_mlps": float(np.mean([progress[f"mlp{l}"] for l in early])),
        "other_mlps": float(np.mean([progress[f"mlp{l}"] for l in rest])),
        "attention": float(np.mean([progress[f"att{l}"] for l in range(run["layers"])])),
        "cka": float(np.mean([record["cka"][t][str(l)] for t in TASKS for l in early])),
        **record["text"],
    }


def kept(run, step, group, task):
    """Share of the final score that the final model keeps with a block taken from the step."""
    record = run["by_step"].get(step)
    if record is None or run["final_scores"][task] <= SOLVED:
        return None
    return record["into_final"][group][task] / run["final_scores"][task]


def summary(runs):
    fields = ("early_mlps", "other_mlps", "attention", "cka", "full", "previous_token", "no_context")
    by_step = {}
    for step in STEPS:
        states = [s for s in (state(run, step) for run in runs) if s is not None]
        shares = {
            group: [
                # One value per run: the mean over the tasks that its final model solves.
                float(np.mean(v))
                for v in ([x for x in (kept(run, step, group, t) for t in TASKS) if x is not None] for run in runs)
                if v
            ]
            for group in GROUPS
        }
        by_step[str(step)] = {
            "runs": len(states),
            **{f: median(s[f] for s in states) for f in fields},
            **{"kept_" + g: median(shares[g]) for g in GROUPS},
        }
    return by_step


def first_step(run, test):
    """First step of the grid at which a test on the record holds."""
    for record in run["records"]:
        if test(record):
            return record["step"]
    return None


def analyze():
    runs = load()
    every = list(runs.values())
    lowest = {
        name: min(run["records"], key=lambda r: r["text"]["no_context"])["step"] for name, run in runs.items()
    }
    # First step at which the loss with one token of context is within 5% of its lowest value.
    settled = {}
    for name, run in runs.items():
        floor = min(r["text"]["previous_token"] for r in run["records"])
        settled[name] = first_step(run, lambda r: r["text"]["previous_token"] <= 1.05 * floor)
    # First step from which the final model keeps half of each solved task's score with the early
    # MLPs of every later checkpoint, and first step at which it keeps half at all. The two differ
    # when the share reaches a half and falls below it again.
    half, reached = Counter(), Counter()
    trough = {t: Counter() for t in TASKS}
    for run in every:
        for task in TASKS:
            if run["final_scores"][task] <= SOLVED:
                continue
            steps = [r["step"] for r in run["records"]]
            good = [kept(run, s, "early_mlps", task) >= 0.5 for s in steps]
            first = next(s for k, s in enumerate(steps) if all(good[k:]))
            half[first] += 1
            reached[next(s for s, g in zip(steps, good) if g)] += 1
            trough[task]["n"] += 1
            trough[task]["half"] += kept(run, TROUGH, "early_mlps", task) >= 0.5
    report = {
        "runs": len(runs),
        "checkpoints": sum(len(r["records"]) for r in every),
        "missing": sorted(f"{r['run']}-{f['step']}" for r in every for f in r["failed"]),
        "solved": {t: sum(r["final_scores"][t] > SOLVED for r in every) for t in TASKS},
        "all": summary(every),
        "by_size": {size: summary([r for n, r in runs.items() if n.startswith(size + "-")]) for size in SIZES},
        "no_context_lowest": {str(s): n for s, n in sorted(Counter(lowest.values()).items())},
        "previous_token_settled": {str(s): n for s, n in sorted(Counter(settled.values()).items())},
        "half_kept_from": {str(s): n for s, n in sorted(half.items())},
        "half_reached_at": {str(s): n for s, n in sorted(reached.items())},
        "half_at_trough": {t: {"n": trough[t]["n"], "half": int(trough[t]["half"])} for t in TASKS},
        "kept_by_task": {
            str(step): {t: median(kept(r, step, "early_mlps", t) for r in every) for t in TASKS}
            for step in (128, 1000, 10000, 100000)
        },
    }
    return json.loads(json.dumps(report))


def verify():
    report = analyze()
    check(report == json.loads(EVIDENCE.read_text(encoding="utf-8")), "early-MLP summary drift")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit a regenerated summary")
    args = parser.parse_args()
    if args.json:
        print(json.dumps(analyze(), indent=2, allow_nan=False))
        return
    report = verify()
    print(f"Early MLPs over training, medians over {report['runs']} runs")
    print("Step      Way to final weights   CKA with final   Final score kept   Loss: none / previous / full")
    for step, row in report["all"].items():
        print(
            f"{int(step):>7}   {row['early_mlps']:>10.3f}             {row['cka']:.2f}"
            f"             {row['kept_early_mlps']:>6.2f}             "
            f"{row['no_context']:.2f} / {row['previous_token']:.2f} / {row['full']:.2f}"
        )
    print("Step with the lowest loss without context:", report["no_context_lowest"])


if __name__ == "__main__":
    main()
