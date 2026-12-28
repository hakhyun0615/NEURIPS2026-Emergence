"""Check the numerical record of the manuscript using only the stdlib.

After scientific review, run python3 tools/verify_numbers.py --record and inspect the
diff of numbers.lock.json. Ordinary builds only read that file. The explicit
evidence checks also run before recording. This is a lexical guard for static
TeX inputs, not a TeX interpreter or an automated review of scientific claims.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
import re
import sys
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
LOCK = "tools/numbers.lock.json"
INPUT = re.compile(r"\\(?:input|include)\b\s*\{([^{}]+)\}")
FIGURE = re.compile(r"\\includegraphics\*?\s*(?:\[[^]]*\])?\s*\{([^{}]+)\}")
COMMAND = re.compile(r"\\[A-Za-z@]+")
DEFINITION = re.compile(
    r"\\(?:(?:newcommand|providecommand|renewcommand)\*?\s*\{(\\[A-Za-z@]+)\}"
    r"|def\s*(\\[A-Za-z@]+))\s*\{"
)
TOKEN = re.compile(
    r"(?:[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?:\\%|[KMG]\b)?"
    r"|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r"|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty"
    r"|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million)\b)",
    re.IGNORECASE,
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def expect(macros, name, value, message=None):
    """A macro that the paper defines must carry the value derived from the evidence."""
    if "\\" + name in macros:
        check(macros["\\" + name] == str(value), message or f"expected macro {name} = {value}")


def strip_comments(text):
    # Escaped percent signs are units. An even number of backslashes starts a comment.
    return re.sub(r"(?<!\\)((?:\\\\)*)%[^\n]*", r"\1", text)


def numbers(text):
    text = text.replace("{,}", "").replace("−", "-").replace("$-$", "-")
    text = re.sub(r"([+-])\s+(?=\d)", r"\1", text)
    return [t.lower() for t in TOKEN.findall(text)]


def relative(root, name):
    path = (root / name).resolve()
    check(path.is_relative_to(root) and path.is_file(), f"missing or external input {name}")
    return path.relative_to(root).as_posix()


def read_sources(root):
    pending = ["main.tex"]
    files, includes, figures = {}, {}, {}
    while pending:
        key = relative(root, pending.pop())
        if key in files:
            continue
        text = strip_comments((root / key).read_text(encoding="utf-8"))
        files[key] = text
        names = INPUT.findall(text)
        check(
            len(names) == len(re.findall(r"\\(?:input|include)\b(?!@)", text)),
            f"{key} requires static braced inputs",
        )
        includes[key] = [relative(root, n if n.endswith(".tex") else n + ".tex") for n in names]
        pending.extend(includes[key])
        names = FIGURE.findall(text)
        check(
            len(names) == len(re.findall(r"\\includegraphics\b", text)),
            f"{key} requires static figure names",
        )
        figures[key] = [relative(root, n if Path(n).suffix else n + ".pdf") for n in names]
    return files, includes, figures


def definitions(files):
    # The result macros here have no arguments and use static braced values.
    definitions = {}
    for key, text in files.items():
        for match in DEFINITION.finditer(text):
            name = match[1] or match[2]
            depth = 1
            for i in range(match.end(), len(text)):
                if text[i - 1] == "\\":
                    continue
                depth += int(text[i] == "{") - int(text[i] == "}")
                if depth == 0:
                    break
            check(depth == 0, f"unbalanced {name} in {key}")
            body = text[match.end() : i].strip()
            if key.endswith("macros.tex") or name.startswith("\\Unique"):
                check(name not in definitions, f"duplicate result macro {name}")
                definitions[name] = body
            elif name not in (r"\arraystretch", r"\@noticestring") and numbers(body):
                check(name not in definitions, f"duplicate numeric macro {name}")
                definitions[name] = body
    return definitions


def table_rows(text):
    """Bind every table's labels, cell boundaries, signs and intervals to its values."""
    return [" ".join(line.split()) for line in text.splitlines() if "&" in line]


def check_table(files, name, rows):
    path = "tables/" + name + ".tex"
    actual = []
    for row in table_rows(files[path]):
        if r"\PaperHeaderCell" in row:
            continue
        check(row.endswith(r"\\"), f"unrecognized generated table row in {path}")
        actual.append([cell.strip() for cell in row[:-2].split("&")[1:]])
    check(len(actual) == len(rows), f"{path} row count differs from evidence")
    for i, (got, expected) in enumerate(zip(actual, rows), 1):
        expected = list(map(str, expected))
        check(got == expected, f"{path} row {i} expected {expected}, found {got}")


FIGURE_INPUTS = (
    "tools/make_tables.py",
    "tools/curve_points.py",
    "tools/make_overview.py",
    "tools/replay_example.py",
    "tools/make_timing.py",
    "tools/make_timing_sizes.py",
    "tools/make_early_fall.py",
    "tools/make_omission.py",
    "tools/make_midpoint.py",
    "tools/make_selection.py",
    "tools/make_own_components.py",
    "tools/plot_parts.py",
    "tools/figure_style.py",
    "figures/trajectories.pdf",
)


def check_matrix(evidence):
    # The matrix drawn in the overview figure is one point of the saved rank curves.
    from make_overview import validate

    validate(evidence["matrix_example"], evidence["primary_curves"])


def check_groups(evidence):
    # On the grid through step 9,000 the lowest rank of the whole matrix is found again in the saved curves.
    curves, groups = evidence["primary_curves"], evidence["column_groups"]
    grid = [k for k, step in enumerate(curves["steps"]) if step <= groups["last_step"]]
    order = Counter()
    for row in curves["rows"].values():
        rank, score = [row["rank"][k] for k in grid], row["behavior"]
        start = sum(score[:3]) / 3
        middle = next(k for k, v in enumerate(score) if v >= start + 0.5 * (max(score) - start))
        if middle > grid[-1]:
            continue
        first = rank.index(min(rank))
        order["before" if first < middle else "same" if first == middle else "after"] += 1
    whole = groups["bottom"]["all"]
    check(
        dict(order) == {k: whole[k] for k in ("before", "same", "after")}
        and sum(order.values()) == groups["with_midpoint"]["n"],
        "group summary disagrees with the saved curves",
    )


def check_entry(evidence):
    # The checkpoint at which each score reaches its midpoint is recomputed from the saved curves.
    curves, entry = evidence["primary_curves"], evidence["head_entry"]
    middle = Counter()
    for ident, row in curves["rows"].items():
        model, task, _ = ident.split("/")
        score = row["behavior"]
        start = sum(score[:3]) / 3
        k = next(k for k, v in enumerate(score) if v >= start + 0.5 * (max(score) - start))
        middle[task, model, str(curves["steps"][k])] += 1
    cells = entry["cells"]
    saved = {(t, m, s): n for t in cells for m in cells[t] for s, n in cells[t][m]["midpoint"].items()}
    check(dict(middle) == saved, "midpoint checkpoints of the head-entry summary")
    for by_size in cells.values():
        for cell in by_size.values():
            entered = sum(cell["first"].values())
            check(
                entered + cell["never"] == cell["n"]
                and cell["before"] + cell["same"] + cell["after"] == entered
                and cell["below_tenth"] <= cell["below_half"] <= entered,
                "counts of the head-entry summary",
            )
    larger = [cells[t][m] for t in cells for m in ("pythia-160m", "pythia-410m")]
    total = entry["larger"]
    check(
        total["n"] == sum(c["n"] for c in larger)
        and total["entered"] == sum(sum(c["first"].values()) for c in larger)
        and all(total[k] == sum(c[k] for c in larger) for k in ("before", "same", "after", "below_tenth", "below_half")),
        "totals of the head-entry summary",
    )
    pairs = entry["landmark_pairs"]
    check(
        pairs["later"] + pairs["same"] + pairs["earlier"] + pairs["both"] == pairs["head"],
        "head pairs by selection time",
    )


def check_matched(evidence):
    """Recompute the matching points of the primary sample with the code of Figure 2."""
    from curve_points import three_points

    saved = evidence["matched_points"]["panels"]["primary"]
    steps = evidence["primary_curves"]["steps"]
    totals = [0, 0, 0]
    by_task = {}
    for key, row in evidence["primary_curves"]["rows"].items():
        pairs = list(zip(three_points(steps, row["rank"], -1), three_points(steps, row["behavior"], 1)))
        check(math.isclose(pairs[1][0], row["half"], rel_tol=1e-6), f"Half of {key}")
        check(pairs[2][0] == row["bottom"], f"Bottom of {key}")
        check(math.isclose(pairs[1][1], row["midpoint"], rel_tol=1e-6), f"midpoint of {key}")
        for i, (a, b) in enumerate(pairs):
            totals[i] += a < b
            by_task.setdefault(key.split("/")[1], [0, 0, 0])[i] += a < b
    points = [saved["points"][k] for k in ("start", "middle", "end")]
    check(totals == [p["all"]["first"] for p in points] == [136, 136, 131], "matching points")
    for task, counts in by_task.items():
        check(counts == [p["by_task"][task]["first"] for p in points], f"matching points of {task}")


def check_spread(macros, evidence):
    """Recompute, with the code of Figure 2, how far apart the tasks of a run lie at each point."""
    from curve_points import three_points

    steps = evidence["primary_curves"]["steps"]
    runs = {}
    for key, row in evidence["primary_curves"]["rows"].items():
        model, task, seed = key.split("/")
        runs.setdefault((model, seed), {})[task] = (
            three_points(steps, row["rank"], -1),
            three_points(steps, row["behavior"], 1),
        )
    complete = [r for r in runs.values() if len(r) == 5]
    saved = evidence["matched_points"]["spread"]["primary"]
    check(len(complete) == saved["runs"] == 24, "complete runs for the spread across tasks")
    closer = []
    for i, name in enumerate(("start", "middle", "end")):
        factors = [
            [max(v[kind][i] for v in run.values()) / min(v[kind][i] for v in run.values()) for kind in (0, 1)]
            for run in complete
        ]
        cell = saved[name]
        check(
            math.isclose(median(f[0] for f in factors), cell["rank"], rel_tol=1e-5)
            and math.isclose(median(f[1] for f in factors), cell["score"], rel_tol=1e-5),
            f"spread across tasks at the {name}",
        )
        closer.append(sum(a < b for a, b in factors))
        check(closer[-1] == cell["closer"], f"runs with the ranks closer together at the {name}")
    check(closer == [24, 22, 18], "runs with the ranks closer together")
    start = saved["start"]
    expected = {
        "SpreadRankStart": f"{start['rank']:.1f}",
        "SpreadScoreStart": f"{start['score']:.0f}",
        "SpreadCloserMiddle": closer[1],
        "SpreadCloserEnd": closer[2],
    }
    for name, value in expected.items():
        expect(macros, name, value)


def check_split(macros, evidence):
    """The split into norms and directions must describe the same raw curves as the main text."""
    split, curves = evidence["norm_split"], evidence["primary_curves"]
    grid, rows = curves["steps"], curves["rows"]
    whole = split["all"]
    check(split["n"] == whole["n"] == len(rows) == 140, "trajectories of the norm split")
    for step, name in ((64, "MedianAtSixtyFour"), (128, "MedianAtOneTwentyEight")):
        i = grid.index(step)
        falls = [1 - row["rank"][i] / (sum(row["rank"][:3]) / 3) for row in rows.values()]
        saved = whole["decline"][str(step)]["raw"]
        # The split uses the ranks recomputed in float64, which differ from the saved curves by under 0.0005.
        check(math.isclose(median(falls), saved, abs_tol=5e-5), f"raw decline at step {step}")
        expect(macros, name, f"{100 * saved:.1f}", f"raw decline and macro {name}")
    for group in ("by_task", "by_size"):
        cells = split[group].values()
        check(sum(c["n"] for c in cells) == whole["n"], f"norm split {group}")
        for curve, count in whole["drop"].items():
            check(sum(c["drop"][curve] for c in cells) == count, f"10% drops of the norm split {group}")
    check(
        (whole["drop"]["raw"], whole["drop"]["norms"], whole["drop"]["directions"]) == (140, 140, 88),
        "10% drops with the norms or the directions of initialization",
    )


def check_same_step(macros, evidence):
    """Counts and means of the interventions for selections at one common checkpoint."""
    summary = evidence["common_steps"]
    check((summary["runs"], len(summary["steps"])) == (24, 34), "runs and checkpoints of the common selections")
    check(summary["validation"]["max_difference"] == 0, "scores shared with the landmark interventions")
    for name, panel in summary["panels"].items():
        cells = [*panel["by_step"].values(), panel["early"], panel["late"]]
        for group in cells:
            whole = group["all"]
            check(
                group["induction"]["n"] + group["rest"]["n"] == whole["n"]
                and group["head"]["n"] + group["mlp"]["n"] == whole["n"]
                and sum(c["n"] for c in group["by_size"].values()) == whole["n"],
                f"pair counts of the common selections, {name}",
            )
            if whole["n"]:
                check(
                    math.isclose(whole["own"] - whole["other"], whole["unique"]["estimate"], abs_tol=1e-7),
                    f"mean decreases of the common selections, {name}",
                )
        by_step = sum(g["all"]["n"] for g in panel["by_step"].values())
        check(by_step == panel["early"]["all"]["n"] + panel["late"]["all"]["n"], f"pooled pairs, {name}")
        check(max(g["all"]["n"] for g in panel["by_step"].values()) <= panel["ordered_pairs"], f"ordered pairs, {name}")
    late = summary["panels"]["five"]["late"]["all"]
    expected = {
        "SameStepLateU": f"{late['unique']['estimate']:+.2f}",
        "SameStepLateOwn": f"{late['own']:.2f}",
        "SameStepLateOther": f"{late['other']:.2f}",
        "SameStepLateN": f"{late['n']:,}".replace(",", "{,}"),
    }
    for name, value in expected.items():
        expect(macros, name, value)
    check((late["n"], summary["panels"]["five"]["early"]["all"]["n"]) == (7808, 2102), "pairs of the common selections")


def check_drop_leads(curves):
    """Check which midpoints the rank drop precedes, not just how many."""
    grid, rows = curves["steps"], curves["rows"]
    drops = {}
    for key, row in rows.items():
        rank = row["rank"]
        cutoff = 0.9 * (sum(rank[:3]) / 3)
        step = next((t for t, v in zip(grid[4:], rank[4:]) if v <= cutoff), None)
        check(step is not None, f"missing rank drop for {key}")
        drops[key] = step
    leads = {key for key, t in drops.items() if t < rows[key]["midpoint"]}
    early = {key for key, row in rows.items() if row["midpoint"] < 64}
    check(
        early == rows.keys() - leads
        and len(early) == 3
        and all(k.startswith("pythia-70m/ioi/") for k in early),
        "early IOI midpoints",
    )
    check(min(rows[key]["midpoint"] for key in leads) > 700, "midpoints after the drops")
    check(Counter(drops.values()) == {16: 12, 32: 71, 64: 51, 128: 6}, "drop distribution")
    return len(leads)


def check_early_rank(curves):
    """Derive early rank levels and the start of the early fall from raw curves."""
    grid, rows = curves["steps"], curves["rows"]
    runs = {}
    for key in rows:
        model, task, seed = key.split("/")
        runs.setdefault((model, seed), {})[task] = key
    complete = [r for r in runs.values() if len(r) == 5]
    check(len(complete) == 24, "complete runs for the start of the early fall")
    baseline = {key: sum(r["rank"][:3]) / 3 for key, r in rows.items()}
    levels = {}
    for step in (64, 128):
        i = grid.index(step)
        falls = [100 * (1 - row["rank"][i] / baseline[k]) for k, row in rows.items()]
        levels[step] = (sum(d > 0 for d in falls), f"{median(falls):.1f}")
    check(levels[128][0] == len(rows), "all ranks below baseline at 128")
    expected = {"BelowAtSixtyFour": levels[64][0], "MedianAtSixtyFour": levels[64][1],
                "MedianAtOneTwentyEight": levels[128][1]}
    result = {}
    cutoffs = (5, 8, 10, 15, 20)
    for pct in cutoffs:
        drop = {}
        for key, row in rows.items():
            threshold = baseline[key] * (1 - pct / 100)
            drop[key] = next((t for t, x in zip(grid[4:], row["rank"][4:])
                               if x <= threshold), math.inf)
        times = [v for v in drop.values() if math.isfinite(v)]
        before = sum(t < rows[k]["midpoint"] for k, t in drop.items())
        after = sum(rows[k]["midpoint"] < t < math.inf for k, t in drop.items())
        check(before + after == len(times), f"tie with midpoint at {pct}%")
        early = 0
        for run in complete:
            steps = [drop[k] for k in run.values()]
            early += max(steps) < min(rows[k]["midpoint"] for k in run.values())
        result[pct] = before
        if pct == 10:
            expected.update(AllEarlyRuns=early)
    # Appendix D states the counts for drops of 5%, 8%, 15% and 20% next to the 10% rule.
    check([result[c] for c in cutoffs] == [138, 137, 137, 137, 131], "starts before the midpoint by drop")
    expected.update(DropFiveBefore=result[5], DropTwentyBefore=result[20])
    return expected


def check_figure_data(evidence):
    """Tie the plotted groups, matrix cells and selection times to the reported samples."""
    data = evidence["primary_curves"]
    grid = data["steps"]
    tasks = ("sva4", "induction", "ioi", "factual", "docstring")
    runs = {}
    for key, record in data["rows"].items():
        size, task, seed = key.split("/")
        run = size.removeprefix("pythia-") + "-" + seed.removeprefix("seed")
        runs.setdefault(run, {})[task] = record
        check(
            len(record["rank"]) == len(record["behavior"]) == len(grid) == 34,
            f"incomplete figure trajectory {key}",
        )
    complete = {n: r for n, r in runs.items() if set(r) == set(tasks)}
    check(
        len(data["rows"]) == 140 and len(runs) == 29 and len(complete) == 24, "figure populations"
    )
    for size, expected_n in (("70m", [8, 10, 10, 10, 10]), ("160m", [10]*5), ("410m", [9, 9, 9, 9, 6])):
        group = [r for k, r in runs.items() if k.startswith(size + "-")]
        check([sum(t in r for r in group) for t in tasks] == expected_n, "Figure 2 size groups")
    for rule, mlps in (("bottom", 451), ("half", 490)):
        sets = evidence["primary_sets"][rule]
        check(sets.keys() == complete.keys(), "selection figure run IDs")
        totals = Counter()
        for n, run in complete.items():
            for task, row in run.items():
                selected = sets[n][task]
                check(
                    selected["step"] == min(grid, key=lambda step: abs(step - row[rule])),
                    f"selection and timing disagree {rule}/{n}/{task}",
                )
                totals.update(x[0] for x in selected["top"])
        check(totals["m"] == mlps and sum(totals.values()) == 490, "MLP selection totals")
    # Every way to give the tasks of a run the rank curves of other tasks.
    from curve_points import three_points

    points = evidence["matched_points"]["panels"]["primary"]["points"]
    orders = [o for o in permutations(tasks) if all(a != b for a, b in zip(o, tasks))]
    found = {
        n: {
            t: (three_points(grid, row["rank"], -1), three_points(grid, row["behavior"], 1))
            for t, row in run.items()
        }
        for n, run in complete.items()
    }
    for i, name in enumerate(("start", "middle", "end")):
        lead = {
            (n, u, t): run[u][0][i] < run[t][1][i] for n, run in found.items() for u in tasks for t in tasks
        }
        counts = [[sum(lead[n, u, t] for u, t in zip(o, tasks)) for o in orders] for n in found]
        cell = points[name]
        check(
            cell["reassigned"] == [sum(map(min, counts)), sum(map(max, counts))]
            and cell["own"] == sum(lead[n, t, t] for n in found for t in tasks)
            and cell["other"] == sum(v for (n, u, t), v in lead.items() if u != t),
            f"task reassignment at the {name}",
        )


def check_types(evidence):
    """Tie the split by component type to the selections and to the unsplit contrast."""
    types = evidence["component_types"]
    pairs = evidence["landmarks"]["primary"]
    for rule in ("bottom", "half"):
        sets = evidence["primary_sets"][rule]
        counts = types["heads"]["primary"][rule]
        heads = Counter()
        for run in sets.values():
            for task, selected in run.items():
                heads[task] += sum(part[0] == "h" for part in selected["top"])
        check(
            counts["by_task"] == {t: heads[t] for t in counts["by_task"]}
            and counts["heads"] == sum(heads.values()),
            f"head counts under {rule}",
        )
        for batch in ("five", "four", "fresh"):
            cell = types["primary"][rule][batch]
            whole = pairs[rule][batch]["different"]
            check(
                cell["mlp"]["n"] + cell["head"]["n"] == cell["all"]["n"] == whole["n"]
                and math.isclose(cell["all"]["estimate"], whole["estimate"], abs_tol=1e-9)
                and cell["all"]["interval"] == whole["interval"],
                f"type split of {rule}/{batch}",
            )
            pooled = sum(cell[k]["estimate"] * cell[k]["n"] for k in ("mlp", "head") if cell[k]["n"])
            check(
                math.isclose(pooled / cell["all"]["n"], cell["all"]["estimate"], abs_tol=1e-8),
                f"pooled contrast of {rule}/{batch}",
            )
    check(
        types["heads"]["primary"]["bottom"]["heads"] == 39
        and types["heads"]["primary"]["half"]["heads"] == 0,
        "selected heads",
    )


def check_rank_change(evidence):
    """Recompute the own rank change at the behavioral midpoint from the plotted curves."""
    data = evidence["primary_curves"]
    grid = data["steps"]
    summary = evidence["midpoint_change"]["primary"]
    total, falls, by_task = 0.0, 0, Counter()
    for key, record in data["rows"].items():
        rank, score = record["rank"], record["behavior"]
        start = sum(score[:3]) / 3
        k = next(i for i, v in enumerate(score) if v >= start + 0.5 * (max(score) - start))
        check(grid[k - 1] < record["midpoint"] <= grid[k], f"midpoint interval of {key}")
        change = (rank[k] - rank[k - 1]) / (max(rank) - min(rank))
        total += change
        falls += change < 0
        by_task[key.split("/")[1]] += change < 0
    own = summary["own"]
    check(
        own["all"]["n"] == len(data["rows"])
        and math.isclose(own["all"]["own"]["estimate"], total / len(data["rows"]), abs_tol=1e-6)
        and own["all"]["falls"] == falls
        and all(own["by_task"][t]["falls"] == n for t, n in by_task.items()),
        "own rank change at the behavioral midpoint",
    )
    paired = summary["paired"]["all"]
    check(
        paired["n"] == 120
        and math.isclose(
            paired["own"]["estimate"] - paired["others"]["estimate"],
            paired["difference"]["estimate"],
            abs_tol=2e-6,
        ),
        "paired rank change",
    )


def check_timing_macros(macros, evidence):
    """Recompute the samples, medians and Induction changes quoted from the saved curves."""
    data = evidence["primary_curves"]
    grid, rows = data["steps"], data["rows"]
    names = {"sva4": "SVA", "induction": "Induction", "ioi": "IOI", "factual": "Factual", "docstring": "Docstring"}
    sizes = {"pythia-70m": "Small", "pythia-160m": "Medium", "pythia-410m": "Large"}
    split = {key: key.split("/") for key in rows}
    runs = Counter((model, seed) for model, _, seed in split.values())
    complete = sum(n == 5 for n in runs.values())

    def comma(value):
        return f"{value:,}".replace(",", "{,}")

    middle = {
        t: median(rows[k]["midpoint"] for k, (_, task, _) in split.items() if task == t) for t in names
    }
    check(min(middle, key=middle.get) == "induction" and max(middle, key=middle.get) == "ioi", "median midpoints")
    expected = {
        "MainTrajectories": len(rows),
        "MainRuns": len(runs),
        "MainCheckpoints": len(grid),
        "SwapRuns": complete,
        "SwapTrajectories": 5 * complete,
        "SwapOtherPairs": 20 * complete,
        "MidpointMedianLow": comma(round(min(middle.values()))),
        "MidpointMedianHigh": comma(round(max(middle.values()))),
        "DropBefore": check_drop_leads(data),
        **{"TimingN" + n: sum(task == t for _, task, _ in split.values()) for t, n in names.items()},
        **{"TimingN" + n: sum(model == m for model, _, _ in split.values()) for m, n in sizes.items()},
        **check_early_rank(data),
    }
    a, b = grid.index(512), grid.index(1000)

    def change(row):
        rank = row["rank"]
        return 100 * (rank[b] - rank[a]) / (max(rank) - min(rank))

    for model, name in sizes.items():
        own = [change(rows[k]) for k, (m, task, _) in split.items() if (m, task) == (model, "induction")]
        rest = [change(rows[k]) for k, (m, task, _) in split.items() if m == model and task != "induction"]
        expected["InductionFall" + name] = f"{-median(own):.0f}"
        expected["InductionOthersRise" + name] = f"{median(rest):.0f}"
    expected.update(GapLow=512, GapHigh=comma(1000))
    for name, value in expected.items():
        expect(macros, name, value)


def check_evidence(files, macros, evidence):
    """Derive cells independently from inputs without importing the figure generator."""
    controls = evidence["selection_controls"]
    chosen, identical, at_the_end = Counter(), 0, 0
    sets = evidence["primary_sets"]["bottom"]
    for run in sets.values():
        for task in run.values():
            chosen.update(part[0] for part in task["top"])
        for a, b in permutations(run.values(), 2):
            identical += set(a["top"]) == set(b["top"])
            at_the_end += max(a["step"], b["step"]) == 143000
    check(len(sets) == 24 and chosen == {"h": 39, "m": 451}, "selected components")
    check(
        controls["sets"]["pairs"] == {"n": 480, "identical": identical, "at_the_end": at_the_end}
        and (identical, at_the_end) == (236, 16),
        "identical selections and selections at the final checkpoint",
    )
    unique = controls["composition"]["unique"]
    split = evidence["component_types"]["primary"]["bottom"]["five"]["all"]
    check(
        unique["n"] == split["n"] == 232
        and math.isclose(unique["difference"], split["estimate"], abs_tol=1e-8)
        and unique["interval"] == split["interval"],
        "unique-component contrast in two analyses",
    )
    check_timing_macros(macros, evidence)
    check_figure_data(evidence)
    check_matrix(evidence)
    check_groups(evidence)
    check_table(
        files,
        "drop_tasks",
        [
            [27, 21, 6, 0, 0, 32, 64],
            [29, 24, 3, 0, 2, 32, 256],
            [29, 13, 16, 0, 0, 32, 64],
            [29, 19, 10, 0, 0, 64, 128],
            [26, 19, 7, 0, 0, 32, 64],
            [48, 20, 26, 0, 2, 64, 64],
            [50, 42, 8, 0, 0, 32, 64],
            [42, 34, 8, 0, 0, 32, 128],
        ],
    )
    check_table(
        files,
        "drop_parts",
        [
            [0, 140, 0, 0, 32],
            [96, 42, 0, 2, 64],
            [0, 130, 10, 0, 32],
            [90, 20, 2, 28, 256],
        ],
    )
    # The appendix cites the two rounded means through their generated commands.
    rounded = {r"\UniqueOwnShort": f"{unique['a']:.2f}", r"\UniqueOtherShort": f"{unique['b']:.2f}"}
    appendix = files["sections/appendix/interventions.tex"]
    check(
        all(macros.get(name) == value and name + "{}" in appendix for name, value in rounded.items()),
        "expected unique-component means in the appendix " + " and ".join(sorted(rounded.values())),
    )
    check_types(evidence)
    check_rank_change(evidence)
    check_entry(evidence)
    check_matched(evidence)
    check_spread(macros, evidence)
    check_split(macros, evidence)
    check_same_step(macros, evidence)


def snapshot(root):
    files, includes, figures = read_sources(root)
    macros = definitions(files)
    data = sorted((root / "evidence").rglob("*.json"))
    evidence = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in data}
    check_evidence(files, macros, evidence)
    from make_tables import outputs, used_macros
    from replay_example import check as check_overview_logits

    check_overview_logits(root)
    used = used_macros(text for name, text in files.items() if name != "tables/results_macros.tex")
    for name, expected in outputs(evidence, used).items():
        check(
            name in files and (root / name).read_text() == expected,
            f"generated results disagree with evidence: {name}",
        )
    paths = set(data)
    paths.update(root / name for name in FIGURE_INPUTS)
    paths.update(root / name for names in figures.values() for name in names)
    return {
        "version": 1,
        "sha256": {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)
        },
        "macros": dict(sorted(macros.items())),
        "tex": {
            name: {
                "inputs": includes[name],
                "figures": figures[name],
                "numbers": numbers(text),
                "tables": table_rows(text),
                "references": [n for n in COMMAND.findall(text) if n in macros],
            }
            for name, text in sorted(files.items())
        },
    }


def compare(old, new, key="lock"):
    if old == new:
        return
    if isinstance(old, dict) and isinstance(new, dict):
        for name in sorted(old.keys() | new.keys()):
            check(name in old and name in new, f"new or missing entry {key}/{name}")
            compare(old[name], new[name], key + "/" + name)
    if isinstance(old, list) and isinstance(new, list):
        for i, (a, b) in enumerate(zip(old, new)):
            compare(a, b, f"{key}[{i}]")
        raise ValueError(f"{key} length changed from {len(old)} to {len(new)}")
    raise ValueError(f"{key} expected {old!r}, found {new!r}")


def verify(root=ROOT, record=False):
    root = root.resolve()
    lock = root / LOCK
    check(record or lock.is_file(), f"missing reviewed {LOCK}")
    current = snapshot(root)
    if record:
        lock.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        compare(json.loads(lock.read_text(encoding="utf-8")), current)
    return len(current["tex"]), len(current["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record", action="store_true", help="replace the reviewed lock after checking inputs"
    )
    args = parser.parse_args()
    try:
        count, inputs = verify(record=args.record)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        sys.exit(f"Numerical verification failed. {exc}")
    print(f"{'Recorded' if args.record else 'Verified'} {count} TeX files and {inputs} inputs.")


if __name__ == "__main__":
    main()
