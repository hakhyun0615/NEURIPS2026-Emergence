"""Materialize the new manuscript cells from audited machine-readable results."""

import json
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path



def signed(x):
    return f"{x:+.4f}"


def interval(result):
    low, high = result["interval"]
    return f"$[{signed(low)}, {signed(high)}]$"


def short(x):
    """Two decimals for the running text, without a negative zero."""
    return f"{round(x, 2) + 0.0:+.2f}"


def short_interval(result):
    low, high = result["interval"]
    return f"[{short(low)}, {short(high)}]"


def target_interval(result):
    """Keep a small nonzero endpoint visible in the target-level comparisons."""
    low, high = result["interval"]
    if any(v != 0 and round(v, 2) == 0 for v in (low, high)):
        return f"[{low:+.3f}, {high:+.3f}]"
    return short_interval(result)


def estimate_cell(x):
    """A contrast in a table of the PDF, with the two decimals of the running text."""
    return "$" + short(x) + "$"


def interval_cell(result):
    """Its interval. An endpoint that would round to zero keeps a third decimal."""
    return "$" + target_interval(result) + "$"


def points(x):
    """Size of a rank change in percent of the rank range, for text that states the direction."""
    return f"{abs(100 * x):.0f}"


def points1(x):
    """The same size with one decimal, for values that a table gives with one decimal."""
    return f"{abs(100 * x):.1f}"


def signed_points(x):
    value = round(100 * x)
    return "0" if value == 0 else f"{value:+d}"


def points_interval(result):
    return "[" + ", ".join(signed_points(v) for v in result["interval"]) + "]"


def percent(x):
    """A signed percentage with one decimal, without a negative zero."""
    return f"${round(100 * x, 1) + 0.0:+.1f}$"


def share(x):
    """Two decimals for a share between zero and one. A stored value such as 0.305 rounds up."""
    return str(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def step_name(step):
    return f"{int(step):,}".replace(",", "{,}")


def percent_interval(result):
    low, high = (round(100 * v, 1) + 0.0 for v in result["interval"])
    return f"$[{low:+.1f}, {high:+.1f}]$"


TASK_NAMES = {
    "sva4": "SVA",
    "induction": "Induction",
    "ioi": "IOI",
    "factual": "Factual",
    "docstring": "Docstring",
}
SIZES = (("pythia-70m", "70M"), ("pythia-160m", "160M"), ("pythia-410m", "410M"))


def rank_change_values(co):
    """Macros for the rank change in the interval of the behavioral midpoint."""
    paired = co["primary"]["paired"]
    cell, tasks = paired["all"], paired["by_task"]
    own, others, diff = (cell[k] for k in ("own", "others", "difference"))
    whole = co["primary"]["own"]
    if not (own["interval"][1] < 0 < others["interval"][0] and diff["interval"][1] < 0):
        raise ValueError("Review the direction of the rank change at the midpoint")
    if any(t["difference"]["interval"][1] >= 0 for t in tasks.values()):
        raise ValueError("A task no longer shows a lower own rank change")
    if any(g["all"]["difference"]["interval"][1] >= 0 for g in paired["by_stratum"].values()):
        raise ValueError("A model size no longer shows a lower own rank change")
    unclear = sorted(
        (size, task)
        for size, group in paired["by_stratum"].items()
        for task in TASK_NAMES
        if group[task]["difference"]["interval"][1] >= 0
    )
    if unclear != [("pythia-410m", "ioi"), ("pythia-70m", "factual"), ("pythia-70m", "ioi")]:
        raise ValueError(f"Review the cells whose interval includes zero: {unclear}")
    if any(g[t]["difference"]["estimate"] >= 0 for g in paired["by_stratum"].values() for t in TASK_NAMES):
        raise ValueError("A task and size no longer shows a lower own rank change")
    ordered = sorted(tasks, key=lambda t: abs(tasks[t]["difference"]["estimate"]))
    if (ordered[0], ordered[-1]) != ("ioi", "induction"):
        raise ValueError("Review the tasks with the smallest and largest rank change")
    most = [tasks[t]["falls_most"] for t in TASK_NAMES if t != "induction"]
    if not max(most) < tasks["induction"]["falls_most"] <= tasks["induction"]["n"] == cell["n"] // 5:
        raise ValueError("Review the count of runs in which Induction's rank falls most")
    values = dict(
        CoTargets=cell["n"],
        CoOwn=points(own["estimate"]),
        CoOwnLow=points(own["interval"][1]),
        CoOwnHigh=points(own["interval"][0]),
        CoOther=points(others["estimate"]),
        CoOtherLow=points(others["interval"][0]),
        CoOtherHigh=points(others["interval"][1]),
        CoFalls=cell["falls"],
        CoDiffSmallest=points1(tasks["ioi"]["difference"]["estimate"]),
        CoDiffLargest=points1(tasks["induction"]["difference"]["estimate"]),
        CoMostInduction=tasks["induction"]["falls_most"],
        CoMostLow=min(most),
        CoMostHigh=max(most),
        CoOwnAll=points(whole["all"]["own"]["estimate"]),
        CoFallsAll=whole["all"]["falls"],
        CoLargestInduction=whole["by_task"]["induction"]["largest_drop"],
        CoLargestOther=whole["all"]["largest_drop"]
        - whole["by_task"]["induction"]["largest_drop"],
        CoOtherTrajectories=whole["all"]["n"] - whole["by_task"]["induction"]["n"],
    )
    d = co["common"]["paired"]["all"]["difference"]
    if d["estimate"] >= 0:
        raise ValueError("The own rank change is no longer lower on the 33 common checkpoints")
    values["CoCommonDiff"] = points(d["estimate"])
    values["CoCommonCI"] = "[" + ", ".join(f"{100 * v:+.0f}" for v in d["interval"]) + "]"
    for label, key in (("Zero", "py0"), ("Three", "py3"), ("Four", "py4")):
        estimate = co[key]["paired"]["all"]["difference"]["estimate"]
        if estimate >= 0:
            raise ValueError("A prompt batch no longer shows a lower own rank change")
        values["CoBatch" + label] = points(estimate)
    return values


LAG_NAMES = {"-2": "Two before", "-1": "One before", "0": "Midpoint", "1": "One after"}


def rank_detail_values(co, diag):
    """Macros for the neighboring intervals, unit-norm columns and descriptive facts."""
    lags, scaled, facts = co["primary"]["lags"], co["scaled"], co["facts"]
    before = lags["-1"]
    if not before["all"]["difference"]["interval"][0] < 0 < before["all"]["difference"]["interval"][1]:
        raise ValueError("The pooled difference one interval earlier no longer includes zero")
    for task in ("docstring", "factual"):
        if before[task]["difference"]["interval"][1] >= 0:
            raise ValueError(f"{task} no longer differs one interval before the midpoint")
    early = lags["-2"]["induction"]
    if early["difference"]["interval"][1] >= 0 or abs(early["rise"]["estimate"]) > 0.01:
        raise ValueError("Review Induction two intervals before the midpoint")
    unit, raw = scaled["unit"], scaled["raw"]
    here = unit["0"]
    if here["induction"]["difference"]["interval"][1] >= 0:
        raise ValueError("Induction's fall no longer survives unit-norm columns")
    if here["factual"]["difference"]["interval"][1] >= 0:
        raise ValueError("Factual's fall no longer survives unit-norm columns")
    if here["sva4"]["difference"]["interval"][0] <= 0:
        raise ValueError("SVA no longer reverses with unit-norm columns")
    docstring = here["docstring"]["difference"]["interval"]
    if not docstring[0] < 0 < docstring[1]:
        raise ValueError("Docstring's unit-norm interval no longer includes zero")
    gone = unit["-2"]["induction"]["difference"]["interval"]
    if gone[1] <= 0:
        raise ValueError("Induction's earlier fall no longer disappears with unit-norm columns")
    ioi = here["ioi"]["difference"]["interval"]
    if not ioi[0] < 0 < ioi[1]:
        raise ValueError("IOI's unit-norm interval no longer includes zero")
    # Before the midpoint interval, an own rank that falls, and falls more than the others.
    earlier = {
        kind: sorted(
            (task, lag)
            for lag in ("-2", "-1")
            for task, cell in scaled[kind][lag].items()
            if task != "all"
            and cell["own"]["interval"][1] < 0
            and cell["difference"]["interval"][1] < 0
        )
        for kind in ("raw", "unit")
    }
    if earlier != {"raw": [("docstring", "-1"), ("induction", "-2")], "unit": []}:
        raise ValueError(f"Review the falls before the midpoint interval: {earlier}")
    trough, leading = facts["trough"], facts["leading"]
    by_size = [share["64"] for share in leading["share_by_size"].values()]
    if (
        sum(trough["steps"].values()) != diag["all"]["n"]
        or max(by_size) - min(by_size) > 0.05
        or leading["rank_correlation"]["median"] > -0.9
        or abs(leading["share"]["64"] - diag["medians"]["64"]["raw_top_energy"]) > 1e-6
    ):
        raise ValueError("Review the early trough and the growth of the leading direction")
    stated = {"16": 1, "32": 10, "64": 46, "128": 57, "256": 18, "512": 4, "1000": 4}
    late = [t for t in TASK_NAMES if trough["by_task"][t]["last"] == 1000]
    factual = trough["by_task"]["factual"]
    shares = [[round(100 * share[step]) for share in leading["share_by_size"].values()] for step in ("0", "64")]
    if (
        trough["steps"] != stated
        or trough["is_minimum"] != 96
        or late != ["induction"]
        or (factual["first"], factual["last"], factual["n"]) != (128, 128, 29)
        or shares != [[56, 44, 36], [73, 71, 73]]
        or leading["rank_correlation"]["below_minus_0.9"] != 100
    ):
        raise ValueError("Review the leading shares stated in Appendix D")
    drops = {t: diag["by_task"][t]["drops"]["unit"]["by_512"] for t in TASK_NAMES}
    if drops["induction"] or drops["factual"]:
        raise ValueError("With unit-norm columns the rank now drops 10% for Induction or Factual")
    if sum(drops.values()) != diag["all"]["drops"]["unit"]["by_512"]:
        raise ValueError("Unit-norm drops by task do not add up")
    energy = diag["medians"]
    # Share of the score's rise in each interval, pooled over the targets.
    rise = {lag: cells["all"]["rise"]["estimate"] for lag, cells in lags.items()}
    if max(rise, key=rise.get) != "0":
        raise ValueError("The interval of the midpoint no longer holds the largest share of the rise")
    return dict(
        CoRise=f"{100 * rise['0']:.0f}",
        CoRiseBefore=f"{100 * rise['-1']:.0f}",
        CoRiseAfter=f"{100 * rise['1']:.0f}",
        LagPrevSigned=signed_points(before["all"]["difference"]["estimate"]),
        LagPrevCI=points_interval(before["all"]["difference"]),
        UnitInduction=points(here["induction"]["difference"]["estimate"]),
        UnitInductionOwn=points(here["induction"]["own"]["estimate"]),
        UnitFactual=points(here["factual"]["difference"]["estimate"]),
        UnitSvaSigned=signed_points(here["sva4"]["difference"]["estimate"]),
        UnitDocstringSigned=signed_points(here["docstring"]["difference"]["estimate"]),
        UnitDocstringCI=points_interval(here["docstring"]["difference"]),
        UnitEarlySigned=signed_points(unit["-2"]["induction"]["difference"]["estimate"]),
        UnitEarlyCI=points_interval(unit["-2"]["induction"]["difference"]),
        UnitPooledSigned=signed_points(here["all"]["difference"]["estimate"]),
        UnitPooledCI=points_interval(here["all"]["difference"]),
        RawPooledSigned=signed_points(raw["0"]["all"]["difference"]["estimate"]),
        LeadingRises=leading["rises"],
        RankShareCorr=f"$-${-leading['rank_correlation']['median']:.2f}",
        NegativeFinal=facts["negative_final"]["n"],
        TopEnergyStart=f"{100 * energy['0']['raw_top_energy']:.0f}",
        TopEnergyDrop=f"{100 * energy['64']['raw_top_energy']:.1f}",
    )


def group_values(groups):
    """Macros for the ranks and shares of the head columns through step 9,000."""
    heads, whole = groups["bottom"]["heads"], groups["bottom"]["all"]
    share = groups["shares"]["heads"]
    swap = heads["reassignment"]
    late = sum(n for step, n in heads["steps"].items() if int(step) >= 1000)
    factual = max(v for step, v in share["factual"].items() if int(step) >= 64)
    if (
        heads["association"] < 0.5
        or whole["association"] > -0.5
        or heads["before"] >= min(heads["same"], heads["after"])
        or swap["own"] / swap["own_n"] > swap["other"] / swap["other_n"]
        or not share["all"]["256"] < share["all"]["1000"] < share["all"]["2000"]
        or factual > 0.06
    ):
        raise ValueError("Review the statements about the head columns in Appendix E")
    return dict(
        GroupRuns=swap["runs"],
        HeadShareEarly=f"{100 * share['all']['256']:.0f}",
        HeadShareThousand=f"{100 * share['all']['1000']:.0f}",
        HeadShareTwoThousand=f"{100 * share['all']['2000']:.0f}",
        HeadShareFactual=f"{100 * factual:.0f}",
        HeadDrops=groups["drops_by_512"]["heads"]["n"],
        HeadLowLate=late,
        HeadAssociation=f"{heads['association']:.2f}",
        AllAssociation=f"$-${-whole['association']:.2f}",
        HeadSame=heads["same"],
        HeadBefore=heads["before"],
        HeadAfter=heads["after"],
        HeadOwn=swap["own"],
        HeadOwnN=swap["own_n"],
        HeadOther=swap["other"],
        HeadOtherN=swap["other_n"],
    )


def early_values(em):
    """Macros for the state of the early MLPs and of the text loss over training."""
    rows, lowest, half = em["all"], em["no_context_lowest"], em["half_kept_from"]
    at = rows["128"]
    late = sum(n for step, n in half.items() if int(step) >= 20000)
    reached = sum(n for step, n in em["half_reached_at"].items() if int(step) >= 20000)
    trough = em["half_at_trough"]
    if (
        (em["runs"], em["missing"]) != (30, ["410m-9-40000"])
        or at["early_mlps"] > 0.005
        or abs(at["cka"] - rows["0"]["cka"]) > 0.05
        or abs(at["kept_early_mlps"]) > 0.05
        or max(abs(v) for v in em["kept_by_task"]["128"].values()) > 0.25
        or min(rows[s]["kept_late_mlps"] for s in rows) < 0.8
        or rows["10000"]["kept_early_attention"] > 0.2
        or rows["100000"]["kept_early_mlps"] < 0.8
        or rows["128"]["no_context"] > min(rows[s]["no_context"] for s in rows) + 1e-9
        or len({sum(half.values()), sum(em["half_reached_at"].values()), sum(c["n"] for c in trough.values())}) != 1
        or not 0 < reached < late
        or any(c["half"] for task, c in trough.items() if task != "factual")
        or not 0 < trough["factual"]["half"] < trough["factual"]["n"] / 2
        or max(em["kept_by_task"]["128"], key=em["kept_by_task"]["128"].get) != "factual"
    ):
        raise ValueError("Review the statements about the early MLPs in Appendix D")
    fall = rows["0"]["previous_token"] - rows["143000"]["previous_token"]
    return dict(
        EarlyRuns=em["runs"],
        EarlyChecks=f"{em['checkpoints']:,}".replace(",", "{,}"),
        EarlyWay=f"{100 * at['early_mlps']:.1f}",
        EarlyCkaStart=f"{rows['0']['cka']:.2f}",
        EarlyCkaTrough=f"{at['cka']:.2f}",
        EarlySolved=sum(half.values()),
        EarlyHalfLate=late,
        EarlyFactualHalf=trough["factual"]["half"],
        EarlyFactualRuns=trough["factual"]["n"],
        EarlyFactualKept=f"{em['kept_by_task']['128']['factual']:.2f}",
        NoContextRuns=lowest.get("128", 0) + lowest.get("256", 0),
        NoContextStart=f"{rows['0']['no_context']:.1f}",
        NoContextLow=f"{at['no_context']:.1f}",
        PreviousAtLater=f"{rows['512']['previous_token']:.1f}",
        PreviousShare=f"{100 * (rows['0']['previous_token'] - rows['512']['previous_token']) / fall:.0f}",
        ContextGapTrough=f"{at['previous_token'] - at['full']:.1f}",
        ContextGapEnd=f"{rows['143000']['previous_token'] - rows['143000']['full']:.1f}",
    )


def early_tables(em):
    rows = []
    for step, r in em["all"].items():
        rows.append(
            [
                f"{int(step):,}".replace(",", "{,}"),
                f"{100 * r['early_mlps']:.1f}",
                f"{r['cka']:.2f}",
                f"${short(r['kept_early_mlps'])}$",
                f"${short(r['kept_late_mlps'])}$",
                f"${short(r['kept_early_attention'])}$",
                f"{r['no_context']:.2f}",
                f"{r['previous_token']:.2f}",
                f"{r['full']:.2f}",
            ]
        )
    header = ["Step", r"Way (\%)", "CKA", "Early MLPs", "Late MLPs", "Early att.", "None", "Previous", "Full"]
    return {"early_state": table(header, rows)}


def entry_values(he, types):
    """Macros for the selections at every checkpoint through step 9,000."""
    big, ind, small = he["larger"], he["induction"], he["small"]
    swap, pairs = he["reassignment"], he["landmark_pairs"]
    medium, large = he["overlap"]["pythia-160m"], he["overlap"]["pythia-410m"]
    start, end = map(str, big["window_steps"])
    heads = medium[end]["heads"] + large[end]["heads"]
    shared = medium[end]["heads_shared"] + large[end]["heads_shared"]
    near = ind["first"].get("512", 0) + ind["first"].get("1000", 0)
    cells = he["cells"]
    if (
        (he["n"], he["checkpoints"], he["last_step"]) != (140, 20, 9000)
        or he["budget"] != {"pythia-70m": 1, "pythia-160m": 3, "pythia-410m": 10}
        or big["by_128"]
        or big["window"] < 0.85 * big["entered"]
        or big["below_tenth"] < 0.5 * big["entered"]
        or near < ind["n"] - 1
        or ind["midpoint"].get("1000", 0) < ind["n"] - 1
        or abs(swap["own"] / swap["own_n"] - swap["other"] / swap["other_n"]) > 0.02
        or not medium[start]["mean"] > medium["1000"]["mean"] > medium[end]["mean"]
        or not large[start]["mean"] > large["1000"]["mean"] > large[end]["mean"]
        or shared > 0.3 * heads
        or (pairs["head"], pairs["mlp"]) != (types["head"]["n"], types["mlp"]["n"])
        or pairs["later"] < 0.8 * pairs["head"]
        or pairs["with_induction"] != types["induction"]["with"]["all"]["n"]
        or any(n for task, n in small["entered"].items() if task != "sva4")
        or {t for t in cells if cells[t]["pythia-160m"]["never"] or cells[t]["pythia-410m"]["never"]} != {"factual"}
    ):
        raise ValueError("Review the statements about the entry of heads in Section 5 and Appendix F")
    return dict(
        EntryCheckpoints=he["checkpoints"],
        EntryReproduced=he["landmarks_reproduced"],
        EntryLarger=big["n"],
        EntryEntered=big["entered"],
        EntryNever=big["n"] - big["entered"],
        EntryWindow=big["window"],
        EntryFrom=step_name(start),
        EntryTo=step_name(end),
        EntryBefore=big["before"],
        EntrySame=big["same"],
        EntryAfter=big["after"],
        EntryBelowTenth=big["below_tenth"],
        EntryBelowHalf=big["below_half"],
        EntryInductionN=ind["n"],
        EntryInduction=near,
        EntryInductionMid=ind["midpoint"]["1000"],
        EntryInductionMediumSame=cells["induction"]["pythia-160m"]["same"],
        EntryInductionMediumN=cells["induction"]["pythia-160m"]["n"],
        EntryInductionLargeBefore=cells["induction"]["pythia-410m"]["before"],
        EntryInductionLargeN=cells["induction"]["pythia-410m"]["n"],
        EntryRuns=swap["runs"],
        EntryOwn=swap["own"],
        EntryOwnN=swap["own_n"],
        EntryOther=swap["other"],
        EntryOtherN=swap["other_n"],
        OverlapMediumBefore=share(medium[start]["mean"]),
        OverlapMediumAfter=share(medium[end]["mean"]),
        OverlapLargeBefore=share(large[start]["mean"]),
        OverlapLargeAfter=share(large[end]["mean"]),
        OverlapMediumSame=medium[start]["identical"],
        OverlapMediumSameAfter=medium[end]["identical"],
        OverlapMediumPairs=medium["pairs"],
        EntryHeads=heads,
        EntryHeadsSolo=heads - shared,
        EntrySmallSelections=small["selections"],
        EntrySmallMlp=small["mlp"],
        EntrySmallSva=small["entered"]["sva4"],
        EntrySmallSvaN=cells["sva4"]["pythia-70m"]["n"],
        IndLater=pairs["with_induction_later"],
    )


def entry_tables(he):
    rows = []
    for task, title in TASK_NAMES.items():
        if rows:
            rows.append(None)
        for model, size in SIZES:
            c = he["cells"][task][model]
            first = {int(s): n for s, n in c["first"].items()}
            rows.append(
                [
                    title if model == SIZES[0][0] else "",
                    size,
                    c["n"],
                    sum(n for s, n in first.items() if s <= 256),
                    first.get(512, 0),
                    first.get(1000, 0),
                    first.get(2000, 0),
                    sum(n for s, n in first.items() if s > 2000),
                    c["never"],
                    step_name(c["midpoint_median"]),
                    c["before"],
                    c["below_tenth"],
                ]
            )
    header = ["Task", "Size", "N", "256", "512", "1{,}000", "2{,}000", "Later", "None", "Midpoint", "Before", "Below 10\\%"]
    tables = {"head_entry": table(header, rows, left=2)}
    rows = []
    for step in ("64", "128", "256", "512", "1000", "2000", "3000", "4000", "9000"):
        row = [step_name(step)]
        row += [he["with_head"][model][step] for model, _ in SIZES]
        row += [share(he["overlap"][model][step]["mean"]) for model, _ in SIZES]
        for model in ("pythia-160m", "pythia-410m"):
            o = he["overlap"][model][step]
            row.append(f"{o['heads'] - o['heads_shared']}/{o['heads']}" if o["heads"] else "---")
        rows.append(row)
    header = ["Step", "70M", "160M", "410M", "70M", "160M", "410M", "160M", "410M"]
    groups = [("", 1), ("Selections with a head", 3), ("Mean overlap of two tasks", 3), ("Heads of one task only", 2)]
    tables["head_steps"] = table(header, rows, groups=groups)
    return tables


def rank_detail_tables(co, diag):
    lags, scaled = co["primary"]["lags"], co["scaled"]
    rows = []
    for key, name in [*TASK_NAMES.items(), ("all", "All tasks")]:
        if rows:
            rows.append(None)
        for lag, label in LAG_NAMES.items():
            cell = lags[lag][key]
            rows.append(
                [
                    name if lag == "-2" else "",
                    label,
                    percent(cell["own"]["estimate"]),
                    percent(cell["others"]["estimate"]),
                    percent(cell["difference"]["estimate"]),
                    percent_interval(cell["difference"]),
                    percent(cell["rise"]["estimate"]),
                ]
            )
    by_lag = table(
        ["Target", "Interval", "Own", "Others", "Diff.", r"95\% interval", "Score rise"], rows, left=2
    )

    def scaled_row(title, lag, key):
        r, u = scaled["raw"][lag][key], scaled["unit"][lag][key]
        if r["n"] != u["n"]:
            raise ValueError("Raw and unit-norm rows use different targets")
        return [
            title,
            r["n"],
            percent(r["difference"]["estimate"]),
            percent_interval(r["difference"]),
            percent(u["own"]["estimate"]),
            percent(u["others"]["estimate"]),
            percent(u["difference"]["estimate"]),
            percent_interval(u["difference"]),
        ]

    rows = [scaled_row(name, "0", key) for key, name in TASK_NAMES.items()]
    rows += [None, scaled_row("All tasks", "0", "all"), None]
    rows += [
        scaled_row("Induction, two before", "-2", "induction"),
        scaled_row("Induction, one before", "-1", "induction"),
    ]
    by_scale = table(
        ["Target", "N", "Raw diff.", r"95\% interval", "Own", "Others", "Unit diff.", r"95\% interval"],
        rows,
    )
    rows = []
    for key, name in [*TASK_NAMES.items(), (None, "All tasks")]:
        cell = diag["by_task"][key] if key else diag["all"]
        if not key:
            rows.append(None)
        drops = cell["drops"]
        rows.append(
            [name, cell["n"] if key else sum(diag["by_task"][t]["n"] for t in TASK_NAMES)]
            + [drops[k]["by_512"] for k in ("raw", "unit", "floor")]
            + [drops[k]["by_9000"] for k in ("unit", "floor")]
        )
    by_task = table(
        ["Task", "N", "Raw", "Unit norm", "Median floor", "Unit by 9,000", "Floor by 9,000"], rows
    )
    return {
        "rank_lags": by_lag,
        "rank_scaled": by_scale,
        "scale_tasks": by_task,
    }


def rank_change_tables(co):
    paired = co["primary"]["paired"]
    rows = []
    for key, name in [*TASK_NAMES.items(), (None, "All tasks")]:
        cell = paired["by_task"][key] if key else paired["all"]
        if not key:
            rows.append(None)
        sizes = [
            percent((paired["by_stratum"][s][key] if key else paired["by_stratum"][s]["all"])["difference"]["estimate"])
            for s, _ in SIZES
        ]
        rows.append(
            [
                name,
                cell["n"],
                percent(cell["own"]["estimate"]),
                percent(cell["others"]["estimate"]),
                percent(cell["difference"]["estimate"]),
                percent_interval(cell["difference"]),
                cell["falls"],
                cell["falls_most"],
                *sizes,
            ]
        )
    by_task = table(
        ["Target", "N", "Own", "Others", "Diff.", r"95\% interval", "Falls", "Most", "70M", "160M", "410M"],
        rows,
        groups=[("", 2), ("Rank change", 2), ("Own minus others", 2), ("Targets whose own rank", 2), ("Own minus others by size", 3)],
    )
    rows = []
    for key, name in [
        ("primary", "24 complete runs"),
        ("common", "30 runs, 33 checkpoints"),
        ("py0", "Three runs, seed 0"),
        ("py3", "Three runs, seed 3"),
        ("py4", "Three runs, seed 4"),
    ]:
        cell = co[key]["paired"]["all"]
        if key == "py0":
            rows.append(None)
        rows.append(
            [
                name,
                cell["n"],
                percent(cell["own"]["estimate"]),
                percent(cell["others"]["estimate"]),
                percent(cell["difference"]["estimate"]),
                percent_interval(cell["difference"]) if cell["difference"]["interval"] else "---",
                cell["falls"],
                cell["falls_most"],
            ]
        )
    panels = table(["Panel", "N", "Own", "Others", "Diff.", r"95\% interval", "Falls", "Most"], rows)
    return {"rank_change": by_task, "rank_change_panels": panels}


def contrast(prefix, cell, ci=True):
    """Two macros for a contrast between own and other components and its interval."""
    out = {prefix + "U": short(cell["estimate"])}
    if ci:
        if cell["runs"] < 5:
            raise ValueError(f"Too few runs for the interval of {prefix}")
        out[prefix + "CI"] = short_interval(cell)
    return out


def type_values(ct, landmarks, sets, controls):
    """Macros for the unique-component contrast by task and by the type of the components."""
    bottom, half = ct["primary"]["bottom"], ct["primary"]["half"]
    five, fresh = bottom["five"], bottom["fresh"]
    heads = ct["heads"]["primary"]
    whole = landmarks["primary"]["bottom"]["five"]["whole_different"]
    ind, rest = five["induction"]["with"], five["induction"]["without"]
    fresh_ind, fresh_rest = fresh["induction"]["with"]["all"], fresh["induction"]["without"]["all"]
    side = ind["head_by_side"]
    steps = [run["induction"]["step"] for run in sets["bottom"].values()]
    by_size = heads["bottom"]["by_stratum"]
    common = ct["common"]["bottom"]["five"]["induction"]

    def above(cell):
        return cell["interval"][0] > 0

    def covers(cell):
        return cell["interval"][0] < 0 < cell["interval"][1]

    # Every statement of Section 5 and of the appendix about the sign of a contrast.
    if (
        half["five"]["head"]["n"]
        or heads["half"]["heads"]
        or ind["mlp"]["n"]
        or fresh["induction"]["with"]["mlp"]["n"]
        or not all(map(above, (five["all"], ind["all"], fresh_ind, five["head"], fresh["head"])))
        or not all(map(covers, (rest["all"], rest["mlp"], rest["head"], fresh_rest, half["five"]["all"])))
        or not covers(whole)
        or not above(side["source"])
        or not (covers(side["target"]) and side["target"]["estimate"] > 0)
        or not covers(half["five"]["induction"]["with"]["all"])
        or not above(common["with"]["all"])
        or not covers(common["without"]["all"])
    ):
        raise ValueError("Review the statements about pairs with and without Induction")
    for panel in ("primary", "common", "full"):
        for batch in ("five", "fresh"):
            cell = ct[panel]["bottom"][batch]
            if not covers(cell["mlp"]) or not above(cell["head"]):
                raise ValueError("Review the statement about MLP pairs and head pairs in every sample")
    if (
        steps.count(1000) != 22
        or steps.count(143000) != 2
        or heads["bottom"]["sets_with_heads"]["induction"] != 14
        or by_size["70m"]
        or heads["bottom"]["early"]["with_heads"]
        or any("m0" not in c["top"] for run in sets["bottom"].values() for c in run.values())
    ):
        raise ValueError("Review the heads in the Bottom selections")
    others = sorted(
        (task, c["step"])
        for run in sets["bottom"].values()
        for task, c in run.items()
        if task != "induction" and any(x[0] == "h" for x in c["top"])
    )
    if others != [("docstring", 110000), ("ioi", 512), ("ioi", 512), ("ioi", 512), ("sva4", 512), ("sva4", 9000)]:
        raise ValueError(f"Review the heads outside Induction: {others}")
    cue = [x for x in sets["bottom"]["410m-1234"]["induction"]["top"] if x[0] == "h"]
    if sorted(cue) != ["h11.14", "h5.2", "h5.9"]:
        raise ValueError("Review the heads named in the appendix on the cue")
    kinds = heads["bottom"]
    pairs = controls["sets"]["pairs"]
    values = dict(
        UniqueShort=short(five["all"]["estimate"]),
        UniqueShortCI=short_interval(five["all"]),
        UniqueOwnShort=f"{five['all']['own']:.2f}",
        UniqueOtherShort=f"{five['all']['other']:.2f}",
        WholeShort=short(whole["estimate"]),
        WholeShortCI=short_interval(whole),
        DiffPairs=five["all"]["n"],
        SamePairs=pairs["identical"],
        EndPairs=pairs["at_the_end"],
        EndTargets=controls["sets"]["targets"]["at_the_end"],
        SelectedSlots=kinds["slots"],
        BottomHeads=kinds["heads"],
        BottomMlps=kinds["slots"] - kinds["heads"],
        InitShared=controls["sets"]["targets"]["initial_shared"],
        IndN=ind["all"]["n"],
        FreshIndN=fresh_ind["n"],
        FreshRestN=fresh_rest["n"],
        HeadsInduction=kinds["by_task"]["induction"],
        HeadSetsInduction=kinds["sets_with_heads"]["induction"],
        IndBottomThousand=steps.count(1000),
        LateWithHeads=kinds["late"]["with_heads"],
    )
    for prefix, cell in {
        "Ind": ind["all"],
        "Rest": rest["all"],
        "FreshInd": fresh_ind,
        "FreshRest": fresh_rest,
        "HalfInd": half["five"]["induction"]["with"]["all"],
        "CommonInd": common["with"]["all"],
        "CommonRest": common["without"]["all"],
    }.items():
        values.update(contrast(prefix, cell))
    if set(five["by_stratum"]) != {"160m", "410m"} or not (
        above(five["by_stratum"]["160m"]["without_induction"])
        and covers(five["by_stratum"]["410m"]["without_induction"])
        and all(covers(g["without_induction"]) for g in fresh["by_stratum"].values())
    ):
        raise ValueError("Review the pairs without Induction by model size")
    # Bottom as the first entry into the lowest tenth of the rank's range.
    earlier = ct["primary"]["earlier_rule"]["five"]
    values.update(
        EarlierSets=landmarks["primary"]["earlier_selection"]["set_changed"],
        EarlierN=earlier["all"]["n"],
        **contrast("Earlier", earlier["all"]),
        **contrast("EarlierHead", earlier["head"], ci=False),
        **contrast("EarlierMlp", earlier["mlp"], ci=False),
    )
    return values


def type_tables(ct):
    def cells(title, kind, cell):
        if not cell["n"]:
            return None
        return [
            title,
            kind,
            cell["n"],
            cell["runs"],
            f"{cell['own']:.2f}",
            f"{cell['other']:.2f}",
            estimate_cell(cell["estimate"]),
            # A run bootstrap says little when fewer than five runs contribute.
            interval_cell(cell) if cell["interval"] and cell["runs"] >= 5 else "---",
        ]

    header = ["Sample", "Unique components", "Pairs", "Runs", "Own", "Other", "$U$", r"95\% interval"]
    rows = []
    for panel, batch, name in [
        ("primary", "five", "24 runs, selection"),
        ("primary", "fresh", "24 runs, held-out"),
        ("common", "five", "30 runs, selection"),
        ("common", "fresh", "30 runs, held-out"),
        ("full", "five", "29 runs, selection"),
    ]:
        if rows:
            rows.append(None)
        block = [
            cells(name, "Bottom, MLPs only", ct[panel]["bottom"][batch]["mlp"]),
            cells("", "Bottom, with a head", ct[panel]["bottom"][batch]["head"]),
            cells("", "Half, MLPs only", ct[panel]["half"][batch]["mlp"]),
            cells("", "Half, with a head", ct[panel]["half"][batch]["head"]),
        ]
        block = [r for r in block if r]
        block[0][0] = name
        rows.extend(block)
    by_type = table(header, rows, left=2)
    five = ct["primary"]["bottom"]["five"]
    ind, rest = five["induction"]["with"], five["induction"]["without"]
    rows = [
        cells("With Induction", "With a head", ind["head"]),
        cells("Without Induction", "MLPs only", rest["mlp"]),
        cells("", "With a head", rest["head"]),
    ]
    for name, key in (("160M", "160m"), ("410M", "410m")):
        group = five["by_stratum"][key]
        rows += [
            None,
            cells(name + ", with Induction", "All", group["with_induction"]),
            cells(name + ", without Induction", "All", group["without_induction"]),
        ]
    rows += [
        None,
        cells("Induction is the target", "With a head", ind["head_by_side"]["target"]),
        cells("Induction is the other task", "With a head", ind["head_by_side"]["source"]),
        None,
        cells("Head in the target's set", "With a head", five["side"]["target"]),
        cells("Head in the other set", "With a head", five["side"]["source"]),
        cells("Heads in both sets", "With a head", five["side"]["both"]),
    ]
    split = table(["Subset", *header[1:]], rows, left=2)
    return {"component_types": by_type, "type_split": split}


def selection_effects(primary):
    """One ordered set of estimates for the forest plot and the appendix."""
    bottom = primary["bottom"]["five"]
    half = primary["half"]["five"]
    pair = primary["half_minus_bottom"]["five"]
    support = pair["support"]
    return [
        ("A", "Bottom", "Whole sets", bottom["whole_different"]),
        ("A", "Bottom", "Unique components", bottom["different"]),
        ("A", "Half", "Whole sets", half["whole_different"]),
        ("A", "Half", "Unique components", half["different"]),
        ("B", "Bottom", "Unique components", support["bottom_only"]),
        ("B", "Half", "Unique components", support["half_only"]),
        ("C", "Bottom", "Unique components", support["shared_bottom"]),
        ("C", "Half", "Unique components", support["shared_half"]),
        ("C", "Half − Bottom", "Unique components", pair["different"]),
    ]


POINT_NAMES = {"start": "Start", "middle": "Middle", "end": "End"}


def matched_values(mp):
    """Counts for the comparison of matching points on the two curves."""
    p, panels, sens = mp["panels"]["primary"], mp["panels"], mp["sensitivity"]
    first = {k: p["points"][k]["all"]["first"] for k in POINT_NAMES}
    batches = [panels[b]["points"][k]["all"]["first"] for b in ("py0", "py3", "py4") for k in POINT_NAMES]
    others = [p["points"][k]["other"] / p["points"][k]["other_n"] for k in POINT_NAMES]
    end = p["points"]["end"]["by_task"]
    rank_steps, score_steps = mp["bottom"]["steps"]["rank"], mp["bottom"]["steps"]["score"]
    rest = {t: rank_steps[t] for t in TASK_NAMES if t != "induction"}
    observed = {sens["observed"][k] for k in POINT_NAMES}
    if (
        (p["n"], p["complete"]) != (140, 24)
        or min(others) < 0.95
        or min(first.values()) < 0.93 * p["n"]
        or any(end[t]["score_median"] - end[t]["rank_median"] < 2000 for t in end)
        or set(rank_steps["induction"]) != {"1000", "143000"}
        or rank_steps["factual"] != {"128": 29}
        or len(observed) != 1
        or any(
            sens[k][q] != sens["default"][q]
            for k in ("linear_step", "baseline_1", "baseline_5")
            for q in POINT_NAMES
        )
    ):
        raise ValueError("Review the comparison of matching points in Section 4.1 and Appendix C")
    values = dict(
        MatchedLow=min(first.values()),
        MatchedAll=p["all_three"],
        MatchedOtherN=p["points"]["start"]["other_n"],
        MatchedBatchLow=min(batches),
        MatchedBatchHigh=max(batches),
        MatchedLag=p["n"] - first["end"],
        BottomInductionThousand=rank_steps["induction"]["1000"],
        BottomInductionFinal=rank_steps["induction"]["143000"],
        BottomInductionSame=mp["bottom"]["midpoint"]["by_task"]["induction"]["same"],
        BottomEarly=sum(n for t in rest.values() for step, n in t.items() if int(step) <= 512),
        BottomOthers=sum(sum(t.values()) for t in rest.values()),
        TopFactualFinal=score_steps["factual"]["143000"],
        ParticipationSame=sens["summaries"]["participation"]["same"]["end"],
    )
    for size, name in (("pythia-70m", "Small"), ("pythia-160m", "Medium"), ("pythia-410m", "Large")):
        cell = p["by_size"][size]
        values["Lag" + name] = cell["n"] - cell["end"]
    for key, name in POINT_NAMES.items():
        cell = p["points"][key]
        low, high = (100 * v for v in p["intervals"][key])
        common = panels["common"]["points"][key]
        values.update(
            {
                "Matched" + name: cell["all"]["first"],
                "MatchedSame" + name: cell["all"]["same"],
                "MatchedOther" + name: cell["other"],
                "MatchedCommon" + name: common["all"]["first"],
                "Share" + name: f"{low:.1f}--{high:.1f}\\%",
                "SwapOwn" + name: cell["own"],
                "Participation" + name: sens["summaries"]["participation"][key],
            }
        )
    values["IndScaledTies"] = sens["scaled"]["unit"]["by_task"]["induction"]["same"]["middle"]
    for label, key in (("Three", "py3"), ("Four", "py4")):
        cell = mp["prompts"][key]
        values["PromptBottom" + label] = cell["bottom"]
        values["PromptTop" + label] = cell["top"]
        if cell["order"] != {"start": 1, "middle": 1, "end": 0}:
            raise ValueError("Review the changes of order between prompt batches")
    if any(mp["implementations"][k] for k in ("bottom", "top")) or any(mp["implementations"]["order"].values()):
        raise ValueError("The two implementations no longer agree on the matching points")
    return values


def spread(pair):
    low, high = pair
    return str(low) if low == high else f"{low}--{high}"


def matched_table(mp):
    def cells(blocks):
        return [b["first"] for b in blocks] + ["/".join(str(b["same"]) for b in blocks)]

    keys = list(POINT_NAMES)
    p = mp["panels"]["primary"]["points"]
    rows = [
        [name, p["start"]["by_task"][t]["n"], *cells([p[k]["by_task"][t] for k in keys]), "--"]
        for t, name in TASK_NAMES.items()
    ]
    samples = [
        ("primary", "All tasks"),
        ("common", "All 30 runs"),
        ("py0", "Prompt seed 0"),
        ("py3", "Prompt seed 3"),
        ("py4", "Prompt seed 4"),
    ]
    rows.append(None)
    for key, name in samples:
        q = mp["panels"][key]["points"]
        shares = "/".join(f"{100 * q[k]['other'] / q[k]['other_n']:.0f}" for k in keys)
        rows.append([name, mp["panels"][key]["n"], *cells([q[k]["all"] for k in keys]), shares + r"\%"])
    return table(["Sample", "N", "Start", "Middle", "End", "Same", "Other curves"], rows)


def point_tables(mp):
    """Median steps of the three points, and the lead counts under other choices."""
    p, sens = mp["panels"]["primary"]["points"], mp["sensitivity"]
    rows = []
    for t, name in TASK_NAMES.items():
        row = [name]
        for curve in ("rank_median", "score_median"):
            row += [step_name(round(p[k]["by_task"][t][curve])) for k in POINT_NAMES]
        rows.append(row)
    times = table(
        ["Task", "Rank start", "Half", "Bottom", "Score start", "Midpoint", "Top"], rows
    )

    def line(group, name, cell):
        return [group, name, *(cell.get(k, "--") for k in POINT_NAMES)]

    rows = [
        line("Main analysis", "", sens["default"]),
        None,
        line("Start", r"at 5\% or 20\% of the change", {"start": "/".join(str(sens["start"][k]) for k in ("0.05", "0.2"))}),
        line("Middle", r"at 40\% or 60\% of the change", {"middle": "/".join(str(sens["middle"][k]) for k in ("0.4", "0.6"))}),
        line("End", r"entry into the last 5\%, 10\% or 20\% of the range", {"end": "/".join(str(sens["end"][k]) for k in ("0.05", "0.1", "0.2"))}),
        None,
        line("Baseline", "first observation, or mean of the first five", sens["baseline_1"]),
        line("Interpolation", "in step", sens["linear_step"]),
        line("", "none, first checkpoint beyond the threshold", sens["observed"]),
        None,
        line("Checkpoints", "25-point grid", sens["grid_25"]),
        line("", "one interior checkpoint omitted", {k: spread(sens["one_out"][k]) for k in POINT_NAMES}),
        None,
        line("Summary", "participation ratio", sens["summaries"]["participation"]),
        line("", r"singular values that hold 90\%", sens["summaries"]["variance_90"]),
        None,
        line("Columns", "MLP columns only", sens["groups"]["mlps"]),
        line("", "head columns only", sens["groups"]["heads"]),
        line("", "all but the early MLPs", sens["groups"]["no_early_mlps"]),
    ]
    options = table(["Choice", "Setting", "Start", "Middle", "End"], rows, left=2)
    return {"point_times": times, "point_sensitivity": options}


def factor_name(x):
    """A factor between two times, with one decimal below ten and none above."""
    return f"{x:.1f}" if x < 9.95 else f"{x:.0f}"


def count_name(x):
    """A median count, which is whole or ends in one half."""
    return str(int(x)) if float(x).is_integer() else f"{x:.1f}"


def task_spread_values(mp):
    """How far apart the five tasks of a run lie at the three points."""
    wide = mp["spread"]
    primary, common = wide["primary"], wide["common"]
    start, middle, end = (primary[k] for k in POINT_NAMES)
    others = [wide["start"]["0.05"], wide["start"]["0.2"], wide["observed"]["start"], common["start"]]
    if (
        primary["runs"] != mp["panels"]["primary"]["complete"]
        or common["runs"] != 30
        or start["closer"] != primary["runs"]
        or any(c["closer"] != c["runs"] for c in others)
        or min(start["interval"][0], middle["interval"][0]) <= 1
        or not end["interval"][0] < 1 < end["interval"][1]
        or not middle["closer"] > end["closer"]
    ):
        raise ValueError("Review the text on the spread of the points across the tasks of a run")
    return dict(
        SpreadRankStart=factor_name(start["rank"]),
        SpreadScoreStart=factor_name(start["score"]),
    )


def task_spread_table(mp):
    wide = mp["spread"]
    primary = wide["primary"]

    def row(name, c):
        cells = [name, c["runs"], factor_name(c["rank"]), factor_name(c["score"]), c["closer"]]
        if "ratio" not in c:
            return cells + ["--", "--"]
        low, high = map(factor_name, c["interval"])
        return cells + [
            f"{factor_name(c['ratio'])} ({low}--{high})",
            f"{count_name(c['rank_checkpoints'])}/{count_name(c['score_checkpoints'])}",
        ]

    rows = [row(name, primary[k]) for k, name in POINT_NAMES.items()]
    rows.append(None)
    rows += [
        row(r"Start at 5\% of the change", wide["start"]["0.05"]),
        row(r"Start at 20\% of the change", wide["start"]["0.2"]),
        row("Start without interpolation", wide["observed"]["start"]),
        row("Start on all 30 runs", wide["common"]["start"]),
    ]
    rows.append(None)
    rows += [row("Start at " + label, primary["start"]["by_size"][key]) for key, label in SIZES]
    return table(
        ["Point", "Runs", "Rank", "Score", "Closer", r"Ratio (95\% interval)", "Checkpoints"], rows
    )


def norm_split_values(ns):
    """The early fall with the norms or the directions of initialization."""
    whole = ns["all"]
    fall, later = whole["decline"]["64"], whole["decline"]["128"]
    parts = whole["parts"]["64"]
    shares = ns["norm_shares"]
    if (
        (ns["n"], ns["checkpoints"], ns["deadline"]) != (140, 34, 512)
        or whole["drop"]["raw"] != ns["n"]
        or whole["drop"]["norms"] != ns["n"]
        or ns["by_task"]["induction"]["drop"]["directions"] != 0
        or fall["norms"] < 2 * fall["directions"]
        or later["norms"] < 2 * later["directions"]
        or shares["64"]["early_mlp"] <= shares["0"]["early_mlp"]
    ):
        raise ValueError("Review the text on column norms and directions")
    return dict(
        SplitNormsFall=f"{100 * fall['norms']:.1f}",
        SplitDirectionsFall=f"{100 * fall['directions']:.1f}",
        SplitNormsLater=f"{100 * later['norms']:.1f}",
        SplitDirectionsLater=f"{100 * later['directions']:.1f}",
        SplitDirectionsDrop=whole["drop"]["directions"],
        SplitNormsPart=f"{abs(100 * parts['norms']):.1f}",
        SplitDirectionsPart=f"{abs(100 * parts['directions']):.1f}",
        SplitNormsLarger=parts["norms_larger"],
        SplitNormsLargerLater=whole["parts"]["128"]["norms_larger"],
        NormShareStart=f"{100 * shares['0']['early_mlp']:.0f}",
        NormShareDrop=f"{100 * shares['64']['early_mlp']:.0f}",
    )


def norm_split_table(ns):
    def row(name, c):
        fall = c["decline"]["64"]
        return [
            name,
            c["n"],
            *(f"{100 * fall[k]:.1f}" + r"\%" for k in ("raw", "norms", "directions")),
            c["drop"]["norms"],
            c["drop"]["directions"],
            c["parts"]["64"]["norms_larger"],
        ]

    rows = [row(name, ns["by_task"][t]) for t, name in TASK_NAMES.items()]
    rows.append(None)
    rows += [row(label, ns["by_size"][key]) for key, label in SIZES]
    rows.append(None)
    rows.append(row("All", ns["all"]))
    return table(
        ["Group", "N", "Data", "Norms", "Directions", "Drop, norms", "Drop, directions", "Norms larger"],
        rows,
    )


def layer_values(entry):
    """Layers of the heads and MLPs that the tasks select from step 1,000 on. Layers count from one."""
    layers = entry["layers"]
    medium, large = layers["cells"]["pythia-160m"], layers["cells"]["pythia-410m"]
    if (layers["from_step"], layers["checkpoints"]) != (1000, 9):
        raise ValueError("Review the steps of the layer counts")
    values = {}
    top = {}
    for task, name in TASK_NAMES.items():
        heads = medium[task]["heads"]
        first, second = sorted(sorted(range(len(heads)), key=lambda i: -heads[i])[:2])
        top[task] = (first + 1, second + 1)
        values["LayerHeads" + name] = sum(heads)
        if task != "factual":
            values["LayerPair" + name] = f"{first + 1} and {second + 1}"
            values["LayerShare" + name] = f"{100 * (heads[first] + heads[second]) / sum(heads):.0f}"
    modal = {task: {int(k) + 1 for k in medium[task]["modal"] if k != "none"} for task in TASK_NAMES}
    first_mlp = sum(c["mlps"][0] for cells in (medium, large) for c in cells.values())
    selections = sum(c["n"] * layers["checkpoints"] for cells in (medium, large) for c in cells.values())
    deepest = max(i for i, n in enumerate(large["induction"]["heads"]) if n) + 1
    if (
        top["induction"] != (4, 5)
        or top["sva4"] != (11, 12)
        or top["ioi"] != (8, 9)
        or top["docstring"] != (4, 6)
        or modal["induction"] != {4, 5}
        or modal["sva4"] != {11, 12}
        or not modal["ioi"] <= {7, 8, 9, 10}
        or sum(medium["factual"]["heads"]) > 5
        or selections - first_mlp != 1
        or deepest > 16
    ):
        raise ValueError("Review the text on the layers of the selected components")
    values.update(
        LayerFirstMlp=first_mlp,
        LayerSelections=selections,
        LayerInductionDeepest=deepest,
        LayerRuns=medium["induction"]["n"],
    )
    return values


def later_values(ns, mp):
    """The rise of the rank after its lowest value, and the rise of the score after Bottom."""
    rising, shares = ns["rise"], ns["norm_shares"]
    after = mp["bottom"]["rise_after"]
    others = [c for task, c in after["by_task"].items() if task != "induction"]
    if (
        rising["all"]["rising"] < 135
        or rising["all"]["share"] < 0.75
        or min(c["norms_larger"] / c["rising"] for c in rising["by_task"].values()) < 0.6
        or shares["2000"]["early_mlp"] >= shares["512"]["early_mlp"]
        or after["by_task"]["induction"]["median"] > 0.25
        or min(c["median"] for c in others) < 0.9
        # Appendix D.1: the norms carry more of the rise than the directions in every
        # combination of task and size but Factual and Docstring at 410M.
        or {
            (task, model)
            for task, cells in rising["cells"].items()
            for model, c in cells.items()
            if c["directions"] > c["norms"]
        }
        != {("factual", "pythia-410m"), ("docstring", "pythia-410m")}
    ):
        raise ValueError("Review the text on what follows the lowest rank")
    return dict(
        RiseRising=rising["all"]["rising"],
        RiseShare=f"{100 * rising['all']['share']:.0f}",
        RiseNormsLarger=rising["all"]["norms_larger"],
        NormShareLate=f"{100 * shares['512']['early_mlp']:.0f}",
        NormShareSpread=f"{100 * shares['2000']['early_mlp']:.0f}",
        AfterBottomMost=sum(c["most"] for c in others),
        AfterBottomOthers=sum(c["n"] for c in others),
        AfterBottomInduction=f"{100 * after['by_task']['induction']['median']:.0f}",
    )


def common_values(cs):
    """Paired interventions for selections that all tasks make at one checkpoint."""
    five, fresh = cs["panels"]["five"], cs["panels"]["fresh"]
    early, late = five["early"], five["late"]
    at = {step: five["by_step"][str(step)]["all"]["unique"]["estimate"] for step in (1000, 10000, cs["steps"][-1])}
    if (
        (cs["runs"], len(cs["steps"]), cs["steps"][-1], cs["validation"]["checkpoints"]) != (24, 34, 143000, 24)
        or cs["validation"]["max_difference"] != 0
        or fresh["early"]["all"]["unique"]["interval"][1] > 0.1
        or early["all"]["unique"]["interval"][0] > 0
        or early["all"]["unique"]["interval"][1] < 0
        or min(late[k]["unique"]["interval"][0] for k in ("all", "induction", "rest")) <= 0
        or min(fresh["late"][k]["unique"]["interval"][0] for k in ("all", "induction", "rest")) <= 0
        or min(c["unique"]["interval"][0] for c in late["by_size"].values()) <= 0
        # At 70M the five tasks make the same selection through step 512.
        or early["by_size"]["70m"]["n"] != 0
        # The contrast grows with the selection step.
        or not at[1000] + 0.1 < at[10000] < at[143000] - 0.1
    ):
        raise ValueError("Review the text on selections at one common checkpoint")
    values = dict(
        SameStepValues=step_name(cs["validation"]["values"]),
        SameStepShared=step_name(cs["validation"]["shared"]),
        SameStepLateN=step_name(late["all"]["n"]),
        SameStepLatePositive=step_name(late["all"]["positive"]),
        SameStepLateOwn=f"{late['all']['own']:.2f}",
        SameStepLateOther=f"{late['all']['other']:.2f}",
        SameStepLateSteps=sum(step >= 1000 for step in cs["steps"]),
        SameStepThousandU=short(at[1000]),
        SameStepTenThousandU=short(at[10000]),
        SameStepFinalU=short(at[143000]),
    )
    cells = {
        "Early": early["all"],
        "Late": late["all"],
        "Fresh": fresh["late"]["all"],
        "FreshInd": fresh["late"]["induction"],
        "FreshRest": fresh["late"]["rest"],
        "LateWhole": {"unique": late["all"]["whole"]},
        **{"Late" + name: late["by_size"][key[7:]] for key, name in zip((k for k, _ in SIZES), ("Small", "Medium", "Large"))},
    }
    for name, c in cells.items():
        values["SameStep" + name + "U"] = short(c["unique"]["estimate"])
        values["SameStep" + name + "CI"] = short_interval(c["unique"])
    return values


def common_table(cs):
    five, fresh = cs["panels"]["five"], cs["panels"]["fresh"]

    def contrast(c):
        if not c["n"]:
            return "--"
        u = c["unique"]
        return f"${short(u['estimate'])}$ ${short_interval(u)}$"

    def row(name, g, h):
        return [name, step_name(g["all"]["n"]), contrast(g["all"]), contrast(g["induction"]), contrast(g["rest"]), contrast(h["all"])]

    rows = [
        row(step_name(s), five["by_step"][str(s)], fresh["by_step"][str(s)])
        for s in cs["steps"]
        if s >= 64
    ]
    rows.insert(4, None)
    rows.insert(14, None)
    rows.append(None)
    rows.append(row("Through 512", five["early"], fresh["early"]))
    rows.append(row("From 1{,}000", five["late"], fresh["late"]))
    return table(["Selection step", "Pairs", "All pairs", "With Induction", "Other pairs", "Held-out prompts"], rows)


def omission_values(groups, ns):
    """Median decline of the rank at step 64 with one group of columns left out."""
    curves = groups["curves"]
    relative = curves["relative"]
    at = curves["steps"].index(64)
    decline = {g: 1 - v[at] for g, v in relative.items()}
    others = ("no_middle_mlps", "no_late_mlps", "no_matched_heads")

    def gap(group, cell=relative):
        """Largest distance to the curve of the whole matrix over all checkpoints."""
        return max(abs(a - b) for a, b in zip(cell[group], cell["all"], strict=True))

    def grows(shares):
        """The share of the early MLPs grows on every task from initialization to step 64."""
        return all(c["early_mlps"][at] >= c["early_mlps"][0] + 0.05 for c in shares.values())

    def sums(shares):
        return all(
            abs(sum(parts) - 1) <= 1e-5
            for groups_of_task in shares.values()
            for parts in zip(*groups_of_task.values(), strict=True)
        )

    sizes = curves["by_size"]
    by_size = {key: {g: 1 - v[at] for g, v in sizes[key]["relative"].items()} for key, _ in SIZES}
    shrink = {key: d["all"] - d["no_early_mlps"] for key, d in by_size.items()}
    if (
        decline["no_early_mlps"] > 0.5 * decline["all"]
        or max(map(gap, others)) > 0.04
        or gap("no_early_mlps") < 0.1
        or not sums(curves["share"])
        or not grows(curves["share"])
        or list(sizes) != [key for key, _ in SIZES]
        or sum(cell["n"] for cell in sizes.values()) != 140
        # Figure 3: the shares add up to one and that of the early MLPs grows in each of the 15 panels.
        or not all(sums(cell["share"]) and grows(cell["share"]) for cell in sizes.values())
        # Figure 4: without the early MLPs the rank falls less at every size, least at 70M.
        or min(shrink.values()) < 0.05
        or min(shrink, key=shrink.get) != SIZES[0][0]
        or any(min(cell["relative"]["no_early_mlps"]) <= min(cell["relative"]["all"]) + 0.04 for cell in sizes.values())
        # The three other omissions stay close to the whole matrix at every size and checkpoint.
        or any(gap(g, cell["relative"]) > 0.04 for cell in sizes.values() for g in others)
        # The declines of the whole matrix agree with those of the split into norms and directions.
        or any(abs(by_size[key]["all"] - ns["by_size"][key]["decline"]["64"]["raw"]) > 5e-5 for key, _ in SIZES)
    ):
        raise ValueError("Review the text on the rank without groups of columns")
    values = dict(
        OmitEarlyAtSixtyFour=f"{100 * decline['no_early_mlps']:.1f}",
        OmitMiddleAtSixtyFour=f"{100 * decline['no_middle_mlps']:.1f}",
        OmitLateAtSixtyFour=f"{100 * decline['no_late_mlps']:.1f}",
        OmitHeadsAtSixtyFour=f"{100 * decline['no_matched_heads']:.1f}",
    )
    for (key, _), name in zip(SIZES, ("Small", "Medium", "Large"), strict=True):
        values["OmitEarly" + name] = f"{100 * by_size[key]['no_early_mlps']:.1f}"
        values["WholeFall" + name] = f"{100 * ns['by_size'][key]['decline']['64']['raw']:.1f}"
    return values


def matrix_values(co):
    """Mean change of every rank over the interval in which each score crosses its midpoint."""
    matrix = co["primary"]["matrix"]
    by_task = co["primary"]["paired"]["by_task"]
    own = {t: matrix[t][t] for t in TASK_NAMES}
    others = [matrix[t][u] for t in TASK_NAMES for u in TASK_NAMES if u != t]
    lowest = {t for t in TASK_NAMES if min(matrix[t], key=matrix[t].get) == t}
    if (
        any(abs(own[t] - by_task[t]["own"]["estimate"]) > 1e-6 for t in TASK_NAMES)
        or max(own.values()) >= 0
        or min(own, key=own.get) != "induction"
        or max(own, key=own.get) != "factual"
        or set(TASK_NAMES) - lowest != {"factual"}
        or min(matrix["factual"], key=matrix["factual"].get) != "sva4"
        # Outside the interval of the midpoint the own rank rises on average.
        or any(co["primary"]["lags"][lag]["all"]["own"]["estimate"] <= 0 for lag in ("-2", "-1", "1"))
        or co["primary"]["lags"]["0"]["all"]["own"]["estimate"] >= 0
    ):
        raise ValueError("Review the text on the rank changes of all pairs of tasks")
    return dict(
        CoOwnLargest=points(own["induction"]),
        CoOwnSmallest=points(own["factual"]),
        CoOthersRising=sum(v > 0 for v in others),
        CoOthersCells=len(others),
    )


def matrix_table(co):
    matrix = co["primary"]["matrix"]

    def cell(target, task):
        value = f"{100 * matrix[target][task]:+.1f}"
        return r"$\mathbf{" + value + "}$" if task == target else f"${value}$"

    rows = [[name, *(cell(target, task) for task in TASK_NAMES)] for target, name in TASK_NAMES.items()]
    return table(["Midpoint of", *TASK_NAMES.values()], rows, groups=[("", 1), (r"Change in the rank of (\% of its range)", 5)])


def overlap_values(entry, known):
    """Overlap of the selections of two tasks of a run before and after heads enter, and at the end."""
    curve = entry["overlap_curve"]

    def at(model, step):
        return curve[model][str(step)]

    small, medium, large = (k for k, _ in SIZES)
    if (
        share(at(medium, 512)) != known["OverlapMediumBefore"]
        or share(at(medium, 2000)) != known["OverlapMediumAfter"]
        or share(at(large, 512)) != known["OverlapLargeBefore"]
        or share(at(large, 2000)) != known["OverlapLargeAfter"]
        or any(at(m, 2000) > at(m, 512) - 0.2 for m in (small, medium, large))
        or any(at(small, s) != 1 for s in (0, 128, 512))
        or at(medium, 143000) < at(medium, 2000) + 0.2
        or at(large, 143000) > at(large, 2000)
    ):
        raise ValueError("Review the text on the overlap between tasks over training")
    at_128 = entry["layers_at"]["128"]
    cells = [c for model in at_128.values() for c in model.values()]
    if any(sum(c["heads"]) for c in cells) or any(c["mlps"][0] != c["n"] for c in cells):
        raise ValueError("Review the text on the selections at step 128")
    return dict(
        OverlapSmallAfter=share(at(small, 2000)),
        OverlapSmallFinal=share(at(small, 143000)),
        OverlapMediumFinal=share(at(medium, 143000)),
        OverlapLargeFinal=share(at(large, 143000)),
    )


def without_values(cs):
    """The contrast at common checkpoints with all pairs of one task left out, for every task."""
    five, fresh = cs["panels"]["five"], cs["panels"]["fresh"]
    late = five["late"]["without"]
    low, high = (pick(late, key=lambda t: late[t]["unique"]["estimate"]) for pick in (min, max))

    if (
        (low, high) != ("sva4", "factual")
        or min(c["unique"]["interval"][0] for c in late.values()) <= 0
        or min(c["unique"]["interval"][0] for c in fresh["late"]["without"].values()) <= 0
        or max(c["unique"]["interval"][0] for c in five["early"]["without"].values()) > 0
        or late["induction"] != five["late"]["rest"]
    ):
        raise ValueError("Review the text on the contrast without one task")
    return dict(
        WithoutLowU=short(late[low]["unique"]["estimate"]),
        WithoutLowCI=short_interval(late[low]["unique"]),
        WithoutHighU=short(late[high]["unique"]["estimate"]),
        WithoutHighCI=short_interval(late[high]["unique"]),
    )


def without_table(cs):
    five, fresh = cs["panels"]["five"], cs["panels"]["fresh"]

    def contrast(c):
        u = c["unique"]
        return f"${short(u['estimate'])}$ ${short_interval(u)}$"

    rows = []
    for task, name in TASK_NAMES.items():
        held = fresh["late"]["without"].get(task)
        rows.append(
            [
                name,
                step_name(five["late"]["without"][task]["n"]),
                contrast(five["early"]["without"][task]),
                contrast(five["late"]["without"][task]),
                contrast(held) if held else "--",
            ]
        )
    rows.append(None)
    rows.append(
        [
            "None",
            step_name(five["late"]["all"]["n"]),
            contrast(five["early"]["all"]),
            contrast(five["late"]["all"]),
            contrast(fresh["late"]["all"]),
        ]
    )
    return table(
        ["Task left out", "Pairs", "Through 512", "From 1{,}000", "From 1{,}000"],
        rows,
        groups=[("", 2), ("Selection prompts", 2), ("Held-out prompts", 1)],
    )


def logits(x):
    """A score or an effect in logits with two decimals, in math mode."""
    return f"${round(x, 2) + 0.0:.2f}$"


def after_top_table(at):
    """Scores and the effect of the largest head from Top to the final checkpoint, by task and size."""
    panel = at["panels"]["top"]

    def cells(c):
        if not c["later"]:
            return ["--"] * 7
        h = c["head"]
        return [f"{100 * c['fall']:.0f}" + r"\%", *map(logits, c["score"]), *map(logits, h["effect"]), *map(logits, h["without"])]

    rows = []
    for task, title in TASK_NAMES.items():
        for model, size in SIZES:
            c = panel["cells"][task][model]
            rows.append([title if model == SIZES[0][0] else "", size, c["n"], c["later"], *cells(c)])
        rows.append(None)
    for model, size in SIZES:
        c = panel["by_size"][model]
        rows.append(["All tasks" if model == SIZES[0][0] else "", size, c["n"], c["later"], *cells(c)])
    header = ["Task", "Size", "N", "Later", "Fall", "Top", "End", "Top", "End", "Top", "End"]
    groups = [("", 5), ("Score", 2), ("Effect of the head", 2), ("Score without the head", 2)]
    return table(header, rows, left=2, groups=groups)


def rebound_table(ns):
    """The rise of the rank after its lowest value, split between norms and directions, by task and size."""
    rising = ns["rise"]

    def part(x):
        """A change of the rank with one decimal, in math mode and without a negative zero."""
        return f"${round(x, 1) + 0.0:.1f}$"

    def cells(c):
        if not c["rising"]:
            return ["--"] * 4
        return [part(c["total"]), part(c["norms"]), part(c["directions"]), c["norms_larger"]]

    rows = []
    for task, title in TASK_NAMES.items():
        for model, size in SIZES:
            c = rising["cells"][task][model]
            rows.append([title if model == SIZES[0][0] else "", size, c["n"], c["rising"], *cells(c)])
        rows.append(None)
    for model, size in SIZES:
        c = rising["by_size"][model]
        rows.append(["All tasks" if model == SIZES[0][0] else "", size, c["n"], c["rising"], *cells(c)])
    header = ["Task", "Size", "N", "Rising", "Total", "Norms", "Directions", "Norms larger"]
    return table(header, rows, left=2, groups=[("", 4), ("Median rise of the rank", 3), ("", 1)])


def after_top_values(at):
    """Scores and largest components from Top, or from step 10,000, to the final checkpoint."""
    top, fixed = at["panels"]["top"], at["panels"]["fixed"]
    whole, sizes = top["all"], [top["by_size"][key] for key, _ in SIZES]
    small, medium, large = sizes
    induction = fixed["cells"]["induction"]
    lost = [induction[key]["head"]["without_lower"] for key in ("pythia-70m", "pythia-160m")]
    runs = [induction[key]["n"] for key in ("pythia-70m", "pythia-160m")]
    falls = [c["fall"] for c in sizes]
    if (
        at["fixed_step"] != 10000
        or (at["trajectories"], fixed["all"]["later"]) != (140, 140)
        or whole["score_lower"] != whole["later"]
        or top["by_task"]["factual"]["later"] * 2 > top["by_task"]["factual"]["n"]
        or not falls[0] > falls[1] > falls[2]
        or whole["head"]["effect_smaller"] < 0.8 * whole["later"]
        or whole["head"]["supports"] < 0.9 * whole["later"]
        or small["head"]["without_lower"] < 0.7 * small["later"]
        or large["head"]["without_lower"] > 0.55 * large["later"]
        or fixed["all"]["head"]["effect_smaller"] < 0.7 * 140
        or fixed["all"]["head"]["without_lower"] > 0.3 * 140
        or sum(lost) < sum(runs) - 1
        or max(v for task, c in top["by_task"].items() if task != "factual" for v in c["mlp"]["without"]) > 0.2
        or {t: c["n"] - c["later"] for t, c in top["by_task"].items() if c["n"] != c["later"]} != {"ioi": 1, "factual": 20}
    ):
        raise ValueError("Review the text on the scores after their highest values")
    return dict(
        AfterTopLater=whole["later"],
        AfterTopNone=whole["n"] - whole["later"],
        AfterTopFallSmall=f"{100 * falls[0]:.0f}",
        AfterTopFallMedium=f"{100 * falls[1]:.0f}",
        AfterTopFallLarge=f"{100 * falls[2]:.0f}",
        AfterTopHeadSmaller=whole["head"]["effect_smaller"],
        AfterTopSmallLower=small["head"]["without_lower"],
        AfterTopSmallN=small["later"],
        AfterTopMediumLower=medium["head"]["without_lower"],
        AfterTopMediumN=medium["later"],
        AfterTopLargeLower=large["head"]["without_lower"],
        AfterTopLargeN=large["later"],
        FixedHeadSmaller=fixed["all"]["head"]["effect_smaller"],
        FixedWithoutHigher=fixed["all"]["later"] - fixed["all"]["head"]["without_lower"],
        FixedInductionLost=sum(lost),
        FixedInductionRuns=sum(runs),
        FixedInductionLarge=induction["pythia-410m"]["n"] - induction["pythia-410m"]["head"]["without_lower"],
        FixedInductionLargeN=induction["pythia-410m"]["n"],
    )


def turnover_values(he):
    """How much of a selection is still selected at the end of training."""
    kept = he["turnover"]["by_size"]
    medium, large, small = kept["pythia-160m"], kept["pythia-410m"], kept["pythia-70m"]
    if (
        not medium["2000"] < medium["20000"] < medium["100000"]
        or not large["2000"] < large["20000"] < large["100000"]
        or max(medium["2000"], large["2000"]) > 0.5
        or small["final_with_head"] > 2
    ):
        raise ValueError("Review the text on the turnover of the selections")
    return dict(
        KeptMediumEarly=share(medium["2000"]),
        KeptMediumLast=share(medium["100000"]),
        KeptLargeLast=share(large["100000"]),
        FinalHeadMedium=medium["final_with_head"],
        FinalHeadMediumN=medium["n"],
        FinalHeadLarge=large["final_with_head"],
        FinalHeadLargeN=large["n"],
    )


def turnover_table(he):
    """Overlap of a selection with the selection at the final checkpoint, by step of the selection."""
    kept = he["turnover"]
    steps = [k for k in next(iter(kept["by_size"].values())) if k.isdigit()]
    rows = [[label, c["n"], *(share(c[s]) for s in steps)] for (key, label), c in ((size, kept["by_size"][size[0]]) for size in SIZES)]
    rows.append(None)
    rows += [[name, c["n"], *(share(c[s]) for s in steps)] for task, name in TASK_NAMES.items() for c in [kept["by_task"][task]]]
    return table(["Group", "N", *(step_name(s) for s in steps)], rows)


def pair_values(cs):
    """The contrast for selections from step 1,000 on, by target and for pairs of tasks."""
    five, fresh = (cs["panels"][k]["late"] for k in ("five", "fresh"))
    target = five["by_target"]
    estimate = {t: c["unique"]["estimate"] for t, c in target.items()}
    cells = {(t, s): c["unique"]["interval"] for t, row in five["by_pair"].items() for s, c in row.items()}
    unclear = sorted(pair for pair, (low, high) in cells.items() if low <= 0 <= high)
    if (
        min(c["unique"]["interval"][0] for c in target.values()) <= 0
        or min(c["unique"]["interval"][0] for c in fresh["by_target"].values()) <= 0
        or sorted(estimate, key=estimate.get) != ["docstring", "factual", "ioi", "sva4", "induction"]
        or target["ioi"]["unique"]["interval"][1] - target["ioi"]["unique"]["interval"][0] < 0.5
        or unclear != [("docstring", "factual"), ("ioi", "factual"), ("ioi", "sva4")]
        or len(cells) != 20
    ):
        raise ValueError("Review the text on the contrast by target")
    values = {"SameStepPairsClear": len(cells) - len(unclear)}
    for task, name in TASK_NAMES.items():
        values["SameStepTarget" + name + "U"] = short(target[task]["unique"]["estimate"])
        values["SameStepTarget" + name + "CI"] = target_interval(target[task]["unique"])
    return values


def pair_table(cs):
    late = cs["panels"]["five"]["late"]

    def estimate(c):
        u = c["unique"]
        value = short(u["estimate"])
        clear = u["interval"] is not None and (u["interval"][0] > 0 or u["interval"][1] < 0)
        return r"$\mathbf{" + value + "}$" if clear else f"${value}$"

    rows = []
    for target, name in TASK_NAMES.items():
        cells = ["--" if source == target else estimate(late["by_pair"][target][source]) for source in TASK_NAMES]
        whole = late["by_target"][target]
        rows.append([name, *cells, f"{estimate(whole)} ${target_interval(whole['unique'])}$"])
    return table(["Target", *TASK_NAMES.values(), r"All sources (95\% interval)"], rows)


def table(header, rows, left=1, groups=None):
    """The first `left` columns hold labels and are aligned to the left.

    `groups` adds a first header line. It lists a title and a number of columns for each
    group, in column order. An empty title leaves its columns without a group.
    """
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"
        + "l" * left
        + "r" * (len(header) - left)
        + "@{}}",
        r"\toprule",
    ]
    if groups:
        if sum(span for _, span in groups) != len(header):
            raise ValueError("The groups do not cover the columns")
        cells, rules, column = [], [], 1
        for title, span in groups:
            if title:
                cells.append(r"\multicolumn{%d}{c}{\PaperHeaderCell{%s}}" % (span, title))
                rules.append(r"\cmidrule(lr){%d-%d}" % (column, column + span - 1))
            else:
                cells += [""] * span
            column += span
        lines += [" & ".join(cells) + r" \\", "".join(rules)]
    lines += [
        " & ".join(r"\PaperHeaderCell{" + s + "}" for s in header) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        if row is None:
            lines.append(r"\midrule")
        else:
            if len(row) != len(header):
                raise ValueError(str(row))
            lines.append(" & ".join(map(str, row)) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular*}"])


PANEL_TITLES = (("five", "Five tasks"), ("four", "Four tasks"), ("fresh", "Held-out"))


def control_tables(sc):
    """The target's selection at Bottom against random alternatives."""
    rows = []
    for panel, name in PANEL_TITLES:
        if rows:
            rows.append(None)
        for mode, scope, title in (
            ("both", "feasible", name),
            ("both", "reciprocal", r"\quad Both directions"),
            ("target", "feasible", r"\quad Wider pool"),
        ):
            a = sc["random"][panel][mode][scope]
            rows.append(
                [
                    title,
                    a["n"],
                    a["runs"],
                    a["draws"],
                    estimate_cell(a["whole"]["estimate"]),
                    estimate_cell(a["unique"]["estimate"]),
                    interval_cell(a["unique"]),
                ]
            )
    return {
        "draws": table(["Subset", "Pairs", "Runs", "Draws", "Whole", "Unique", r"95\% interval"], rows)
    }


def control_values(sc, landmarks):
    """Macros for the controls of the Bottom selections."""
    p, late, comp, random = landmarks["primary"], sc["late"], sc["composition"], sc["random"]
    initial = sc["initial"]
    draws, fresh = random["five"]["both"], random["fresh"]["both"]
    change = random["fresh_minus_original"]["both"]["unique"]
    pairs = p["half_minus_bottom"]["five"]
    support = pairs["support"]
    distinct, held = late["different"], comp["held_out_whole"]
    checks = landmarks["checks"]
    if (
        f"{distinct['a']:.2f}" != f"{distinct['b']:.2f}"
        or not 0 < late["all"]["interval"][0] < 0.001
        or not 0 < distinct["interval"][0] < 0.001
        or max(abs(late[k]["difference"]) for k in ("all", "different")) >= 0.01
        or late["depth"]["interval"][0] > 0
        or comp["depth_matched_with_induction"]
        or not initial["interval"][0] < 0 < initial["interval"][1]
        or not held["interval"][0] < 0 < held["interval"][1]
        or fresh["feasible"]["unique"]["interval"][0] <= 0
        or fresh["reciprocal"]["unique"]["interval"][0] >= 0
        or change["interval"][1] >= 0
        or p["half"]["five"]["exact_subset"]["n"]
        or min(int(k) for k in late["by_steps"] if k != "0") != 2
        or checks["post"] != 3248
        or max(checks["max_abs_difference"].values()) >= 0.001
    ):
        raise ValueError("Review the statements about the controls in Section 5 and Appendix F")
    return dict(
        ReferenceScores=f"{checks['post']:,}".replace(",", "{,}"),
        InitDiffer=initial["n"],
        InitLarger=initial["larger"],
        InitDelta=f"{initial['difference']:+.3f}",
        InitDeltaCI="[" + ", ".join(f"{v:+.3f}" for v in initial["interval"]) + "]",
        HeldW=f"{held['difference']:+.3f}",
        HeldWCI="[" + ", ".join(f"{v:+.3f}" for v in held["interval"]) + "]",
        ReselectSteps=p["selection"]["step_changed"],
        ReselectChanged=p["selection"]["set_changed"],
        ReselectParts=p["selection"]["replaced"],
        ReselectShared=pairs["different"]["n"],
        HalfIdentical=p["half"]["five"]["identical"],
        BottomOnlyN=support["bottom_only"]["n"],
        SharedShiftShort=short(pairs["different"]["estimate"]),
        SharedShiftShortCI=short_interval(pairs["different"]),
        DrawN=draws["feasible"]["n"],
        DrawCount=draws["feasible"]["draws"],
        DrawInfeasible=draws["directions"] - draws["feasible"]["n"],
        DrawBoth=draws["reciprocal"]["n"],
        DrawWide=random["five"]["target"]["feasible"]["n"],
        DrawFour=fresh["feasible"]["n"],
        DrawFourBoth=fresh["reciprocal"]["n"],
        RandomUniqueShort=short(draws["feasible"]["unique"]["estimate"]),
        RandomFourShort=short(random["four"]["both"]["feasible"]["unique"]["estimate"]),
        RandomFreshShort=short(fresh["feasible"]["unique"]["estimate"]),
        RandomFreshShortCI=short_interval(fresh["feasible"]["unique"]),
        RandomBiShort=short(fresh["reciprocal"]["unique"]["estimate"]),
        RandomBiShortCI=target_interval(fresh["reciprocal"]["unique"]),
        DrawChangeShort=short(change["estimate"]),
        DrawChangeShortCI=short_interval(change),
        LayerDropEarly=f"{landmarks['layer_omissions']['early']['heads']['same']:.1f}",
        LayerDropLate=f"{landmarks['layer_omissions']['late']['heads']['same']:.1f}",
        LayerDropAll=f"{landmarks['layer_omissions']['all']['heads']['same']:.1f}",
    )


def landmark_tables(landmarks):
    """Contrasts at Bottom and Half on the same runs."""
    groups = {"A": "A. All eligible", "B": "B. One landmark only", "C": "C. Both landmarks"}
    rows = []
    last = None
    for group, rule, parts, estimate in selection_effects(landmarks["primary"]):
        if last and group != last:
            rows.append(None)
        rows.append(
            [
                groups[group] if group != last else "",
                rule.replace("−", "$-$"),
                parts,
                estimate["n"],
                estimate["runs"],
                estimate_cell(estimate["estimate"]),
                interval_cell(estimate) if estimate["interval"] and estimate["runs"] >= 5 else "---",
            ]
        )
        last = group
    return {
        "effects": table(
            ["Pairs included", "Landmark", "Intervention", "Pairs", "Runs", "Mean", r"95\% interval"],
            rows,
        )
    }


def scale_table(diag, mp):
    rows = []
    scaled = mp["sensitivity"]["scaled"]
    for label, k in [("Raw", "raw"), ("Unit norm", "unit"), ("Median floor", "floor")]:
        a = diag["all"]["drops"][k]
        rows.append(
            [
                label,
                a["by_512"],
                a["by_9000"],
                f"{100 * a['median_peak_drop_to_512']:.1f}" + r"\%",
                *(scaled[k][q] for q in POINT_NAMES),
            ]
        )
    return table(["Columns", "By 512", "By 9,000", "Peak drop", "Start", "Middle", "End"], rows)


def used_macros(texts):
    """Names of the commands that the TeX sources call."""
    return set(re.findall(r"\\([A-Za-z]+)", " ".join(texts)))


def outputs(e, used=None):
    """Tables and macros from the evidence. With `used`, only the macros that the paper calls are written."""
    diag, landmarks, mp, sc = (e[k] for k in ("rank_diagnostics", "landmarks", "matched_points", "selection_controls"))
    py = e["prompt_batches"]
    validation = py["validation"]
    if validation["complete"] != 14:
        raise ValueError("Review the comparison with prior trajectories")
    values = dict(
        SharedObservations=validation["n"],
        RerunRankError=f"{math.ceil(validation['rank_max'] * 1e6) / 1e6:.6f}",
        RerunScoreError=f"{math.ceil(validation['score_max'] * 1e6) / 1e6:.6f}",
        PromptN=py["trajectories"],
        MaxRankError=f"{math.ceil(diag['max_abs_rank_error'] * 1e6) / 1e6:.6f}",
        RawLoading=f"{100 * diag['medians']['64']['raw_early_mlp']:.1f}",
        MatrixCount=f"{diag['matrices']:,}".replace(",", "{,}"),
        SavedMatrixCount=f"{diag['matrices'] - diag['late']['matrices']:,}".replace(",", "{,}"),
        LateMeasured=diag["late"]["matrices"],
        LateRankError=f"{math.ceil(diag['late']['max_abs_rank_error'] * 1e4) / 1e4:.4f}",
    )
    for label, k in [("Three", "py3"), ("Four", "py4")]:
        comp_pair = py["batches"][k]
        values["PromptCorr" + label] = f"{comp_pair['median_pearson']:.3f}"
        values["PromptBehavior" + label] = comp_pair["midpoint_interval_changes"]
    if mp["sensitivity"]["scaled"]["raw"]["n"] != diag["all"]["n_full"]:
        raise ValueError("The scale diagnostics cover different trajectories")
    values.update(rank_change_values(e["midpoint_change"]))
    values.update(rank_detail_values(e["midpoint_change"], diag))
    values.update(type_values(e["component_types"], landmarks, e["primary_sets"], sc))
    values.update(control_values(sc, landmarks))
    values.update(group_values(e["column_groups"]))
    values.update(early_values(e["early_mlps"]))
    values.update(entry_values(e["head_entry"], e["component_types"]["primary"]["bottom"]["five"]))
    values.update(matched_values(mp))
    values.update(task_spread_values(mp))
    values.update(norm_split_values(e["norm_split"]))
    values.update(common_values(e["common_steps"]))
    values.update(pair_values(e["common_steps"]))
    values.update(layer_values(e["head_entry"]))
    values.update(later_values(e["norm_split"], mp))
    values.update(after_top_values(e["after_top"]))
    values.update(turnover_values(e["head_entry"]))
    values.update(omission_values(e["column_groups"], e["norm_split"]))
    values.update(matrix_values(e["midpoint_change"]))
    values.update(overlap_values(e["head_entry"], values))
    values.update(without_values(e["common_steps"]))
    tables = {}
    tables["scale"] = scale_table(diag, mp)
    tables["matched_points"] = matched_table(mp)
    tables.update(point_tables(mp))
    tables["task_spread"] = task_spread_table(mp)
    tables["norm_split"] = norm_split_table(e["norm_split"])
    tables["common_steps"] = common_table(e["common_steps"])
    tables["common_pairs"] = pair_table(e["common_steps"])
    tables["after_top"] = after_top_table(e["after_top"])
    tables["rebound"] = rebound_table(e["norm_split"])
    tables["turnover"] = turnover_table(e["head_entry"])
    tables["rank_matrix"] = matrix_table(e["midpoint_change"])
    tables["common_without"] = without_table(e["common_steps"])
    tables.update(control_tables(sc))
    tables.update(landmark_tables(landmarks))
    tables.update(rank_change_tables(e["midpoint_change"]))
    tables.update(rank_detail_tables(e["midpoint_change"], diag))
    tables.update(type_tables(e["component_types"]))
    tables.update(early_tables(e["early_mlps"]))
    tables.update(entry_tables(e["head_entry"]))
    tables["results_macros"] = "\n".join(
        r"\newcommand{\%s}{%s}" % (name, v)
        for name, v in values.items()
        if used is None or name in used
    )
    return {
        "tables/" + k + ".tex": "% Generated by tools/make_tables.py\n" + t + "\n"
        for k, t in tables.items()
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    evidence = {p.stem: json.loads(p.read_text()) for p in (root / "evidence").glob("*.json")}
    sources = [root / "main.tex", *root.glob("sections/**/*.tex")]
    sources += [t for t in root.glob("tables/*.tex") if t.name != "results_macros.tex"]
    for name, text in outputs(evidence, used_macros(t.read_text() for t in sources)).items():
        (root / name).write_text(text)
