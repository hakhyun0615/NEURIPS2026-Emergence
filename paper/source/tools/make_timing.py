"""Render the median curves of each task and the individual trajectories."""

import json
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from figure_style import BOLD, REGULAR, BLUE, GRAY, GRID, INK, ORANGE, Canvas

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT / "evidence/primary_curves.json").read_text())
STEPS = D["steps"]
TASKS = ("sva4", "induction", "ioi", "factual", "docstring")
NAMES = ("SVA", "Induction", "IOI", "Factual", "Docstring")
WIDTH = 414
RUNS = {}
for key, row in D["rows"].items():
    model, task, seed = key.split("/")
    RUNS.setdefault((model, seed), {})[task] = row


def sheet(name, title, height):
    c = Canvas(str(ROOT / "figures" / f"{name}.pdf"), pagesize=(WIDTH, height), invariant=True)
    c.setTitle(title)
    c.setLineJoin(1)
    return c


def text(c, x, y, s, n=9, color=INK, anchor="center", bold=False):
    c.setFillColor(HexColor(color))
    c.setFont(BOLD if bold else REGULAR, n)
    {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[anchor](
        x, y, str(s)
    )


def line(c, points, color, width=0.5, dash=False, fill=False):
    p = c.beginPath()
    p.moveTo(*points[0])
    for xy in points[1:]:
        p.lineTo(*xy)
    c.setStrokeColor(HexColor(color))
    c.setFillColor(HexColor(color))
    c.setLineWidth(width)
    if fill:
        p.close()
    if dash:
        c.setDash([3.8, 1.8])
    c.drawPath(p, stroke=int(not fill), fill=int(fill))
    c.setDash()


def panel(c, x, y, w, h, a, b, left=True):
    xs = [x + w * math.log1p(v) / math.log1p(STEPS[-1]) for v in STEPS]
    for i in (0, 1, 2):
        yy = y + h * i / 2
        line(c, [(x, yy), (x + w, yy)], GRID)
        if left:
            text(
                c, x - 3, yy - 2.6, f"{a + (b - a) * i / 2:g}".replace("-", "−"), 8.7, GRAY, "right"
            )
    for step, lab in ((0, "0"), (100, "100"), (10000, "10k")):
        xx = x + w * math.log1p(step) / math.log1p(STEPS[-1])
        line(c, [(xx, y), (xx, y + h)], GRID, 0.35)
        text(c, xx, y - 11, lab, 8.7, GRAY)
    return lambda z: [(u, y + (q - a) / (b - a) * h) for u, q in zip(xs, z)]


def scaled(z):
    a, b = min(z), max(z)
    return [(q - a) / (b - a) for q in z]


def quantile(z, p):
    s = sorted(z)
    i = p * (len(z) - 1)
    return s[int(i)] + (i % 1) * (s[math.ceil(i)] - s[int(i)])


def medians():
    c = sheet("timing", "Median rank and score curves of each task", 100)
    for j, task in enumerate(TASKS):
        x, w = 38 + 76 * j, 67
        center = x + w / 2
        text(c, center, 89, NAMES[j], 10, bold=True)
        to_xy = panel(c, x, 22, w, 58, 0, 1, left=j == 0)
        rows = [r[task] for r in RUNS.values() if task in r]
        curves = []
        for k, shade, color in (("rank", "#D2E6F5", BLUE), ("behavior", "#FADCCA", ORANGE)):
            times = list(zip(*(scaled(r[k]) for r in rows)))
            lo, mid, hi = [to_xy([quantile(t, p) for t in times]) for p in (0.25, 0.5, 0.75)]
            c.saveState()
            c.setFillAlpha(0.82)
            line(c, lo + hi[::-1], shade, fill=True)
            c.restoreState()
            curves.append((mid, color))
        for mid, color in curves:
            line(c, mid, color, 2.0)
    c.saveState()
    c.translate(9, 51)
    c.rotate(90)
    text(c, 0, 0, "Scaled value", 9, GRAY)
    c.restoreState()
    c.save()


def individuals():
    """Keep raw curves on separate sheets with paired axes across model sizes."""
    c = Canvas(str(ROOT / "figures/trajectories.pdf"), pagesize=(792, 612), invariant=True)
    c.setTitle("Internal Before Behavior? | Individual trajectories by model size")
    c.setAuthor("Hak Hyun Kim, Yash Raj, Soroush Vosoughi")
    # Each column and metric have the same limits on all three sheets.
    scales = {
        "behavior": [(-3, 4), (-3, 9), (-3, 9), (-3, 33), (-2, 12)],
        "rank": [(0, 60), (0, 72), (0, 66), (0, 16), (0, 60)],
    }
    ticks = ((0, "0"), (100, "100"), (10000, "10k"), (143000, "143k"))
    total = 0
    for i, size in enumerate((70, 160, 410)):
        group = [r for (model, _), r in RUNS.items() if model == f"pythia-{size}m"]
        total += sum(map(len, group))
        c.bookmarkPage(str(size))
        c.addOutlineEntry(f"Pythia {size}M", str(size))
        c.setLineJoin(1)
        text(
            c,
            36,
            577,
            "Internal Before Behavior?   /   Individual training trajectories",
            11,
            GRAY,
            "left",
        )
        text(c, 756, 577, f"Supplement   {i + 1} / 3", 11, GRAY, "right")
        line(c, [(36, 565), (756, 565)], INK, 0.85)
        text(c, 36, 532, f"Pythia   {size}M", 22, INK, "left", True)
        text(
            c,
            755,
            534,
            f"{sum(map(len, group))} task trajectories across {len(group)} runs",
            12,
            INK,
            "right",
        )
        for j, task in enumerate(TASKS):
            x, w = 79 + 139 * j, 111
            rows = [r[task] for r in group if task in r]
            text(c, x + w / 2, 494, NAMES[j], 13, bold=True)
            text(c, x + w / 2, 480, f"{len(rows)} runs", 10, GRAY)
            for k, y, name, color in (
                ("behavior", 320, "Behavioral Score", ORANGE),
                ("rank", 126, "Internal Score", BLUE),
            ):
                height = 142
                a, b = scales[k][j]
                if not j:
                    c.saveState()
                    c.translate(39, y + height / 2)
                    c.rotate(90)
                    text(c, 0, 0, name, 12, color, bold=True)
                    c.restoreState()

                def step(v):
                    return x + w * math.log1p(v) / math.log1p(STEPS[-1])

                def level(v):
                    return y + (v - a) * height / (b - a)

                for v in ticks:
                    xx = step(v[0])
                    line(c, [(xx, y), (xx, y + height)], GRID, 0.42)
                    text(c, xx, y - 14, v[1], 9.4, GRAY)
                for v in sorted({a, 0, round(b / 2), b}):
                    yy = level(v)
                    line(c, [(x, yy), (x + w, yy)], "#A7B1B9" if v == 0 else GRID, 0.55)
                    text(c, x - 5, yy - 3, str(v).replace("-", "−"), 9.5, GRAY, "right")
                for row in rows:
                    if min(row[k]) < a or max(row[k]) > b:
                        raise ValueError(f"Axis truncates {size}M {task} {k}")
                    c.saveState()
                    c.setStrokeAlpha(0.64)
                    line(c, [(step(t), level(v)) for t, v in zip(STEPS, row[k])], color, 0.96)
                    c.restoreState()
        text(c, 411, 84, "Training step (log scale, step + 1)", 11.5, INK)
        line(c, [(36, 65), (756, 65)], GRID, 0.8)
        text(
            c,
            36,
            46,
            "Each line follows one training seed over 34 checkpoints. Scores are in logit units. Rank uses the unscaled intervention matrix.",
            11,
            INK,
            "left",
        )
        text(
            c,
            36,
            30,
            "Axis limits vary by task and stay fixed across the three model sizes. Only complete trajectories enter these plots.",
            11,
            INK,
            "left",
        )
        c.showPage()
    if total != len(D["rows"]):
        raise ValueError("Incomplete trajectory supplement")
    c.save()


if __name__ == "__main__":
    medians()
    individuals()
