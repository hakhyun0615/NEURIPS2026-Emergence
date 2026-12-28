"""Plot medians and interquartile ranges within each Pythia size, as in Figure 2."""

from make_timing import (
    BLUE, D, GRAY, GRID, INK, NAMES, ORANGE, RUNS, STEPS, TASKS,
    line, quantile, scaled, sheet, text,
)
from math import log1p

SIZES = (70, 160, 410)
COUNTS = ((8, 10, 10, 10, 10), (10, 10, 10, 10, 10), (9, 9, 9, 9, 6))


def draw():
    c = sheet("timing_sizes", "Training curves for five tasks at three Pythia sizes", 168)
    total = 0
    width, height = 67, 35
    for i, size in enumerate(SIZES):
        group = [r for (model, seed), r in RUNS.items() if model == f"pythia-{size}m"]
        base = 119 - i * 45
        text(c, 1, base + height/2 - 2.9, f"{size}M", 9.5, INK, "left", True)
        for j, task in enumerate(TASKS):
            rows = [r[task] for r in group if task in r]
            if len(rows) != COUNTS[i][j]:
                raise ValueError(f"Check the sample for {size}M {task}")
            total += len(rows)
            x = 38 + 76 * j
            if i == 0:
                text(c, x + width/2, 159.5, NAMES[j], 10, bold=True)

            def xpos(step):
                return x + width * log1p(step) / log1p(STEPS[-1])

            for tick in (0, 0.5, 1):
                y = base + height*tick
                line(c, [(x, y), (x+width, y)], GRID, 0.45)
                if not j and tick != 0.5:
                    text(c, x-3, y-2.5, tick, 8.3, GRAY, "right")
            for step, label in ((0, "0"), (100, "100"), (10000, "10k")):
                xx = xpos(step)
                line(c, [(xx, base), (xx, base+height)], GRID, 0.35)
                if i == 2:
                    text(c, xx, base-10, label, 8.5, GRAY)
            curves = []
            for key, shade, color in (("rank", "#D2E6F5", BLUE), ("behavior", "#FADCCA", ORANGE)):
                times = list(zip(*(scaled(row[key]) for row in rows), strict=True))
                lo, mid, hi = [
                    [(xpos(step), base + height*quantile(v, p)) for step, v in zip(STEPS, times, strict=True)]
                    for p in (0.25, 0.5, 0.75)
                ]
                c.saveState()
                c.setFillAlpha(0.82)
                line(c, lo + hi[::-1], shade, fill=True)
                c.restoreState()
                curves.append((mid, color))
            for curve, color in curves:
                line(c, curve, color, 1.55)
    if total != len(D["rows"]):
        raise ValueError("Every trajectory must enter exactly one panel")
    line(c, [(39, 6), (54, 6)], BLUE, 2)
    text(c, 59, 3, "Internal Score", 9, BLUE, "left")
    line(c, [(138, 6), (153, 6)], ORANGE, 2)
    text(c, 158, 3, "Behavioral Score", 9, ORANGE, "left")
    text(c, 409, 3, "Training step (log scale)", 8.8, GRAY, "right")
    c.save()


if __name__ == "__main__":
    draw()
