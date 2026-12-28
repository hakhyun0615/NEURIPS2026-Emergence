"""Draw which columns hold the effects over training, for every task at every model size."""

import math

from plot_parts import GRAY, INK, LAST, MODELS, SHADES, TASKS, Sheet, check, load, step_axis, step_ticks

CURVES = load("column_groups")["curves"]
STEPS = CURVES["steps"]
# Groups of columns from the bottom of each stack to its top, from the darkest shade to the lightest.
STACK = (
    ("early_mlps", "Early MLPs"),
    ("middle_mlps", "Middle MLPs"),
    ("late_mlps", "Late MLPs"),
    ("heads", "Attention heads"),
)
# Trajectories in each panel, as in the lower part of Figure 2.
COUNTS = ((8, 10, 10, 10, 10), (10, 10, 10, 10, 10), (9, 9, 9, 9, 6))
# The panels stand where those of Figure 2 stand.
LEFT, WIDE, STRIDE = 38, 67, 76
FLOOR, TALL, PITCH = 27, 27, 35
HEIGHT = FLOOR + 2 * PITCH + TALL + 16

check(STEPS[-1] == LAST and len(STEPS) == 34, "checkpoints of the shares")

sheet = Sheet("early_fall", "Share of the effects in four groups of components", HEIGHT)
total = 0
for i, (model, size) in enumerate(MODELS):
    cells = CURVES["by_size"][model]
    base = FLOOR + (len(MODELS) - 1 - i) * PITCH
    sheet.text(1, base + TALL / 2 - 2.9, size, 9.5, INK, bold=True)
    for j, (task, name) in enumerate(TASKS):
        check(cells["trajectories"][task] == COUNTS[i][j], f"trajectories of {task} at {size}")
        total += cells["trajectories"][task]
        left = LEFT + STRIDE * j
        if i == 0:
            sheet.text(left + WIDE / 2, base + TALL + 5.5, name, 9.6, bold=True, align="center")
        xpos = step_axis(left, left + WIDE)
        xs = [xpos(step) for step in STEPS]
        lower = [0.0] * len(STEPS)
        bounds = []
        for (group, _), color in zip(STACK, SHADES, strict=True):
            upper = [a + b for a, b in zip(lower, cells["share"][task][group], strict=True)]
            sheet.area(
                [(x, base + TALL * v) for x, v in zip(xs, upper)] + [(x, base + TALL * v) for x, v in zip(xs[::-1], lower[::-1])],
                color,
            )
            bounds.append(upper)
            lower = upper
        check(all(math.isclose(v, 1.0, abs_tol=1e-5) for v in lower), f"the shares of {task} at {size} do not add up to one")
        for upper in bounds[:-1]:
            sheet.line([(x, base + TALL * v) for x, v in zip(xs, upper)], "#FFFFFF", 0.45)
        if i == len(MODELS) - 1:
            step_ticks(sheet, base, xpos, ((0, "0"), (100, "100"), (10000, "10k")))
        if j == 0:
            for value in (0, 1):
                sheet.text(left - 3, base + TALL * value - 2.7, value, 8.4, GRAY, align="right")
check(total == 140, "every trajectory enters exactly one panel")

end = sheet.text(1, 3, "Norm share", 8.6, GRAY)
for (_, name), color in zip(STACK, SHADES, strict=True):
    end = sheet.swatch(end + 9, 3, name, color)
check(end < 314, "room for the keys")
sheet.text(409, 3, "Training step (log scale)", 8.6, GRAY, align="right")
sheet.save()
