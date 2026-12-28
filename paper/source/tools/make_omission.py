"""Draw the rank over training with one group of columns left out, at every model size."""

from plot_parts import GRAY, INK, LAST, MODELS, SHADES, Sheet, check, frame, load, step_axis, step_ticks

CURVES = load("column_groups")["curves"]
STEPS = CURVES["steps"]
# The groups and shades of Figure 3. Every omission removes as many columns as there are
# early MLPs. Three curves nearly coincide with that of the whole matrix. They are drawn
# from the widest and lightest to the narrowest and darkest, so that each stays visible.
SERIES = (
    ("no_matched_heads", "Attention heads", SHADES[3], 4.4),
    ("no_late_mlps", "Late MLPs", SHADES[2], 3.1),
    ("no_middle_mlps", "Middle MLPs", SHADES[1], 2.0),
    ("no_early_mlps", "Early MLPs", SHADES[0], 1.8),
    ("all", "All components", INK, 0.9),
)
LEFT, WIDE, GAP = 38, 109, 20
FLOOR, TALL = 39, 40
LOW, HIGH = 0.5, 1.1
HEIGHT = FLOOR + TALL + 15
TICKS = ((0, "0"), (10, "10"), (64, "64"), (1000, "1k"), (10000, "10k"), (100000, "100k"))

check(STEPS[-1] == LAST and len(STEPS) == 34, "checkpoints of the curves")

sheet = Sheet("omission", "Internal Score without groups of components", HEIGHT)
total = 0
for i, (model, size) in enumerate(MODELS):
    cells = CURVES["by_size"][model]
    total += cells["n"]
    left = LEFT + i * (WIDE + GAP)
    sheet.text(left + WIDE / 2, FLOOR + TALL + 5.5, size, 9.6, bold=True, align="center")
    ypos = frame(sheet, left, FLOOR, WIDE, TALL, LOW, HIGH, (0.6, 0.8, 1.0), labels=i == 0)
    xpos = step_axis(left, left + WIDE)
    step_ticks(sheet, FLOOR, xpos, TICKS)
    for group, label, color, width in SERIES:
        values = cells["relative"][group]
        check(all(LOW < v < HIGH for v in values), f"curve outside the panel: {label} at {size}")
        sheet.line([(xpos(s), ypos(v)) for s, v in zip(STEPS, values, strict=True)], color, width, cap=1)
check(total == 140, "every trajectory enters exactly one panel")
sheet.text(9, FLOOR + TALL / 2, "Relative rank", 8.8, GRAY, align="center", turned=True)

# The first row names the whole matrix, the second what is left out, in the order of Figure 3.
sheet.key(1, 14, *SERIES[-1][1:], size=8.6, length=11)
sheet.text(409, 14, "Training step (log scale)", 8.6, GRAY, align="right")
end = sheet.text(1, 3, "Without", 8.6, GRAY)
for _, label, color, width in SERIES[-2::-1]:
    end = sheet.key(end + 9, 3, label, color, width, size=8.6, length=11)
sheet.save()
