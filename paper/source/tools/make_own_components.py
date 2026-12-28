"""Draw whether a task depends more on its own components: the contrast by selection step, at every model size."""

from plot_parts import BLUE, GRAY, MODELS, Sheet, check, frame, load

SUMMARY = load("common_steps")
PANEL = SUMMARY["panels"]["five"]
STEPS = SUMMARY["steps"]
LEFT, WIDE, GAP = 38, 109, 20
FLOOR, TALL = 28, 72
HEIGHT = FLOOR + TALL + 15
# Every panel has its own vertical axis, since the contrast varies most at 70M.
AXES = {"70M": (-2.0, 3.5, (-2, 0, 2)), "160M": (-0.5, 1.0, (0, 0.5, 1)), "410M": (-0.5, 1.0, (0, 0.5, 1))}
# Checkpoints stand at equal distances. These are named under the axis.
LABELS = {0: "0", 16: "16", 512: "512", 5000: "5k", 30000: "30k", 143000: "143k"}

check(SUMMARY["runs"] == 24 and len(STEPS) == 34 and STEPS[-1] == 143000, "sample of the common checkpoints")

sheet = Sheet("own_components", "Whether a task depends more on its own components, by model size", HEIGHT)
pairs = 0
for i, (model, size) in enumerate(MODELS):
    key = model.removeprefix("pythia-")
    left = LEFT + i * (WIDE + GAP)
    low_edge, high_edge, ticks = AXES[size]
    sheet.text(left + WIDE / 2, FLOOR + TALL + 5.5, size, 9.6, bold=True, align="center")
    ypos = frame(sheet, left, FLOOR, WIDE, TALL, low_edge, high_edge, ticks)
    sheet.line([(left, ypos(0)), (left + WIDE, ypos(0))], "#808D96", 0.9)
    spots = [left + 4 + k * (WIDE - 8) / (len(STEPS) - 1) for k in range(len(STEPS))]
    for x, step in zip(spots, STEPS, strict=True):
        cell = PANEL["by_step"][str(step)]["by_size"][key]
        pairs += cell["n"]
        # At 70M the five tasks make the same selection through step 512, so no pair differs.
        check(bool(cell["n"]) == (size != "70M" or step >= 1000), f"pairs of {size} at step {step}")
        if cell["n"]:
            mean, (low, high) = cell["unique"]["estimate"], cell["unique"]["interval"]
            check(low_edge < low <= mean <= high < high_edge, f"interval outside the panel: {size} at step {step}")
            sheet.interval(x, ypos(low), ypos(high), BLUE, 0.9, 1.1)
            sheet.dot(x, ypos(mean), BLUE, 1.5)
        if step in LABELS:
            sheet.line([(x, FLOOR - 2.2), (x, FLOOR)], GRAY, 0.5)
            sheet.text(x + (-2 if step == 143000 else 0), FLOOR - 10.5, LABELS[step], 8.4, GRAY, align="center")
check(pairs == PANEL["early"]["all"]["n"] + PANEL["late"]["all"]["n"], "every pair enters exactly one panel")
sheet.text(9, FLOOR + TALL / 2, "Mean U", 8.8, GRAY, align="center", turned=True)
sheet.key(LEFT - 3, 3, "Mean over the pairs of tasks, with 95% interval", BLUE, mark=True)
sheet.text(409, 3, "Selection step", 8.6, GRAY, align="right")
sheet.save()
