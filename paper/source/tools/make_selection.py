"""Draw in which layers the selected components of the tasks lie.

The first sheet is the figure of the main text, with two checkpoints for the three model
sizes. The second sheet adds the final checkpoint and gives every model size its own rows.
"""

from plot_parts import GRAY, LAST, MODELS, TASKS, Sheet, check, load

LAYERS = load("head_entry")["layers_at"]
# Checkpoints of the three columns of layers.
SHOWN = ((128, "Step 128"), (2000, "Step 2,000"), (LAST, "Step 143,000"))
# Upper limits of the six shades, in selected components of the layer per selection.
# The first shade means that no selection contains a component of the layer.
LIMITS = (0.0, 0.10, 0.25, 0.50, 0.75, float("inf"))
PALETTE = ("#EFF2F4", "#C7DDEA", "#9CC2DC", "#79AACB", "#2C7097", "#164E74")
NAMES = ("0", "0–0.1", "0.1–0.25", "0.25–0.5", "0.5–0.75", "> 0.75")
KINDS = (("mlps", "MLPs"), ("heads", "Heads"))
GAP = 6.0

check(list(LAYERS) == [str(step) for step, _ in SHOWN], "checkpoints of the layer counts")


def shade(count, selections):
    """Index of the shade for the mean number of selected components of one layer per selection."""
    if not count:
        return 0
    mean = count / selections
    return next(i for i, limit in enumerate(LIMITS) if mean <= limit)


def depth(model):
    """Number of layers of one model size."""
    return len(LAYERS[str(SHOWN[0][0])][model][TASKS[0][0]]["mlps"])


def blocks(sheet, model, left, top, tile, row=6.8):
    """Layers of the selected MLPs and heads of one model size at the three checkpoints.

    Returns the right edge and the lower edge of the blocks.
    """
    layers = depth(model)
    wide = layers * tile
    for k, (kind, title) in enumerate(KINDS):
        high = top - k * (len(TASKS) * row + GAP)
        sheet.text(left - 43, high - len(TASKS) * row / 2, title, 8.6, GRAY, align="center", turned=True)
        for i, (task, name) in enumerate(TASKS):
            sheet.text(left - 3.5, high - (i + 0.5) * row - 2.5, name, 8.2, align="right")
        for c, (step, label) in enumerate(SHOWN):
            x = left + c * (wide + 6)
            if k == 0:
                sheet.text(x + wide / 2, top + 3.5, label, 8.6, GRAY, align="center")
            for i, (task, _) in enumerate(TASKS):
                cell = LAYERS[str(step)][model][task]
                check(len(cell[kind]) == layers, f"layers of {model}")
                for layer, count in enumerate(cell[kind]):
                    sheet.box(x + layer * tile, high - (i + 1) * row, tile - 0.6, row - 1.2, PALETTE[shade(count, cell["n"])])
    low = top - 2 * len(TASKS) * row - GAP
    ticks = [1, layers] if layers == 6 else [1, *range(6, layers + 1, 6)]
    for c in range(len(SHOWN)):
        for layer in ticks:
            sheet.text(left + c * (wide + 6) + (layer - 0.5) * tile - 0.3, low - 9.5, layer, 8.4, GRAY, align="center")
    sheet.text(left - 3.5, low - 9.5, "Layer", 8.4, GRAY, align="right")
    return left + 3 * wide + 12, low - 9.5


def scale(sheet, x, y, title=None):
    """Names of the six shades."""
    end = sheet.text(x, y, title, 8.6, GRAY) if title else x - 7
    for color, name in zip(PALETTE, NAMES, strict=True):
        end = sheet.swatch(end + 7, y, name, color, 8.4)


def main_figure():
    """The first two checkpoints for the three model sizes, with one set of rows for the tasks."""
    row, left = 8.1, 48
    # Width of a layer by model size, so that the six blocks fill the sheet.
    tiles = dict(zip((model for model, _ in MODELS), (6.6, 4.3, 2.85), strict=True))
    height = 135
    sheet = Sheet("selection", "Layers of the selected components before and after heads enter", height)
    top = height - 24
    low = top - 2 * len(TASKS) * row - GAP
    for k, (kind, title) in enumerate(KINDS):
        high = top - k * (len(TASKS) * row + GAP)
        sheet.text(left - 43, high - len(TASKS) * row / 2, title, 8.6, GRAY, align="center", turned=True)
        for i, (_, name) in enumerate(TASKS):
            sheet.text(left - 3.5, high - (i + 0.5) * row - 2.5, name, 8.2, align="right")
    sheet.text(left - 3.5, low - 9.5, "Layer", 8.4, GRAY, align="right")
    x = left
    for step, label in SHOWN[:2]:
        start = x
        for model, name in MODELS:
            layers, tile = depth(model), tiles[model]
            sheet.text(x + layers * tile / 2, top + 3.5, name, 8.6, GRAY, align="center")
            for k, (kind, _) in enumerate(KINDS):
                high = top - k * (len(TASKS) * row + GAP)
                for i, (task, _) in enumerate(TASKS):
                    cell = LAYERS[str(step)][model][task]
                    check(len(cell[kind]) == layers, f"layers of {model}")
                    for layer, count in enumerate(cell[kind]):
                        sheet.box(x + layer * tile, high - (i + 1) * row, tile - 0.6, row - 1.2, PALETTE[shade(count, cell["n"])])
            for layer in [1, layers] if layers == 6 else [1, *range(6, layers + 1, 6)]:
                sheet.text(x + (layer - 0.5) * tile - 0.3, low - 9.5, layer, 8.4, GRAY, align="center")
            x += layers * tile + 6
        sheet.text((start + x - 6) / 2, top + 14.5, label, 9.4, bold=True, align="center")
        x += 8
    check(x - 14 <= 414 and low > 22, "room for the layer blocks and their key")
    # The shades count the selected components of a layer, as a mean over the selections.
    scale(sheet, left, 3, "Mean per selection")
    sheet.save()


if __name__ == "__main__":
    main_figure()
