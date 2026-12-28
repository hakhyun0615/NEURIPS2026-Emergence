"""Measure internal and behavioral dynamics at one checkpoint and follow both over training."""

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "evidence/matrix_example.json"
# Panels A and B use the same task, prompts, model, run and checkpoint highlighted in C.
RUN = {"model": "pythia-160m", "task": "induction", "seed": 7, "step": 1000, "shape": [100, 156]}
EXAMPLE = f"{RUN['model']}/{RUN['task']}/seed{RUN['seed']}"
# Excerpt of the 16th clean prompt in src/data/induction.py, InductionTask.generate_prompts().
# Prompt seed 0, 100 prompts of 50 tokens, d_vocab=50304, numpy 1.26.4.
# One-based positions 7, 8, 50 are 8859, 20840, 8859. The target is ID 20840.
# EleutherAI/pythia-160m tokenizer.json, SHA-256
# c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624.
# The token strings include the initial space. Spacing is set typographically in B.
PROMPT_INDEX = 15
CUE, TARGET = " planet", " Past"
WIDTH, HEIGHT = 414, 224
LEVELS = 5
POSITIVE = ["#D6E4EF", "#ABC8DE", "#7EABCD", "#4C89B6", "#185C8D"]
NEGATIVE = ["#E4E7EA", "#C9CED3", "#A9B0B6", "#858E96", "#525D66"]


def erank(matrix):
    """Effective rank of a matrix. Only the extraction and the replay need numpy."""
    import numpy as np

    sv = np.linalg.svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
    p = sv / sv.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def extract(folder):
    """Read the effect matrix from the raw archive. Needed only to regenerate the evidence file."""
    import numpy as np

    path = folder / f"step{RUN['step']}_P.npy"
    matrix = np.load(path, allow_pickle=False).astype(np.float64)
    if list(matrix.shape) != RUN["shape"] or not np.isfinite(matrix).all():
        raise ValueError(f"Unexpected effect matrix at {path}")
    return {
        **RUN,
        "layers": 12,
        "heads": 12,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "erank": round(erank(matrix), 6),
        "values": [[round(float(v), 4) for v in row] for row in matrix],
    }


def write(data):
    head = {k: v for k, v in data.items() if k != "values"}
    rows = ",\n".join("    " + json.dumps(row, separators=(",", ":")) for row in data["values"])
    MATRIX.write_text(json.dumps(head, indent=2)[:-2] + ',\n  "values": [\n' + rows + "\n  ]\n}\n")


def validate(data, curves):
    """The stored matrix belongs to one point of the saved rank curves."""
    rows, columns = RUN["shape"]
    values = data["values"]
    if (
        {k: data[k] for k in RUN} != RUN
        or columns != data["layers"] * (data["heads"] + 1)
        or len(values) != rows
        or any(len(row) != columns for row in values)
        or not all(math.isfinite(v) for row in values for v in row)
    ):
        raise ValueError("Unexpected run or shape of the example matrix")
    curve = curves["rows"][EXAMPLE]
    recorded = curve["rank"][curves["steps"].index(RUN["step"])]
    if abs(data["erank"] - recorded) > 1e-3:
        raise ValueError("The example matrix does not give the recorded effective rank")


def shades(values):
    """Signed shade of every cell: zero for the background, up to LEVELS for the largest effects."""
    size = sorted(abs(v) for row in values for v in row)
    at = 0.95 * (len(size) - 1)
    lower = int(at)
    ceiling = size[lower] + (at - lower) * (size[min(lower + 1, len(size) - 1)] - size[lower])
    return [
        [int(math.copysign(round(min(abs(v) / ceiling, 1) * LEVELS), v)) for v in row]
        for row in values
    ]


def draw(matrix, curves, example):
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase.pdfmetrics import stringWidth

    from figure_style import BLUE, BOLD, GRAY, GRID, INK, ORANGE, REGULAR, Canvas

    steps, row = curves["steps"], curves["rows"][EXAMPLE]
    point = steps.index(RUN["step"])

    pdf = Canvas(str(ROOT / "figures/overview.pdf"), pagesize=(WIDTH, HEIGHT), invariant=True)
    pdf.setTitle("Internal and behavioral scores at one checkpoint and over training")
    pdf.setLineJoin(1)

    def text(x, y, value, size=8.8, color=INK, bold=False, align="left", rotated=False):
        face = BOLD if bold else REGULAR
        width = stringWidth(value, face, size)
        left = x - {"left": 0, "center": width / 2, "right": width}[align]
        # Rotated labels are placed in a translated frame and checked by eye.
        if not rotated and (left < 0 or left + width > WIDTH):
            raise ValueError(f"Label does not fit at {x}: {value}")
        pdf.setFillColor(HexColor(color))
        pdf.setFont(face, size)
        pdf.drawString(left, y, value)
        return left + width

    def line(points, color=GRID, weight=0.5, dash=()):
        path = pdf.beginPath()
        path.moveTo(*points[0])
        for point in points[1:]:
            path.lineTo(*point)
        pdf.setStrokeColor(HexColor(color))
        pdf.setLineWidth(weight)
        pdf.setDash(dash)
        pdf.drawPath(path, stroke=1, fill=0)
        pdf.setDash()

    def arrow(points, color=GRAY, weight=0.8, head=3.4):
        """Polyline whose last segment ends in a filled arrowhead."""
        (x0, y0), (x1, y1) = points[-2], points[-1]
        length = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        base = (x1 - head * ux, y1 - head * uy)
        line([*points[:-1], base], color, weight)
        path = pdf.beginPath()
        path.moveTo(x1, y1)
        path.lineTo(base[0] - 2.1 * uy, base[1] + 2.1 * ux)
        path.lineTo(base[0] + 2.1 * uy, base[1] - 2.1 * ux)
        path.close()
        pdf.setFillColor(HexColor(color))
        pdf.drawPath(path, stroke=0, fill=1)

    def box(x, y, width, height, fill, stroke=None, weight=0.5):
        pdf.setFillColor(HexColor(fill))
        if stroke:
            pdf.setStrokeColor(HexColor(stroke))
            pdf.setLineWidth(weight)
        pdf.rect(x, y, width, height, stroke=1 if stroke else 0, fill=1)

    # A. The model as a stack of layers. One replaced component and one prompt give one entry.
    heading = HEIGHT - 10
    text(1, heading, "A", 10.5, bold=True)
    text(14, heading, "Internal Score", 10.5, bold=True)
    layers, heads = matrix["layers"], matrix["heads"]
    top, left, wide, tall = HEIGHT - 34.0, 3.0, 93.0, 11.4
    cells, pitch, cell, part = left + 33.0, 3.2, 2.3, 7.0
    mlp, mlp_wide = left + 73.5, 16.0
    marked_layer, marked_head = 1, 4
    tops = [top, top - 21.4, top - 34.5, top - 47.6]
    bottom = tops[-1] - tall
    for y, layer in zip(tops, (layers, 3, 2, 1)):
        box(left, y - tall, wide, tall, "#FFFFFF", INK, 0.55)
        text(left + 3, y - tall / 2 - 2.5, f"layer {layer}", 7.8)
        for h in range(heads):
            chosen = layer == marked_layer and h + 1 == marked_head
            box(
                cells + h * pitch,
                y - 2.2 - part,
                cell,
                part,
                BLUE if chosen else "#FFFFFF",
                BLUE if chosen else "#B8C2CB",
                0.45,
            )
        box(mlp, y - 2.2 - part, mlp_wide, part, "#FFFFFF", "#B8C2CB", 0.45)
    names = top + 2.4
    text(cells + ((heads - 1) * pitch + cell) / 2, names, f"{heads} heads", 7.3, GRAY, align="center")
    text(mlp + mlp_wide / 2, names, "MLP", 7.3, GRAY, align="center")
    for y in (tops[0] - tall - 3.1, tops[0] - tall - 5.5, tops[0] - tall - 7.9):
        pdf.setFillColor(HexColor(INK))
        pdf.circle(left + wide / 2, y, 0.55, stroke=0, fill=1)
    flow = left + 15.0
    arrow([(flow, bottom - 8.6), (flow, bottom - 1.2)], INK)
    text(flow, bottom - 16.8, "prompt", 7.8, bold=True, align="center")
    arrow([(flow, top + 1.2), (flow, top + 8.4)], INK)
    out = text(left, top + 11, "change in score", 8, bold=True)
    mark = cells + (marked_head - 1) * pitch + cell / 2
    label_x = left + 61.0
    line([(mark, tops[-1] - 2.2 - part), (mark, bottom - 4), (label_x, bottom - 4), (label_x, bottom - 8.6)], BLUE, 0.9)
    text(label_x, bottom - 16.8, "replaced", 8.1, BLUE, True, "center")
    text(label_x, bottom - 25.6, "by its mean", 8.1, BLUE, True, "center")

    # The matrix of these changes, with one row per prompt and one column per component.
    rows, columns = RUN["shape"]
    m_left, m_wide = left + wide + 22.0, 77.0
    m_tall = top - bottom
    dx, dy = m_wide / columns, m_tall / rows
    box(m_left, bottom, m_wide, m_tall, "#F4F6F8")
    for i, levels in enumerate(shades(matrix["values"])):
        start = 0
        for j in range(1, columns + 1):
            if j == columns or levels[j] != levels[start]:
                level = levels[start]
                if level:
                    ramp = POSITIVE if level > 0 else NEGATIVE
                    box(m_left + start * dx, top - (i + 1) * dy, (j - start) * dx, dy, ramp[abs(level) - 1])
                start = j
    text(m_left + m_wide / 2, names, f"{columns} components", 7.6, GRAY, align="center")
    pdf.saveState()
    pdf.translate(m_left - 3.6, bottom + m_tall / 2)
    pdf.rotate(90)
    text(0, 0, f"{rows} prompts", 7.6, GRAY, align="center", rotated=True)
    pdf.restoreState()
    column = (marked_layer - 1) * heads + marked_head - 1
    prompt = PROMPT_INDEX
    entry_x, entry_y = m_left + (column + 0.5) * dx, top - (prompt + 0.5) * dy
    arrow([(out + 3, top + 13.0), (entry_x, top + 13.0), (entry_x, entry_y + 2.2)], BLUE, 0.9, 3.0)
    marker = BLUE if matrix["values"][prompt][column] > 0 else GRAY
    box(entry_x - 1.7, entry_y - 1.7, 3.4, 3.4, marker, "#FFFFFF", 0.6)
    middle = m_left + m_wide / 2
    arrow([(middle, bottom - 1.2), (middle, bottom - 8.6)], BLUE)
    text(middle, bottom - 16.8, "Effective Rank", 8.1, BLUE, True, "center")
    label_baseline = bottom - 25.6
    text(middle, label_baseline, "= Internal Score", 8.1, BLUE, True, "center")

    # B. The prompt and the blank illustrate the same prediction as the marked entry in A.
    text(218, heading, "B", 10.5, bold=True)
    text(231, heading, "Behavioral Score", 10.5, bold=True)
    center = 311
    text(center, heading - 18, "Which token comes next?", 10, INK, True, "center")
    prompt_ink = "#000000"
    excerpt = f"...  {CUE.strip()}  {TARGET.strip()}  ...  {CUE.strip()}"
    text(center - 9, heading - 35, excerpt, 8.6, prompt_ink, align="center")
    line([(center + 38, heading - 36), (center + 53, heading - 36)], prompt_ink, 0.9)
    line([(222, heading - 45), (403, heading - 45)], GRID, 0.55)

    # The displayed score is for one prompt. C uses the average over the task batch.
    answer = example["target"].strip()
    text(center, heading - 60, "Behavioral Score", 10.2, ORANGE, True, "center")
    y = heading - 81
    text(center - 66, y, "=", 10.2, INK)
    text(center - 34, y, f"logit({answer})", 10, ORANGE, True, "center")
    text(center - 6, y, "−", 10.4, INK, align="center")
    text(center + 8, y + 6, "1", 9.1, INK, align="center")
    line([(center + 1, y + 2.5), (center + 15, y + 2.5)], INK, 0.5)
    text(center + 8, y - 6, "|V|", 9.1, INK, align="center")
    text(center + 26, y - 2, "∑", 16, INK, align="center")
    text(center + 26, y - 12, "v∈V", 7.2, INK, align="center")
    text(center + 51, y, "logit(v)", 10, INK, align="center")
    for x0, x1, label, tint in (
        (center - 56, center - 12, "Target logit", ORANGE),
        (center, center + 66, "Mean logit", INK),
    ):
        line([(x0, y - 15), (x0, y - 17), (x1, y - 17), (x1, y - 15)], tint, 0.55)
        text((x0 + x1) / 2, label_baseline, label, 8.3, tint, align="center")

    def point_marker(cx, cy, color, r=2.6):
        pdf.setStrokeColor(HexColor("#FFFFFF"))
        pdf.setFillColor(HexColor(color))
        pdf.setLineWidth(0.65)
        pdf.circle(cx, cy, r, stroke=1, fill=1)

    # C. Track both scores across all checkpoints on a shared horizontal axis.
    divider = label_baseline - 7.4
    line([(207, divider + 5), (207, HEIGHT - 3)], "#CCD3DA", 0.55)
    line([(1, divider), (413, divider)], "#CCD3DA", 0.55)
    caption = divider - 13
    text(1, caption, "C", 10.5, bold=True)
    text(14, caption, "Behavioral and Internal Dynamics", 10.5, bold=True)
    text(412, caption, "Each curve scaled to 0–1", 8.3, GRAY, align="right")
    b_left, b_right, b_bottom, b_top = 26, 388, 24, caption - 9
    span = math.log1p(steps[-1])

    def xpos(step):
        return b_left + (b_right - b_left) * math.log1p(step) / span

    def scaled(values):
        low, high = min(values), max(values)
        return [b_bottom + (b_top - b_bottom) * (v - low) / (high - low) for v in values]

    mid = (b_bottom + b_top) / 2
    for level in (b_bottom, mid, b_top):
        line([(b_left, level), (b_right, level)], GRID, 0.45)
    for step, label in ((0, "0"), (10, "10"), (100, "100"), (1000, "1k"),
                        (10000, "10k"), (steps[-1], "143k")):
        x = xpos(step)
        line([(x, b_bottom), (x, b_top)], GRID, 0.35)
        text(x, b_bottom - 9.5, label, 8, GRAY, align="center")
    text(WIDTH / 2, 2.5, "Training step (log scale)", 8.5, GRAY, align="center")

    for x, side, name, color in (
        (b_left, -1, "Internal Score", BLUE),
        (b_right, 1, "Behavioral Score", ORANGE),
    ):
        line([(x, b_bottom), (x, b_top)], color, 0.68)
        for y, tick in ((b_bottom, "0"), (mid, "0.5"), (b_top, "1")):
            line([(x, y), (x + 1.6 * side, y)], color, 0.68)
            text(x + 4 * side, y - 2.55, tick, 7.7, color, True, "right" if side < 0 else "left")
        pdf.saveState()
        pdf.translate(x + side * 20.5, mid)
        pdf.rotate(-90 * side)
        text(0, -2.6, name, 8.3, color, True, "center", rotated=True)
        pdf.restoreState()

    x = xpos(steps[point])
    for key, color in (("behavior", ORANGE), ("rank", BLUE)):
        values = scaled(row[key])
        line(list(zip(map(xpos, steps), values)), color, 1.8)
        point_marker(x, values[point], color, 2.95)
    for x0, label, color in (
        (26, "Internal Dynamics", BLUE),
        (290, "Behavioral Dynamics", ORANGE),
    ):
        line([(x0, 5.3), (x0 + 17, 5.3)], color, 1.8)
        point_marker(x0 + 8.5, 5.3, color, 2.5)
        text(x0 + 22, 2.5, label, 8.6, color, True)
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="folder of the example run in the raw archive")
    args = parser.parse_args()
    if args.raw:
        write(extract(args.raw))
    saved = json.loads((ROOT / "evidence/primary_curves.json").read_text())
    example = json.loads(MATRIX.read_text())
    validate(example, saved)
    from replay_example import check

    logits = check(ROOT)
    if logits["curve_key"] != EXAMPLE or logits["step"] != RUN["step"]:
        raise ValueError("The raw logits and the intervention matrix use different checkpoints")
    token = logits["example"]
    if (token["prompt"], token["cue"], token["target"]) != (PROMPT_INDEX + 1, CUE, TARGET):
        raise ValueError("The raw logits do not match the highlighted prompt")
    draw(example, saved, token)
