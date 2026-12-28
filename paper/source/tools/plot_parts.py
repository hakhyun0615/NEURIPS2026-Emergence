"""Drawing parts shared by the figures of Sections 4 and 5.

Every figure is 414 points wide, like the other figures of the manuscript, unless it stands
beside its caption, and uses the same palette. Blue marks the focal series, orange the Behavioral Score, and
gray the comparisons. Groups without a focal series use shades of the same blue.
"""

import json
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
from figure_style import BLUE, BOLD, GRAY, GRID, INK, ORANGE, REGULAR, Canvas

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 414
LAST = 143000
TASKS = (
    ("sva4", "SVA"),
    ("induction", "Induction"),
    ("ioi", "IOI"),
    ("factual", "Factual"),
    ("docstring", "Docstring"),
)
MODELS = (("pythia-70m", "70M"), ("pythia-160m", "160M"), ("pythia-410m", "410M"))
# Cells of the two heat maps of tasks by tasks.
CELL_WIDTH, CELL_HEIGHT = 33.2, 12.0
MUTED = "#89939C"


def load(name):
    return json.loads((ROOT / "evidence" / f"{name}.json").read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def mix(color, share):
    """The color at `share` of the way from white to `color`."""
    check(0 <= share <= 1, f"share of a color: {share}")
    parts = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(255 + (p - 255) * share):02X}" for p in parts)


# The blue of the other figures from dark to light, for groups of which none is the focal series.
SHADES = tuple(mix(BLUE, share) for share in (1, 0.72, 0.46, 0.22))


def step_axis(left, right, first=0, last=LAST):
    """Position of a training step between two edges, on the scale log(1 + step)."""
    start, span = math.log1p(first), math.log1p(last) - math.log1p(first)
    return lambda step: left + (right - left) * (math.log1p(step) - start) / span


class Sheet:
    """One page of a figure."""

    def __init__(self, name, title, height, width=WIDTH):
        self.height, self.width = height, width
        self.pdf = Canvas(str(ROOT / "figures" / f"{name}.pdf"), pagesize=(width, height), invariant=True)
        self.pdf.setTitle(title)
        self.pdf.setLineJoin(1)

    def text(self, x, y, value, size=8.8, color=INK, bold=False, align="left", turned=False):
        """Write a label and return the coordinate at which it ends."""
        value, face = str(value), BOLD if bold else REGULAR
        width = stringWidth(value, face, size)
        start = -{"left": 0, "center": width / 2, "right": width}[align]
        low, high = (y, x) if turned else (x, y)
        limit = self.height if turned else self.width
        check(low + start >= 0 and low + start + width <= limit, f"label does not fit: {value}")
        check(0 <= high <= (self.width if turned else self.height), f"label outside the page: {value}")
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setFont(face, size)
        if turned:
            self.pdf.saveState()
            self.pdf.translate(x, y)
            self.pdf.rotate(90)
            self.pdf.drawString(start, 0, value)
            self.pdf.restoreState()
        else:
            self.pdf.drawString(x + start, y, value)
        return low + start + width

    def line(self, points, color=GRID, width=0.5, dash=None, cap=0):
        path = self.pdf.beginPath()
        path.moveTo(*points[0])
        for point in points[1:]:
            path.lineTo(*point)
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(width)
        self.pdf.setLineCap(cap)
        if dash:
            self.pdf.setDash(*dash)
        self.pdf.drawPath(path, stroke=1, fill=0)
        self.pdf.setDash()
        self.pdf.setLineCap(0)

    def area(self, points, color):
        path = self.pdf.beginPath()
        path.moveTo(*points[0])
        for point in points[1:]:
            path.lineTo(*point)
        path.close()
        self.pdf.setFillColor(HexColor(color))
        self.pdf.drawPath(path, stroke=0, fill=1)

    def box(self, x, y, width, height, color, radius=0, edge=None):
        self.pdf.setFillColor(HexColor(color))
        if edge:
            self.pdf.setStrokeColor(HexColor(edge))
            self.pdf.setLineWidth(0.5)
        if radius:
            self.pdf.roundRect(x, y, width, height, radius, stroke=int(bool(edge)), fill=1)
        else:
            self.pdf.rect(x, y, width, height, stroke=int(bool(edge)), fill=1)

    def dot(self, x, y, color, radius=2.7):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.circle(x, y, radius, stroke=0, fill=1)

    def interval(self, x, low, high, color, width=1.3, cap=2.0):
        """A vertical interval with short ends."""
        self.line([(x, low), (x, high)], color, width)
        for y in (low, high):
            self.line([(x - cap, y), (x + cap, y)], color, 0.9)

    def key(self, x, y, label, color, width=2.0, dash=None, size=8.6, cap=0, mark=False, length=13):
        """A sample of a line, or of a point, with its name. Returns where the entry ends."""
        if mark:
            self.dot(x + 6, y + 2.8, color)
        else:
            self.line([(x, y + 2.8), (x + length, y + 2.8)], color, width, dash, cap)
        return self.text(x + length + 3, y, label, size, color if color in (BLUE, ORANGE) else GRAY)

    def swatch(self, x, y, label, color, size=8.6, edge=None):
        """A filled square with its name. Returns where the entry ends."""
        self.box(x, y - 0.6, 7.6, 7.2, color, edge=edge)
        return self.text(x + 10.5, y, label, size, GRAY)

    def save(self):
        self.pdf.save()


def frame(sheet, x, y, width, height, low, high, ticks, labels=True, size=8.4, form=None):
    """Horizontal guides of a plot and the map from a value to its height."""
    form = form or (lambda v: f"{v:g}".replace("-", "−"))

    def ypos(value):
        return y + (value - low) / (high - low) * height

    for tick in ticks:
        sheet.line([(x, ypos(tick)), (x + width, ypos(tick))], GRID, 0.5)
        if labels:
            sheet.text(x - 3, ypos(tick) - 2.7, form(tick), size, GRAY, align="right")
    return ypos


def step_ticks(sheet, y, xpos, ticks, size=8.4, offsets=None):
    """Short outward ticks under a training curve."""
    for step, label in ticks:
        x = xpos(step)
        sheet.line([(x, y), (x, y - 2.2)], GRAY, 0.5)
        sheet.text(x + (offsets or {}).get(step, 0), y - 10.5, label, size, GRAY, align="center")


def heat_map(sheet, left, bottom, values, colors, row_title, breaks):
    """Signed task matrix with the same discrete intervals in the cells and key.

    Breaks are positive magnitudes in increasing order. A boundary belongs to
    the interval closer to zero. Missing comparisons have no fill.
    """
    top = bottom + CELL_HEIGHT * len(TASKS)
    width = CELL_WIDTH * len(TASKS)
    check(0 < breaks[0] < breaks[1] < breaks[2] < breaks[3], "heat map boundaries")
    palettes = [[mix(color, t) for t in (0.23, 0.45, 0.78, 1)] for color in colors]
    sheet.text(left - 4, top + 4, row_title, 8.6, GRAY, align="right")
    for j, (_, name) in enumerate(TASKS):
        sheet.text(left + (j + 0.5) * CELL_WIDTH, top + 4, name, 8.3, align="center")
    for i, (row, name) in enumerate(TASKS):
        y = top - (i + 1) * CELL_HEIGHT
        sheet.text(left - 4, y + CELL_HEIGHT / 2 - 2.7, name, 8.6, align="right")
        for j, (column, _) in enumerate(TASKS):
            value = values[row][column]
            x = left + j * CELL_WIDTH
            if value is None:
                cx, cy = x + CELL_WIDTH / 2, y + CELL_HEIGHT / 2
                sheet.line([(cx - 3, cy), (cx + 3, cy)], MUTED, 0.7)
                continue
            check(abs(value) <= breaks[-1], f"unmapped value: {value}")
            index = next(k for k, limit in enumerate(breaks) if abs(value) <= limit)
            fill = palettes[value > 0][index] if value else "#F4F5F6"
            sheet.box(x + 0.6, y + 0.6, CELL_WIDTH - 1.2, CELL_HEIGHT - 1.2, fill)

    # Label boundaries rather than centers, since the intervals are unequal.
    labels = [-v for v in reversed(breaks)] + [0] + list(breaks)
    swatches = palettes[0][::-1] + palettes[1]
    stride = (width - 16) / len(swatches)
    for j, color in enumerate(swatches):
        sheet.box(left + 8.3 + j * stride, bottom - 11, stride - 0.6, 5.2, color)
    for j, value in enumerate(labels):
        label = f"{value:g}".replace("-", "−")
        sheet.text(left + 8 + j * stride, bottom - 20, label, 8.2, GRAY, align="center")


__all__ = [
    "BLUE",
    "BOLD",
    "CELL_HEIGHT",
    "CELL_WIDTH",
    "GRAY",
    "GRID",
    "INK",
    "LAST",
    "MODELS",
    "MUTED",
    "ORANGE",
    "REGULAR",
    "ROOT",
    "SHADES",
    "Sheet",
    "TASKS",
    "WIDTH",
    "check",
    "frame",
    "heat_map",
    "load",
    "mix",
    "step_axis",
    "step_ticks",
]
