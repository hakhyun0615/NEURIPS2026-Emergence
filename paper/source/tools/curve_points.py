"""Start, middle and end of the fall of a rank curve and of the rise of a score curve."""

import math


def crossing(steps, z, level, sign):
    """First crossing of a level, interpolated in log step as in src/analysis/matched_points.py."""
    k = next(i for i, v in enumerate(z) if sign * (v - level) >= 0)
    if k == 0:
        return 0.0
    share = (level - z[k - 1]) / (z[k] - z[k - 1])
    a, b = steps[k - 1], steps[k]
    return a + share * (b - a) if a == 0 else math.exp(math.log(a) + share * math.log(b / a))


def three_points(steps, z, sign):
    """Start, middle and end of the fall of a rank curve (-1) or of the rise of a score curve (1).

    The end is the checkpoint of the extreme itself and is not interpolated.
    """
    base = sum(z[:3]) / 3
    peak = max(z) if sign > 0 else min(z)
    levels = (base + 0.1 * (peak - base), base + 0.5 * (peak - base))
    return [*(crossing(steps, z, v, sign) for v in levels), steps[z.index(peak)]]
