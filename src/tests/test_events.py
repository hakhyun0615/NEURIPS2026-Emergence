"""Check the crossing rules and the tolerance for interpolated times."""

import math
import unittest

from src.analysis.events import event_pair
from src.analysis.verify_paper import check_timing_figure


class FigureTimingTests(unittest.TestCase):
    @staticmethod
    def curves(**changes):
        row = dict(rank=[8.0, 4.0], behavior=[0.0, 1.0], bottom=10, half=6.0, midpoint=7.0)
        return {"steps": [4, 10], "rows": {"example": {**row, **changes}}}

    def test_roundoff_only_for_interpolated_times(self):
        check_timing_figure(self.curves(half=math.nextafter(6.0, math.inf)), self.curves())
        with self.assertRaisesRegex(ValueError, "example rank"):
            check_timing_figure(self.curves(rank=[8.0, math.nextafter(4.0, math.inf)]), self.curves())
        with self.assertRaisesRegex(ValueError, "example bottom"):
            check_timing_figure(self.curves(bottom=4), self.curves())
        with self.assertRaisesRegex(ValueError, "example midpoint"):
            check_timing_figure(self.curves(midpoint=7.001), self.curves())

    def test_roundoff_cannot_change_a_lead(self):
        with self.assertRaisesRegex(ValueError, "figure lead"):
            check_timing_figure(self.curves(half=math.nextafter(7.0, 0.0)), self.curves(half=7.0))


class EventRuleTests(unittest.TestCase):
    def test_only_internal_threshold_changes(self):
        # The first three ranks average 10. Their maximum is 12, the final minimum 4.
        curve = {0: (8, 0), 1: (12, 0), 2: (10, 0), 4: (8, 2), 8: (4, 8)}
        for rule, time in [
            ("default", 4 * 2**0.8),  # Rank 4.8 on a log-step interval.
            ("halfBase", 4 * 2**0.25),  # Rank 7.
        ]:
            with self.subTest(rule=rule):
                internal, midpoint = event_pair(curve, rule)
                self.assertAlmostEqual(internal, time)
                self.assertAlmostEqual(midpoint, 4 * 2 ** (1 / 3))

    def test_no_internal_drop_is_undefined(self):
        curve = {0: (2, 0), 1: (2, 0), 2: (2, 0), 4: (2, 4)}
        for rule in ("default", "halfBase"):
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                event_pair(curve, rule)


if __name__ == "__main__":
    unittest.main()
