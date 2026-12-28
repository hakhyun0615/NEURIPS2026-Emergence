"""Checks for the unique-component contrast by component type."""

import unittest

from src.analysis import component_types


class ComponentTypeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = component_types.verify()

    def test_types_partition_the_pairs_with_different_sets(self):
        for panel in component_types.PANELS:
            for rule in ("bottom", "half"):
                for cell in self.report[panel][rule].values():
                    self.assertEqual(cell["mlp"]["n"] + cell["head"]["n"], cell["all"]["n"])
                    self.assertEqual(cell["side"]["target"]["n"], cell["side"]["source"]["n"])
                    self.assertEqual(
                        sum(cell["side"][k]["n"] for k in ("target", "source", "both")),
                        cell["head"]["n"],
                    )

    def test_primary_counts(self):
        bottom = self.report["primary"]["bottom"]["five"]
        self.assertEqual([bottom[k]["n"] for k in ("all", "mlp", "head")], [232, 86, 146])
        # Every pair with Induction has a head among its unique components.
        self.assertEqual(bottom["induction"]["with"]["all"]["n"], 112)
        self.assertEqual(bottom["induction"]["with"]["head"]["n"], 112)
        self.assertEqual(bottom["induction"]["without"]["all"]["n"], 120)
        self.assertEqual(self.report["primary"]["half"]["five"]["head"]["n"], 0)
        heads = self.report["heads"]["primary"]
        self.assertEqual(heads["bottom"]["heads"], 39)
        self.assertEqual(heads["bottom"]["by_task"]["induction"], 31)
        self.assertEqual(heads["half"]["heads"], 0)

    def test_support_covers_every_bottom_pair(self):
        support = self.report["primary"]["support"]["five"]
        self.assertEqual(sum(v for kind in support.values() for v in kind.values()), 232)
        self.assertEqual(support["head"]["bottom_only"] + support["mlp"]["bottom_only"], 94)

    def test_component_ids_are_checked(self):
        self.assertTrue(component_types.is_head("h3.2"))
        self.assertFalse(component_types.is_head("m0"))
        with self.assertRaisesRegex(ValueError, "component ID"):
            component_types.is_head("x1")


if __name__ == "__main__":
    unittest.main()
