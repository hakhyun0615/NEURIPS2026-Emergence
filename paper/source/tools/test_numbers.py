"""Regression checks for manuscript drift, performed on temporary copies only."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

import verify_numbers as verifier


class NumberChecks(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="paper-numbers-")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        source = verifier.ROOT
        files, _, figures = verifier.read_sources(source)
        paths = set(files) | {f for names in figures.values() for f in names}
        paths.update(verifier.FIGURE_INPUTS)
        for name in paths:
            (self.root / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source / name, self.root / name)
        shutil.copytree(source / "evidence", self.root / "evidence")
        self.main = self.root / "sections/interventions.tex"

    def record(self):
        verifier.verify(self.root, record=True)

    def verify(self):
        verifier.verify(self.root)

    def replace(self, path, before, after):
        source = path.read_text()
        self.assertIn(before, source)
        path.write_text(source.replace(before, after, 1))

    def test_missing_lock_and_unchanged_copy(self):
        with self.assertRaisesRegex(ValueError, "missing reviewed"):
            self.verify()
        self.record()
        self.verify()
        self.main.write_text(self.main.read_text() + "\nWording may change. % 999\n")
        self.verify()

    def test_early_fall_counts_require_the_right_runs(self):
        macros = self.root / "tables/timing_macros.tex"
        self.replace(macros, r"\AllEarlyRuns}{22}", r"\AllEarlyRuns}{23}")
        with self.assertRaisesRegex(ValueError, "AllEarlyRuns"):
            self.record()
        self.replace(macros, r"\AllEarlyRuns}{23}", r"\AllEarlyRuns}{22}")
        self.replace(macros, r"\DropFiveBefore}{138}", r"\DropFiveBefore}{137}")
        with self.assertRaisesRegex(ValueError, "DropFiveBefore"):
            self.record()

    def test_small_positive_target_bound_survives_rounding(self):
        from make_tables import target_interval

        self.assertEqual(target_interval({"interval": [0.004672762, 0.217218055]}), "[+0.005, +0.217]")
        self.assertEqual(target_interval({"interval": [-0.15, 0.38]}), "[-0.15, +0.38]")

    def test_early_decline_count_matches_curves(self):
        macros = self.root / "tables/timing_macros.tex"
        self.replace(macros, r"\BelowAtSixtyFour}{139}", r"\BelowAtSixtyFour}{140}")
        with self.assertRaisesRegex(ValueError, "BelowAtSixtyFour"):
            self.record()

    def test_unreviewed_literals_and_signs(self):
        self.main.write_text(self.main.read_text() + "\nIntervals $[-0.12, +0.79]$ for 47 runs.\n")
        self.record()
        for before, after in (("-0.12", "+0.12"), ("0.79", "0.97"), ("47 runs", "48 runs")):
            text = self.main.read_text()
            self.replace(self.main, before, after)
            with self.assertRaisesRegex(ValueError, "sections/interventions.tex/numbers"):
                self.verify()
            self.main.write_text(text)

    def test_unique_example_accepts_a_macro_but_rejects_a_wrong_value(self):
        # The appendix cites the two rounded means through generated commands.
        appendix = self.root / "sections/appendix/interventions.tex"
        self.assertIn(r"\UniqueOwnShort", appendix.read_text())
        self.record()
        macros = self.root / "tables/results_macros.tex"
        self.replace(
            macros,
            r"\newcommand{\UniqueOwnShort}{0.53}",
            r"\newcommand{\UniqueOwnShort}{0.92}",
        )
        with self.assertRaisesRegex(ValueError, "0.53"):
            self.verify()
        with self.assertRaisesRegex(ValueError, "0.53"):
            self.record()

    def test_unverified_tables_and_macros(self):
        self.record()
        table = self.root / "tables/draws.tex"
        self.replace(table, "596", "597")
        with self.assertRaisesRegex(ValueError, "draws.tex"):
            self.record()
        self.replace(table, "597", "596")
        macros = self.root / "tables/timing_macros.tex"
        self.replace(macros, r"\SwapOtherPairs}{480}", r"\SwapOtherPairs}{460}")
        with self.assertRaisesRegex(ValueError, "SwapOtherPairs"):
            self.verify()

    def test_extra_inputs_and_macro_references(self):
        extra = self.root / "extra.tex"
        extra.write_text(r"\newcommand{\NewMeasure}{0.543}" + "\n")
        self.main.write_text(self.main.read_text() + "\n" + r"\input{extra} $\NewMeasure$" + "\n")
        self.record()
        self.replace(extra, "0.543", "0.5432")
        with self.assertRaisesRegex(ValueError, "NewMeasure"):
            self.verify()
        self.replace(extra, "0.5432", "0.543")
        self.replace(self.main, r"$\NewMeasure$", r"$\DiffPairs$")
        with self.assertRaisesRegex(ValueError, "references"):
            self.verify()

    def test_reselection_drift(self):
        self.record()
        path = self.root / "evidence/landmarks.json"
        obj = json.loads(path.read_text())
        obj["primary"]["half"]["five"]["different"]["estimate"] += 0.05
        path.write_text(json.dumps(obj))
        # The split by component type must add up to the same contrast.
        with self.assertRaisesRegex(ValueError, "type split of half/five"):
            self.record()

    def test_component_types_must_partition_the_pairs(self):
        path = self.root / "evidence/component_types.json"
        data = json.loads(path.read_text())
        data["primary"]["bottom"]["five"]["head"]["n"] -= 2
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "type split of bottom/five"):
            self.record()

    def test_selected_heads_must_match_the_selections(self):
        path = self.root / "evidence/component_types.json"
        data = json.loads(path.read_text())
        data["heads"]["primary"]["bottom"]["by_task"]["induction"] += 1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "head counts under bottom"):
            self.record()

    def test_rank_change_must_follow_the_curves(self):
        path = self.root / "evidence/midpoint_change.json"
        data = json.loads(path.read_text())
        data["primary"]["own"]["all"]["falls"] -= 1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "own rank change"):
            self.record()

    def test_figure_selection_must_follow_the_same_crossing(self):
        path = self.root / "evidence/primary_sets.json"
        obj = json.loads(path.read_text())
        obj["half"]["160m-1"]["sva4"]["step"] = 143000
        path.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError, "selection and timing disagree"):
            self.record()

    def test_example_must_score_the_target_even_when_the_prediction_is_wrong(self):
        path = self.root / "evidence/example_logits.json"
        data = json.loads(path.read_text())
        token = data["example"]
        token["score"] = token["prediction_logit"] - token["vocab_mean"]
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "centered target"):
            self.record()

    @unittest.skipUnless(shutil.which("pdftotext"), "PDF inspection needs Poppler")
    def test_overview_shows_the_rule_and_labels_both_axes(self):
        pdf = self.root / "figures/overview.pdf"
        text = subprocess.check_output(["pdftotext", "-raw", str(pdf), "-"], text=True)
        panels = "".join(text.split())
        self.assertTrue(panels.startswith("AInternalScore"))
        matrix, rest = panels.split("BBehavioralScore", 1)
        prompt, chart = rest.split("CBehavioralandInternalDynamics", 1)
        self.assertIn("EffectiveRank=InternalScore", matrix)
        for label in ("...planetPast...planet", "BehavioralScore", "logit(Past)", "−", "∑", "v∈V", "logit(v)", "TargetlogitMeanlogit"):
            self.assertIn(label, prompt)
        # The only digit in the prompt panel is the numerator in the mean.
        self.assertEqual("".join(c for c in prompt if c.isdigit()), "1")
        self.assertNotRegex(prompt, r"(?i)predict|earth|moon|V=Vocabulary|Vocabularymean")
        self.assertIn("Eachcurvescaledto0–1", chart)
        self.assertIn("0 10 100 1k 10k 143k", " ".join(text.split()))
        self.assertIn("Trainingstep(logscale)", chart)
        for label in ("InternalScore", "BehavioralScore", "InternalDynamics", "BehavioralDynamics"):
            self.assertIn(label, chart)
        self.assertNotRegex(chart, r"(?i)step1,?000\b")

    @unittest.skipUnless(shutil.which("pdftotext"), "PDF inspection needs Poppler")
    def test_overview_panel_labels_align(self):
        pdf = self.root / "figures/overview.pdf"
        boxes = subprocess.check_output(["pdftotext", "-bbox", str(pdf), "-"])
        page = ET.fromstring(boxes).find(".//{*}page")
        words = page.findall(".//{*}word")
        mid = float(page.attrib["width"]) / 2
        a, b, c = [next(w for w in words if w.text == ch).attrib for ch in "ABC"]
        self.assertLess(float(a["xMax"]), mid)
        self.assertGreater(float(b["xMin"]), mid)
        self.assertAlmostEqual(float(a["yMin"]), float(b["yMin"]), delta=1.0)
        self.assertAlmostEqual(float(a["xMin"]), float(c["xMin"]), delta=1.0)
        # A and B share the top row. C spans the lower row.
        start = float(c["yMin"])
        self.assertGreater(start, float(page.attrib["height"]) / 2)
        upper = [w.attrib for w in words if float(w.attrib["yMin"]) < start]
        bottoms = [
            max(float(w["yMax"]) for w in upper if (float(w["xMin"]) < mid) == left)
            for left in (True, False)
        ]
        self.assertLess(max(bottoms), start)
        self.assertLess(max(bottoms) - min(bottoms), 1.0, bottoms)
        # The x ticks span both columns and the two legend entries share a baseline.
        lower = {w.text: w.attrib for w in words if float(w.attrib["yMin"]) > start}
        self.assertLess(float(lower["10"]["xMin"]), mid)
        self.assertGreater(float(lower["143k"]["xMin"]), mid)
        legend = [float(w.attrib["yMax"]) for w in words
                  if w.text == "Dynamics" and float(w.attrib["yMin"]) > float(c["yMax"])]
        self.assertEqual(len(legend), 2)
        self.assertAlmostEqual(*legend, delta=1.0)

    def test_math_symbols_have_explicit_pdf_encodings(self):
        # Core Graphics drops these symbols when Type 1 uses its built-in encoding.
        for name in ("overview", "trajectories"):
            with self.subTest(figure=name):
                data = (self.root / "figures" / (name + ".pdf")).read_bytes()
                self.assertIn(b"/Differences", data)
                entries = data.split(b"/Differences", 1)[1].split(b"[", 1)[1].split(b"]", 1)[0]
                # Each integer sets the byte position for the names that follow.
                mapping = {}
                for item in entries.split():
                    if item.isdigit():
                        code = int(item)
                    else:
                        mapping[code] = item
                        code += 1
                self.assertEqual(mapping[45], b"/minus")
                self.assertEqual(mapping[206], b"/element")
                self.assertEqual(mapping[229], b"/summation")

    @unittest.skipUnless(shutil.which("pdftotext"), "PDF inspection needs Poppler")
    def test_size_panels_display_all_tasks_and_sizes(self):
        pdf = self.root / "figures/timing_sizes.pdf"
        text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
        for label in ["70M", "160M", "410M", "SVA", "Induction", "IOI", "Factual", "Docstring"]:
            self.assertEqual(text.count(label), 1)

    def test_intervals_must_match_the_plotted_effects(self):
        self.replace(self.root / "tables/effects.tex", "-0.18", "-0.08")
        with self.assertRaisesRegex(ValueError, "effects"):
            self.record()

    def test_trajectory_companion_is_checked(self):
        self.record()
        path = self.root / "figures/trajectories.pdf"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "trajectories.pdf"):
            self.verify()

    def test_absent_drops_are_not_delays(self):
        table = self.root / "tables/drop_tasks.tex"
        self.replace(table, "29 & 24 & 3 & 0 & 2", "29 & 26 & 3 & 0 & 0")
        with self.assertRaisesRegex(ValueError, "drop_tasks"):
            self.record()

    def test_drop_exceptions_and_later_midpoints(self):
        text = (self.root / "evidence/primary_curves.json").read_text()
        self.assertEqual(verifier.check_drop_leads(json.loads(text)), 137)
        # A midpoint between the drop and step 700 keeps the lead count but
        # contradicts the statement that every other midpoint follows step 700.
        data = json.loads(text)
        data["rows"]["pythia-70m/docstring/seed1"]["midpoint"] = 600
        with self.assertRaisesRegex(ValueError, "midpoints after the drops"):
            verifier.check_drop_leads(data)
        # An early midpoint outside IOI at 70M changes which cases are exceptions.
        data = json.loads(text)
        data["rows"]["pythia-160m/docstring/seed1"]["midpoint"] = 20
        with self.assertRaisesRegex(ValueError, "early IOI midpoints"):
            verifier.check_drop_leads(data)

    def test_changed_evidence_and_figure(self):
        extra = self.root / "evidence/unlinked.json"
        extra.write_text('{"n": 120}')
        self.record()
        extra.write_text('{"n": 121}')
        with self.assertRaisesRegex(ValueError, "unlinked.json"):
            self.verify()
        extra.write_text('{"n": 120}')
        figure = next((self.root / "figures").glob("*.pdf"))
        figure.write_bytes(figure.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "figures/"):
            self.verify()

    def test_evidence_drift_cannot_be_recorded(self):
        path = self.root / "evidence/matched_points.json"
        payload = json.loads(path.read_text())
        payload["panels"]["primary"]["points"]["end"]["all"]["first"] += 1
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "matching points"):
            self.record()

    def test_comment_and_tex_numbers(self):
        text = r"The change was $-0.031$ or 3.1\% in two of 10{,}000. % 9"
        self.assertEqual(
            verifier.numbers(verifier.strip_comments(text)),
            ["-0.031", r"3.1\%", "two", "10000"],
        )

    def test_replication_evidence_requires_matching_table(self):
        path = self.root / "evidence/matched_points.json"
        payload = json.loads(path.read_text())
        payload["panels"]["py0"]["points"]["end"]["other"] -= 3
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "tables/matched_points.tex"):
            self.record()


if __name__ == "__main__":
    unittest.main()
