"""Offline integrity checks for leave-one-out Ridge and SciFact."""
from copy import deepcopy
from pathlib import Path
import unittest

import benchatlas_throughput_report as audit


ROOT = Path(__file__).resolve().parents[1] / "docs/research"


class ThroughputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.studies = audit.check(ROOT)
        cls.press = cls.studies["press-fast-m1"]
        results = cls.press[1][0]["results"]
        cls.builds = {k: results[e]["identity"] for k, e in zip(
            (audit.OLD, audit.SECOND, "sklearn"), audit.RIDGE)}

    def test_press_rejects_different_grid_clock_score_and_prediction(self):
        original = audit.read(ROOT / "search-paired.jsonl")[0]
        for message, edit in (
            ("log-spaced", lambda h, g: h["grids"]["31"].reverse()),
            ("median_ms", lambda h, g: g["total"].update(cpu_median_ms=0)),
            ("score", lambda h, g: g.update(max_score_gap=1.)),
            ("prediction", lambda h, g: g.update(prediction_sha256="0"*64)),
            ("penalty", lambda h, g: g.update(alpha=-1.)),
        ):
            with self.subTest(message):
                h, rows = deepcopy(self.press)
                edit(h, rows[1]["results"]["rust"]["grids"]["31"])
                with self.assertRaisesRegex(ValueError, message):
                    audit.validate_ridge(h, rows, original, self.builds.copy(), {})

    def test_scifact_checks_ranked_ids_and_distinguishes_controls(self):
        for message, edit in (
            ("ranking", lambda h, r: r.update(ids_sha256=h["expected"]["tfidf"])),
            ("wheel", lambda h, r: r.update(identity=self.builds[audit.OLD])),
            ("quality", lambda h, r: h["quality"].update(tied=0)),
            ("recipe", lambda h, r: h.update(k1=2.)),
            ("RSS", lambda h, r: r["phases"]["prepare"].update(peak_mib=0.)),
        ):
            with self.subTest(message):
                h, rows = deepcopy(self.studies["bm25-fast-m1"])
                edit(h, rows[2]["results"]["bm25"])
                with self.assertRaisesRegex(ValueError, message):
                    audit.validate_text(h, rows, ROOT / "benchatlas-v9/screen.jsonl", self.builds)

    def test_deadline_and_independent_reference_include_extra_seeds(self):
        for message, edit in (
            ("late", lambda h, r: r.__setitem__(1, h["budget_ns"])),
            ("seed", lambda h, r: r.__setitem__(0, 42)),
            ("quality", lambda h, r: r.__setitem__(5, 0.)),
        ):
            with self.subTest(message):
                h, rows = deepcopy(self.studies["press-budget-m1"])
                edit(h, rows[0]["results"]["rust"]["completed"][-1])
                with self.assertRaisesRegex(ValueError, message):
                    audit.validate_budget(h, rows, self.press[0], self.builds)

    def test_response_replay_requires_the_same_inputs_and_model(self):
        for message, edit in (
            ("protocol", lambda h, r: h.update(calls=1)),
            ("round", lambda h, r: r.update(round=11)),
            ("prediction", lambda h, r: r["results"]["rust"].update(alpha=1.)),
            ("median_ms", lambda h, r: r["results"]["rust"]["timing"]["trials_ms"].pop()),
        ):
            with self.subTest(message):
                h, rows = deepcopy(self.studies["press-response-m5"])
                edit(h, rows[0])
                with self.assertRaisesRegex(ValueError, message):
                    audit.validate_response(h, rows, self.studies["press-fast-m5"], ROOT / "press-fast-m5.jsonl")

    def test_regression_screen_needs_both_clocks_and_five_losses_on_either(self):
        ref = dict.fromkeys(audit.CLOCKS, 1.)
        loss = dict.fromkeys(audit.CLOCKS, 1.10)
        wall = dict(loss, cpu_median_ms=1.)
        self.assertFalse(audit.regression([(ref, dict.fromkeys(audit.CLOCKS, 1.05))] * 6))
        self.assertFalse(audit.regression([(ref, wall)] * 6))
        self.assertFalse(audit.regression([(ref, loss)] * 4 + [(ref, ref)] * 2))
        self.assertTrue(audit.regression([(ref, loss)] * 4 + [(ref, wall), (ref, ref)]))

    def test_published_timings_come_from_the_paired_recordings(self):
        report = (ROOT / "leave-one-out-and-retrieval.md").read_text().splitlines()
        for row in audit.budget_rows(self.studies):
            self.assertIn(row, report)
        for table in (audit.ridge_rows, audit.retrieval_rows):
            for host in ("m1", "m5"):
                rows = list(table(self.studies, host))
                start = report.index(rows[0])
                self.assertEqual(report[start:start + len(rows)], rows)


if __name__ == "__main__":
    unittest.main()
