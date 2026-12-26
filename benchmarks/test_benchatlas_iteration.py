"""Offline checks of the scientific iteration recordings; no wheels or datasets."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import benchatlas_iteration_report as iteration
import benchatlas_quality_report as quality
from benchatlas_paper import check_tables
from benchatlas_search_figure import check


DATA = Path(__file__).resolve().parents[1] / "docs/research"
SCREEN = DATA / "benchatlas-v9/screen.jsonl"
HASH = sha256(SCREEN.read_bytes()).hexdigest()
CASES = {iteration.key(r): r for r in iteration.read(SCREEN)[1]}


class IterationStudyTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def edit(self, name, change):
        h, rows = iteration.read(DATA / name)
        change(h, rows)
        path = self.root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in [h, *rows]))
        return path

    def test_tables_and_transcription_error(self):
        source = (DATA / "scientific-iteration.tex").read_text()
        check_tables(DATA, source)
        with self.assertRaisesRegex(ValueError, "minute table"):
            check_tables(DATA, source.replace("168 / 168", "168 / 169"))

    def test_minute_replication(self):
        for path in DATA.glob("search-*.jsonl"):
            (self.root / path.name).write_bytes(path.read_bytes())
        for message, change in (
            ("inputs", lambda h, r: h["hashes"]["fashion"].reverse()),
            ("sequence", lambda h, r: r[0]["results"]["rust"]["completed"].pop(0)),
            ("held-out", lambda h, r: r[0]["results"]["rust"]["holdout"]["cifar"].update(accuracy=0)),
            ("wheel", lambda h, r: r[0]["results"]["rust"]["identity"].reverse()),
        ):
            with self.subTest(message):
                self.edit("search-minute-peer.jsonl", change)
                with self.assertRaisesRegex(ValueError, message):
                    check(self.root)

    def test_phase_medians_and_fit_identity(self):
        def check_phase(update, message):
            def change(h, rows):
                update(rows[3]["trials"][2]["rust"])
            path = self.edit("prediction-products.jsonl", change)
            with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, message):
                iteration.report(path, CASES, HASH)
        check_phase(lambda t: t["fit"].update(cpu_median_ms=1.), "CPU timing")
        check_phase(lambda t: t["predict"].update(peak_mib=1.), "RSS")
        check_phase(lambda t: t.update(centers_sha256="0"*64), "centers_sha256")

    def test_deadline_excludes_late_trials(self):
        def change(h, rows):
            rows[0]["results"]["candidate"]["completed"][-1]["elapsed_ns"] = h["budget_ns"]
        phase = "prediction-products.jsonl"
        (self.root / phase).write_bytes((DATA / phase).read_bytes())
        self.edit("prediction-budget-peer.jsonl", change)
        with self.assertRaisesRegex(ValueError, "completion time"):
            iteration.budget(self.root, CASES, HASH, "prediction-products", "prediction-budget-peer")

    def test_forest_seeds_and_rare_class(self):
        frozen = {(n, m): r for (n, m, tag), r in CASES.items() if not tag}
        for message, change in (
            ("settings", lambda h, r: r[0]["results"][1]["options"].update(random_state=42)),
            ("recall", lambda h, r: r[4]["counts"].pop()),
        ):
            with self.subTest(message):
                path = self.edit("quality-forests.jsonl", change)
                with self.assertRaisesRegex(ValueError, message):
                    quality.validate(path, frozen, HASH)

    def test_har_iteration_count(self):
        def change(h, rows):
            rows[2]["trials"][-1]["rust"]["iterations"] -= 1
        path = self.edit("har-stopping.jsonl", change)
        release, _ = iteration.read(DATA / "quality-binary.jsonl")
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "HAR rust"):
            quality.validate_har(path, CASES["har", "linear", ""], release)


if __name__ == "__main__":
    unittest.main()
