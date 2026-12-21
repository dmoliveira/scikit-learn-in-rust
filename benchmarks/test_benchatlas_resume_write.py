"""Offline stubbed write/worker path for opt-in BenchAtlas resume."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchatlas_resume import record_resumable, recorded_orders
from test_benchatlas_resume import BUILDS, SELECTION, encode, fixture


class WriteTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def prepare(self, rounds=4):
        host, rows, screen, _ = fixture(rounds)
        host["resume_plan"] = dict(selection=SELECTION, builds=BUILDS,
                                   tol=1e-7, trees=None, models=None)
        self.host, self.rows, self.screen = host, rows, screen
        self.calls = []
        self.output = self.root / "new.jsonl"

    def measure(self, case, rng, builds):
        self.assertEqual(builds, BUILDS)
        row = deepcopy(self.rows[SELECTION.index(case)])
        for index, order in enumerate(recorded_orders(self.host["rounds"], rng)):
            self.assertEqual(list(row["trials"][index]), order)
            self.calls.extend((case, index, engine) for engine in order)
        return row

    def record(self, source=None, **overrides):
        params = dict(destination=self.output, screen=self.screen, host=self.host,
                      selection=SELECTION, expected_builds=BUILDS, measure=self.measure,
                      resume_from=source)
        params.update(overrides)
        return record_resumable(**params)

    def source(self, count):
        source = self.root / "old.jsonl"
        source.write_bytes(encode(self.host, *self.rows[:count]))
        return source

    def test_initial_and_every_resume_cut(self):
        for rounds in (1, 4, 6):
            self.prepare(rounds)
            full = self.root / f"full-{rounds}.jsonl"
            self.record(destination=full)
            full_bytes = full.read_bytes()
            full_calls = self.calls[:]
            self.assertEqual(full_bytes, encode(self.host, *self.rows))
            for count in range(len(self.rows) + 1):
                with self.subTest(rounds=rounds, completed=count):
                    self.calls.clear()
                    src = self.source(count)
                    before = src.read_bytes()
                    destination = self.root / f"resumed-{rounds}-{count}.jsonl"
                    self.record(src, destination=destination)
                    self.assertEqual(src.read_bytes(), before)
                    self.assertEqual(destination.read_bytes(), full_bytes)
                    self.assertTrue(destination.read_bytes().startswith(before))
                    self.assertEqual(self.calls, full_calls[count * rounds * 3:])

    def test_interruption_written_prefix_can_resume(self):
        self.prepare()
        interrupted = self.root / "interrupted.jsonl"

        def stop(case, rng, builds):
            if case == SELECTION[1]:
                raise TimeoutError("synthetic interrupted worker")
            return self.measure(case, rng, builds)

        with self.assertRaises(TimeoutError):
            self.record(destination=interrupted, measure=stop)
        prefix = interrupted.read_bytes()
        self.assertEqual(prefix, encode(self.host, self.rows[0]))
        self.calls.clear()
        self.record(interrupted)
        self.assertEqual(interrupted.read_bytes(), prefix)
        self.assertEqual(self.output.read_bytes(), encode(self.host, *self.rows))
        self.assertNotIn(SELECTION[0], [call[0] for call in self.calls])

    def test_existing_destination_and_same_path_do_not_measure(self):
        self.prepare()
        src = self.source(1)
        before = src.read_bytes()
        self.output.write_bytes(b"do not overwrite")
        with self.assertRaises(FileExistsError):
            self.record(src)
        with self.assertRaises(FileExistsError):
            self.record(src, destination=src)
        self.assertEqual(self.calls, [])
        self.assertEqual(src.read_bytes(), before)
        self.assertEqual(self.output.read_bytes(), b"do not overwrite")

    def test_destination_created_at_open_time(self):
        self.prepare()
        src = self.source(1)
        original_open = Path.open

        def racing_open(path, mode="r", *args, **kwargs):
            if path == self.output and mode == "xb":
                with original_open(path, "wb") as competitor:
                    competitor.write(b"another process won")
            return original_open(path, mode, *args, **kwargs)

        with patch.object(Path, "open", racing_open), self.assertRaises(FileExistsError):
            self.record(src)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.output.read_bytes(), b"another process won")
        self.assertEqual(src.read_bytes(), encode(self.host, self.rows[0]))

    def test_truncated_wrong_digest_and_changed_plan_launch_no_workers(self):
        self.prepare()
        src = self.source(1)
        bad_headers = [
            dict(self.host, runner_sha256="a" * 64),  # same version, other runner
            {k: v for k, v in self.host.items() if k != "resume_plan"},
            dict(self.host, resume_plan=dict(self.host["resume_plan"], tol=1e-3)),
            dict(self.host, resume_plan=dict(self.host["resume_plan"],
                                            selection=SELECTION[::-1])),
            dict(self.host, resume_plan=dict(self.host["resume_plan"],
                                            builds=dict(BUILDS, rust=("a" * 64, "b" * 64)))),
        ]
        for bad in [encode(h, self.rows[0]) for h in bad_headers] + [
                encode(self.host, self.rows[0])[:-1], encode(self.host, self.rows[1])]:
            with self.subTest(data=bad[:80]):
                src.write_bytes(bad)
                with self.assertRaises(ValueError):
                    self.record(src)
                self.assertEqual(src.read_bytes(), bad)
                self.assertFalse(self.output.exists())
                self.assertEqual(self.calls, [])

    def test_changed_frozen_baseline_header_only_no_workers(self):
        self.prepare()
        old, rows = {"benchmark_version": 7}, self.rows
        changed = deepcopy(rows)
        changed[-1]["trials"][0]["baseline"]["extension_sha256"] = "a" * 64
        self.screen = encode(old, *changed)
        self.host["screen_sha256"] = sha256(self.screen).hexdigest()
        src = self.source(0)
        with self.assertRaisesRegex(ValueError, "historical Rust build"):
            self.record(src)
        self.assertEqual(self.calls, [])
        self.assertFalse(self.output.exists())

    def test_invalid_new_row_is_not_appended(self):
        self.prepare()
        src = self.source(1)

        def corrupt(case, rng, builds):
            row = self.measure(case, rng, builds)
            row["trials"][0]["sklearn"]["warnings"] = ["stopped early"]
            return row

        with self.assertRaisesRegex(ValueError, "changed sklearn warnings"):
            self.record(src, measure=corrupt)
        self.assertEqual(self.output.read_bytes(), src.read_bytes())

    def test_future_version_must_be_explicitly_expected(self):
        self.prepare()
        self.host["benchmark_version"] = 8
        src = self.source(0)
        with self.assertRaisesRegex(ValueError, "expected the v7"):
            self.record(src)
        self.assertEqual(self.calls, [])
        self.record(src, benchmark_version=8)
        self.assertEqual(self.output.read_bytes(), encode(self.host, *self.rows))


if __name__ == "__main__":
    unittest.main()
