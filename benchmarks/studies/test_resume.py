"""Checkpoint failure boundaries: run from the repository root after the release build."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import resume


def data():
    return resume.load_diabetes(return_X_y=True, scaled=False)


def crash_before_replace(path):
    """Lose the writer with a new, flushed score still in the temporary file."""
    def abort(source, target):
        if Path(target) != path or not Path(source).is_file():
            raise AssertionError("unexpected replacement")
        os._exit(73)

    with patch.object(resume.os, "replace", abort):
        resume.search(*data(), path)


class Recovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = data()
        cls.control = resume.search(cls.x, cls.y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "search.json"
            resume.search(cls.x, cls.y, path, 17)
            cls.prefix = path.read_bytes()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "search.json"
        self.path.write_bytes(self.prefix)

    def refused(self, x=None, y=None, stop=None):
        before = self.path.read_bytes()
        with patch.object(resume.rust, "HistGradientBoostingRegressor") as model, \
                patch.object(resume, "save") as save:
            with self.assertRaises(ValueError):
                resume.search(self.x if x is None else x, self.y if y is None else y,
                              self.path, stop)
            model.assert_not_called()
            save.assert_not_called()
        self.assertEqual(self.path.read_bytes(), before)

    def test_incomplete_or_ambiguous_packet(self):
        for raw in [self.prefix[:-10], b"{}", b"null", b'{"state":1,"state":2}',
                    self.prefix.replace(b'"sha256": "', b'"sha256": "0', 1)]:
            self.path.write_bytes(raw)
            self.refused()

    def test_invalid_records_even_with_new_checksums(self):
        original = json.loads(self.prefix)["state"]
        for field, value in [
            ("history.0.3", -1.), ("history.0.3", True), ("history.0.3", [1.]),
            ("history.0.0", False), ("history.0.1", 0.), ("history.6.2", 42),
            ("history.3", original["history"][1]), ("history", []),
            ("history", original["history"]*3), ("history", original["history"][:-1]),
            ("metadata.version", True), ("metadata.version", 2.),
            ("metadata.code.native", "0"*64), ("metadata.code.wrappers", "0"*64),
            ("metadata.numpy", "other"), ("metadata.metric", "mae"),
            ("metadata.candidates", original["metadata"]["candidates"][::-1]),
            ("metadata.folds.0.0.0", -1), ("metadata.threads", 2),
            ("rng.has_uint32", bool(original["rng"]["has_uint32"])),
            ("rng.state.state", 1), ("extra", 1),
        ]:
            with self.subTest(field=field, value=value):
                state = copy.deepcopy(original)
                parent = state
                *keys, last = field.split(".")
                for key in keys:
                    parent = parent[int(key) if key.isdigit() else key]
                parent[int(last) if last.isdigit() else last] = value
                resume.save(self.path, state)
                self.refused()

    def test_data_changes_and_rewinds_are_read_only(self):
        x, y = self.x.copy(), self.y.copy()
        x[0, 0] += 1.
        y[-1] += 1.
        self.refused(x=x)
        self.refused(y=y)
        self.refused(x=self.x[::-1], y=self.y[::-1])
        for stop in (0, 16, 41, True, 18.5):
            self.refused(stop=stop)

    def test_lost_writer_before_publication(self):
        child = subprocess.run([sys.executable, "-B", __file__, "--crash", self.path], timeout=90)
        self.assertEqual(child.returncode, 73)
        self.assertEqual(self.path.read_bytes(), self.prefix)
        staged, = self.path.parent.glob("*.tmp")
        self.assertEqual(len(json.loads(staged.read_bytes())["state"]["history"]), 18)
        result = resume.search(self.x, self.y, self.path)
        self.assertEqual((result["fits"], result["skipped"]), (23, 17))
        self.assertEqual(result["state_sha256"], self.control["state_sha256"])

    def test_flush_and_replace_failures_keep_the_old_state(self):
        for function in ("fsync", "replace"):
            with patch.object(resume.os, function, side_effect=OSError("write failed")):
                with self.assertRaisesRegex(OSError, "write failed"):
                    resume.search(self.x, self.y, self.path)
            self.assertEqual(self.path.read_bytes(), self.prefix)
            self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_repeated_resume_and_completed_no_op(self):
        self.path.unlink()
        completed = 0
        for stop in (1, 4, 5, 6, 16, 17, 18, 39, 40):
            result = resume.search(self.x, self.y, self.path, stop)
            self.assertEqual(result["skipped"], completed)
            self.assertEqual(result["fits"], stop-completed)
            completed = stop
        before = self.path.read_bytes()
        result = resume.search(self.x, self.y, self.path)
        self.assertEqual(result["fits"], 0)
        self.assertEqual(result["checkpoint_write_s"], 0.)
        self.assertEqual(result["state_sha256"], self.control["state_sha256"])
        self.assertEqual(self.path.read_bytes(), before)


if __name__ == "__main__":
    with resume.threadpool_limits(limits=1):
        if sys.argv[1:2] == ["--crash"]:
            crash_before_replace(Path(sys.argv[2]))
        else:
            unittest.main()
