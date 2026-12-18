"""Controls for the offline loader. No BenchAtlas checkout is needed."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchatlas import calendar, load, score


class AtlasControls(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data/prepared/housing/demo"
        self.data.mkdir(parents=True)
        schema = [dict(name="rooms", kind="float", missing=2),
                  dict(name="target", kind="float", missing=0),
                  dict(name="ocean", kind="category", missing=0)]
        (self.data / "schema.json").write_text(json.dumps(schema))
        self.report = self.root / "docs/datasets/housing/stats.json"
        self.report.parent.mkdir(parents=True)
        self.profile = dict(revision="demo", split="fixed", test_rows_matching_training=0)
        for part, ids, rows in [("train", "0\n1\n2\n", "2,10,A\n6,20,B\n,30,A\n"),
                                ("test", "3\n4\n", ",40,C\n100,50,B\n")]:
            info = dict(target=dict(rows=len(ids.splitlines())))
            for ext, data in [("csv", "rooms,target,ocean\n" + rows), ("ids", ids)]:
                (self.data / f"{part}.{ext}").write_bytes(data.encode())
                info[ext + "_sha256"] = sha256(data.encode()).hexdigest()
            self.profile[part] = info
        self.report.write_text(json.dumps(dict(rust_profile=self.profile)))

    def test_training_median_and_categories_exclude_test_and_response(self):
        x, y, q, truth, _ = load(self.root, "housing")
        np.testing.assert_array_equal(x, [[2, 1, 0], [6, 0, 1], [4, 1, 0]])
        np.testing.assert_array_equal(q, [[4, 0, 0], [100, 0, 1]])
        np.testing.assert_array_equal(y, [10, 20, 30])
        np.testing.assert_array_equal(truth, [40, 50])

    def test_overlapping_ids_rejected_even_with_matching_hash(self):
        (self.data / "test.ids").write_bytes(b"2\n4\n")
        with self.assertRaisesRegex(ValueError, "differs"):
            load(self.root, "housing")
        self.profile["test"]["ids_sha256"] = sha256(b"2\n4\n").hexdigest()
        self.report.write_text(json.dumps(dict(rust_profile=self.profile)))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            load(self.root, "housing")

    def test_rank_positive_probability_and_decode_nonzero_labels(self):
        probabilities = np.array([[.9, .1], [.1, .9]])
        for metric in ("average_precision", "roc_auc"):
            self.assertEqual(score(metric, [1, 0], [0, 1], probabilities), 1.)
        self.assertEqual(score("macro_f1", [2, 1], [1, 2], probabilities), 1.)
        self.assertEqual(score("accuracy", [7, 4], [4, 4], probabilities), .5)

    def test_no_participant_may_supply_windows_to_both_splits(self):
        self.data.parent.rename(self.data.parent.with_name("har"))
        self.report.parent.rename(self.report.parent.with_name("har"))
        for part, groups in [("train", b"1\n1\n2\n"), ("test", b"2\n3\n")]:
            (self.root / f"data/prepared/har/demo/{part}.groups").write_bytes(groups)
            self.profile[part]["groups_sha256"] = sha256(groups).hexdigest()
        (self.root / "docs/datasets/har/stats.json").write_text(json.dumps(dict(rust_profile=self.profile)))
        with self.assertRaisesRegex(ValueError, "overlapping groups"):
            load(self.root, "har")

    def test_calendar_separates_the_same_hour_on_work_and_rest_days(self):
        hours = np.zeros((48, 7))
        hours[:, 3] = np.arange(48) % 24
        hours[24:, 6] = 1
        self.assertEqual(len(np.unique(calendar(hours), axis=0)), 48)
