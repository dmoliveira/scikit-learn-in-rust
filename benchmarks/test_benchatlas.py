"""Controls for local split, transport, scoring and reporting. No datasets needed."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from atlas.case import Case, check_ridge, quality, raw, score
from atlas.prepared import calendar, load
from atlas.worker import online, pack, unpack
import benchatlas_report as report


def trial(elapsed, build):
    phase = dict(median_ms=elapsed, trials_ms=[elapsed], peak_mib=8.,
                 baseline_mib=5., extra_mib=3.)
    return dict(fit=phase, predict=phase, extension_sha256=build)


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

    def test_rare_beat_decisions_use_training_counts_and_preserve_probabilities(self):
        # The holdout is balanced, but class 5 was nine times rarer in training.
        y = np.array([5] + [1] * 9)
        case = Case("ecg", "extra", "macro_f1", None, y, None, np.array([1, 5]), {})
        probabilities = np.array([[.9, .1], [.7, .3]])
        result = quality(case, probabilities)
        self.assertEqual(result["recall"], [1., 0.])
        self.assertEqual(result["adjusted_recall"], [1., 1.])
        self.assertAlmostEqual(result["score"], 1 / 3)
        self.assertEqual(result["adjusted_macro_f1"], 1.)
        self.assertAlmostEqual(result["log_loss"], -np.log([.9, .3]).mean())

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

    def test_archive_receipt_rejects_same_length_replacement(self):
        directory = self.root / "data/raw/example/r1"
        directory.mkdir(parents=True)
        archive = directory / "demo.csv"
        archive.write_bytes(b"x,y\n")
        metadata = dict(id="example", revision="r1", files=[
            dict(path="data/raw/example/r1/demo.csv", bytes=4, sha256=sha256(b"x,y\n").hexdigest())])
        (directory / "receipt.json").write_text(json.dumps(metadata))
        self.assertEqual(raw(self.root, "example")[0], archive)
        archive.write_bytes(b"y,x\n")
        with self.assertRaisesRegex(ValueError, "differs"):
            raw(self.root, "example")

    def test_sparse_text_wire_preserves_empty_rows_and_keeps_labels_private(self):
        x = csr_matrix([[0., 0., 1.], [0., 0., 0.], [2., 0., 3.]])
        case = Case("test", "cluster", "ari", x, None, x[:1], np.array([7]), {})
        payload, sizes = pack(case)
        case.truth[0] = 99
        self.assertEqual(pack(case)[0], payload)
        config = dict(shape=(3, 3, 1), nnz=sizes, targets=None)
        train, y, test = unpack(BytesIO(payload), config)
        np.testing.assert_array_equal(train.toarray(), x.toarray())
        self.assertIsNone(y)
        np.testing.assert_array_equal(test.toarray(), x[:1].toarray())
        with self.assertRaisesRegex(ValueError, "truncated"):
            unpack(BytesIO(payload[:-1]), config)

    def test_prequential_predictions_see_only_previous_labels_and_restart(self):
        class LastLabel:
            def partial_fit(self, x, y, classes=None):
                self.last = y[-1]
                return self

            def predict(self, x):
                return [self.last]

        x = np.zeros((6, 1))
        y = np.array([0, 1, 0, 1, 0, 1])
        fit, predict, output = online(LastLabel, x[:2], y, x[2:], 2)
        np.testing.assert_array_equal(output, y[1:-1])
        self.assertEqual(len(fit["trials_ms"]), 2)
        self.assertEqual(len(predict["trials_ms"]), 2)

    def test_earlier_censoring_and_tied_deaths_are_not_ordered_events(self):
        from atlas.tabular import comparable
        a, b = comparable(np.array([1, 2, 2, 3]), np.array([False, True, True, False]))
        self.assertEqual(list(zip(a, b)), [(1, 3), (2, 3)])

    def test_online_features_exclude_current_label_and_future_quotes(self):
        from atlas.tabular import price_history
        price = np.array([0., 0., 1., 5., 3.])
        labels = np.array([0, 1, 0, 1, 0])
        x = price_history(price, labels)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x[1:, 0], labels[:-1])
        labels[2:] = 1 - labels[2:]
        price[3:] = 42.
        np.testing.assert_array_equal(price_history(price, labels)[:3], x[:3])

    def test_ridge_gate_rejects_a_shared_error_even_if_scores_match(self):
        # Identical features. With alpha=2 the two slopes per response are
        # both one third of the difference between the high row and the mean.
        x = np.array([[-1., -1.], [1., 1.]])
        case = Case("example", "ridge", "load_rmse", x, np.array([[0., 1.], [6., 13.]]),
                    x[1:], np.array([[5., 11.]]), {})
        predicted = {e: case.truth.copy() for e in report.ENGINES}
        predicted["baseline"] += .01
        errors = check_ridge(case, 2., predicted)
        self.assertAlmostEqual(errors["baseline"], .01)
        self.assertLess(errors["rust"], 1e-10)
        for e in ("rust", "sklearn"):
            predicted[e] = predicted["baseline"].copy()
        with self.assertRaisesRegex(ValueError, "augmented Ridge"):
            check_ridge(case, 2., predicted)

    def test_ridge_report_requires_the_reference_even_when_predictions_agree(self):
        host = dict(check_ridge=True)
        row = dict(estimator="Ridge", target_shape=[8, 2], nnz=[],
                   quality={e: dict(score=1., sha256="same") for e in report.ENGINES})
        with self.assertRaisesRegex(ValueError, "independent Ridge"):
            report.validate_quality(row, host, "test")
        row["ridge_errors"] = dict(baseline=.01, rust=1e-12, sklearn=1e-13)
        row["quality"]["baseline"]["sha256"] = "old"
        report.validate_quality(row, host, "test")
        row["nnz"] = [24, 4]
        with self.assertRaisesRegex(ValueError, "unexpected Ridge"):
            report.validate_quality(row, host, "test")

    def test_schematic_hierarchy_reconciles_items_and_stores(self):
        import pandas as pd
        from atlas.commerce import hierarchy
        index = pd.DataFrame(dict(item_id=[1, 1, 2, 2], store_id=[1, 2, 1, 2],
                                  dept_id=1, cat_id=1, state_id=1))
        roll = hierarchy(index)
        totals = roll @ np.array([2., 3., 5., 7.])
        self.assertEqual(totals[0], 17)
        self.assertEqual(totals.sum(), 12 * 17)
        np.testing.assert_array_equal(totals[-4:], [2., 3., 5., 7.])

    def test_forest_budgets_stay_separate_and_must_use_identical_rows(self):
        row = dict(name="test", tag="seed42", model="isolation", estimator="IsolationForest",
                   metric="anomaly_ap", options=dict(n_estimators=64), shape=[50, 6, 10],
                   sha256="train", truth_sha256="holdout",
                   quality={e: dict(sha256="same", score=.5) for e in report.ENGINES},
                   trials=[dict(sklearn=trial(1., None), rust=trial(2., "new"), baseline=trial(6., "old"))])
        first = '{"rounds": 1, "repeats": 1}\n' + json.dumps(row) + "\n"
        row["options"]["n_estimators"] = 256
        self.report.write_text(first + json.dumps(row))
        _, rows = report.load([self.report])
        summary = list(report.summary(rows))
        self.assertIn("64 trees", summary[-2])
        self.assertIn("256 trees", summary[-1])
        row["truth_sha256"] = "other"
        self.report.write_text(first + json.dumps(row))
        with self.assertRaisesRegex(ValueError, "unmatched forest"):
            report.load([self.report])

    def test_table_uses_old_over_new_and_rejects_mixed_binaries(self):
        row = dict(name="test", tag="", model="ridge", estimator="Ridge", metric="rmse",
                   quality={e: dict(sha256="same", score=2.) for e in report.ENGINES},
                   trials=[dict(sklearn=trial(1., None), rust=trial(2., "new"), baseline=trial(6., "old"))])
        self.assertIn("6.000 / 2.000 / 1.000", list(report.summary([row]))[-1])
        self.assertIn("3.00×", list(report.summary([row]))[-1])
        first = json.dumps(row)
        row["name"] = "second"
        row["trials"][0]["rust"]["extension_sha256"] = "other"
        self.report.write_text('{"rounds": 1, "repeats": 1}\n' + first + "\n" + json.dumps(row))
        with self.assertRaisesRegex(ValueError, "mixed rust builds"):
            report.load([self.report])
        row["trials"][0]["rust"]["fit"]["median_ms"] = .001
        with self.assertRaisesRegex(ValueError, "timing"):
            report.validate_trial(row["trials"][0], 1)


if __name__ == "__main__":
    unittest.main()
