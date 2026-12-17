"""Negative controls for the checks that admit timings to a workload curve."""
import random
import unittest

import numpy as np

from workload_curve import (NORMAL_COUNT, check_linear, check_neighbors, engine_orders,
                            match_normal_tail, oracle, prepare, ratio_interval)


class WorkloadControls(unittest.TestCase):
    def test_forest_replay_requires_the_recorded_bytes_even_when_shapes_match(self):
        from hashlib import sha256
        from forest_gap import housing
        raw = np.arange(108_000, dtype="<f8")
        report = dict(split_sha256=sha256(raw).hexdigest())
        x, y, q, truth = housing(raw.tobytes(), report)
        self.assertEqual((x[-1, -1], y[0], q[0, 0], truth[0]), (79999, 80000, 90000, 106000))
        raw[90000] = np.nextafter(raw[90000], np.inf)
        with self.assertRaisesRegex(ValueError, "recorded split"):
            housing(raw.tobytes(), report)
        with self.assertRaisesRegex(ValueError, "length"):
            housing(raw[:-1].tobytes())
        raw[0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            housing(raw.tobytes())

    def test_linux_query_tail_reproduces_the_failed_buffer_before_correction(self):
        draws = np.random.default_rng(42).standard_normal(NORMAL_COUNT)
        match_normal_tail(draws)  # start at the archived values on either host
        n, p, batch = 8192, 12, 4096
        x = draws[:n*p].reshape(n, p)
        q = draws[n*p:(n+batch)*p].reshape(batch, p)
        y = 1.3 * x[:, 0] - x[:, 1] + .5 + draws[(n+batch)*p:(n+batch)*p+n]
        job = "regular", "ridge", x, y, q, None
        offset = n*p + 15678
        draws[offset] = float.fromhex("-0x1.e804779c422abp+1")
        self.assertEqual(prepare(*job)[0]["sha256"],
                         "ae61696ca1d06b61527eda8495d38892c403bcb685740d463e4d62d05d1692c8")
        report = match_normal_tail(draws)
        self.assertEqual([r["offset"] for r in report["corrections"]], [offset])
        self.assertEqual(prepare(*job)[0]["sha256"],
                         "964a20f1d992f8a6ad42a47ce32b9bdada11dcf066d8ae805c549badf941617c")
        draws[offset] = float.fromhex("-0x1.e804779c422acp+1")
        with self.assertRaisesRegex(ValueError, "more than one"):
            match_normal_tail(draws)
        draws[offset] = float.fromhex("-0x1.e804779c422aap+1")
        draws[0] = np.nextafter(draws[0], 0.)
        with self.assertRaisesRegex(ValueError, "outside"):
            match_normal_tail(draws)

    def test_a_correct_solve_cannot_certify_a_wrong_query_order(self):
        # Unit penalty: sum(x*y) / (sum(x*x) + 1) = 2.
        x = np.array([[-1.], [1.]])
        query = np.array([[2.], [3.]])
        model = dict(coef=[2.], intercept=1., predictions=[5., 7.])
        args = x, np.array([-2., 4.]), query, "ridge"
        check_linear(model.copy(), *args)
        with self.assertRaises(AssertionError):
            check_linear(dict(model, predictions=[7., 5.]), *args)
        with self.assertRaises(ValueError):
            check_linear(dict(model, predictions=[float("nan"), 7.]), *args)

    def test_coincident_rows_do_not_make_fractional_ids_valid(self):
        x = np.zeros((5, 1))
        q = x[:1]
        args = x, np.zeros(5, dtype=int), q, np.array([0]), oracle(x, q), True
        graph = [[[i, 0.] for i in range(5)]]
        check_neighbors(dict(graph=graph, predictions=[0]), *args)
        graph[0][1][0] = 1.5
        with self.assertRaisesRegex(ValueError, "neighbor IDs"):
            check_neighbors(dict(graph=graph, predictions=[0]), *args)

    def test_reversals_balance_every_engine_pair_and_stay_together(self):
        engines = ["native", "binding", "sklearn"]
        orders = list(engine_orders(engines, 10, random.Random(42), True))
        for a in engines:
            for b in engines:
                if a != b:
                    self.assertEqual(sum(row.index(a) < row.index(b) for row in orders), 5)
        with self.assertRaises(ValueError):
            list(engine_orders(engines, 9, random.Random(42), True))
        # If position alone changes the ratio, resampling individual rounds
        # creates variable medians while every complete pair has median 1.
        self.assertEqual(ratio_interval([.5, 1.5] * 5, True), [1., 1.])
        self.assertEqual(ratio_interval([.5, 1.5] * 5, False), [.5, 1.5])


if __name__ == "__main__":
    unittest.main()
