"""Negative controls for the operation recorder, independent of the native build."""
from fractions import Fraction
import unittest

from operations import API, cases, rejection
from ridge_crossfit import exact_features, exact_line, fixture, responses


class OperationControls(unittest.TestCase):
    def test_transform_rejection_requires_a_successful_fit(self):
        bad = next(row[-1] for row in cases() if row[0] == "SimpleImputer")
        self.assertIn("features", rejection(API(), "SimpleImputer", bad))
        broken = dict(bad, x=[[1., 2.], [3., float("inf")]])
        with self.assertRaises(ValueError):
            rejection(API(), "SimpleImputer", broken)
        # Fix the bad query only. A fit and a transform must now both succeed.
        self.assertIsNone(rejection(API(), "SimpleImputer", dict(bad, query=[[1., None]])))

    def test_a_constructor_or_later_prediction_cannot_satisfy_a_fit_check(self):
        bad = next(row[-1] for row in cases() if row[0] == "RidgeClassifier")

        def unsupported(*args, **kwargs):
            raise ValueError("unavailable constructor")

        with self.assertRaisesRegex(ValueError, "constructor"):
            rejection(unsupported, "RidgeClassifier", bad)
        corrected = dict(bad, weights=[1] * len(bad["x"]), query=[[1.]])
        self.assertIsNone(rejection(API(), "RidgeClassifier", corrected))

    def test_leakage_moves_the_line_even_with_exact_arithmetic(self):
        case = fixture()
        cross, full, query = exact_features(case)
        self.assertEqual(exact_line(cross, case["y"], query, 1),
                         [-1, 0, 0, -1, 0, Fraction(-1, 3)])
        self.assertEqual(exact_line(full, case["y"], query, 1)[:2],
                         [Fraction(8, 7), Fraction(-5, 7)])
        # A changed fold assignment must not inherit the same evidence.
        case["folds"] = [0, 1, 0, 2, 1, 2]
        with self.assertRaises(AssertionError):
            responses(API(), case, 1e-12)


if __name__ == "__main__":
    unittest.main()
