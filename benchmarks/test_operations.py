"""Negative controls for the operation recorder, independent of the native build."""
from fractions import Fraction
import unittest
from unittest.mock import patch

import numpy as np

from operations import API, cases, encode_fixture, rejection
from ridge_crossfit import exact_features, exact_line, fixture, responses
import bayes_counts
import linear_margins
import mlp_restart
import ridge_slopes
import search_weights
import sparse_readings
import empty_documents
import epsilon_tube
import support_columns


class OperationControls(unittest.TestCase):
    def test_learned_width_needs_a_feasible_pair_of_side_masses(self):
        name, _, data, _, tol, _ = next(epsilon_tube.nu_cases())
        labels, values = epsilon_tube.responses(API(), data, tol, name)
        outputs = dict(zip(labels, values, strict=True))
        for layout in data["layouts"]:
            self.assertEqual(outputs[f"{layout} · ν 0.5 · Half-width"], 21/32)
            self.assertEqual(outputs[f"{layout} · ν 1 · Half-width"], 0)
            self.assertEqual(outputs[f"{layout} · ν 1 · Mass per side"], 7/8)
            self.assertEqual(outputs[f"{layout} · ν 1 · Cancelled per side"], 1/8)

        x, y, w = (np.asarray(data[k], float) for k in ("x", "y", "weights"))
        model = API()(name, kernel="linear", nu=.5).fit(x, y, sample_weight=w)
        # No changes to the signed coefficients, intercept or predictions.
        # Half the budget cannot fund this fit. Twice the budget forces
        # overlap and zero width, at which the old line is suboptimal.
        for nu, reason in [(.25, "infeasible side mass"), (1, "nonoptimal")]:
            model.nu = nu
            with self.assertRaisesRegex(AssertionError, reason):
                epsilon_tube.trace(API(), model, x, y, w, x, x)

    def test_a_hidden_half_width_cannot_be_guessed_from_saturated_supports(self):
        x = np.zeros((8, 1))
        y = np.arange(8.) ** 2
        model = API()("NuSVR", kernel="linear", nu=.25).fit(x, y)
        # A range of widths is optimal. Two capped supports cannot tell
        # us which width the reference used internally.
        with self.assertRaisesRegex(AssertionError, "no unique"):
            epsilon_tube.trace(API(), model, x, y, np.ones(8), x, x)

    def test_learned_tube_search_separates_validation_and_refit_column_errors(self):
        _, moved, invalid, features, gram = epsilon_tube.nu_cases()
        self.assertIn("all samples", rejection(API(), invalid[0], invalid[2]))
        self.assertIsNone(rejection(API(), invalid[0], dict(invalid[2], weights=[0, .25, .5, 1])))
        self.assertEqual(dict(features[2], kernel="precomputed"), gram[2])
        for name, _, data, _, tol, _ in (moved, features, gram):
            model = epsilon_tube.GRIDS.get(name, name)
            labels, values = epsilon_tube.responses(API(), data, tol, model)
            out = dict(zip(labels, values, strict=True))
            if name == model:
                for pos in data["orders"]:
                    self.assertEqual(out[f"{pos} · Half-width"], 21/32)
                    self.assertEqual(out[f"{pos} · Prediction at 2"], (1 if pos == "first" else 65)/32)
                continue
            for pos in data["orders"]:
                shifted = data["kernel"] == "precomputed" and pos != "last"
                first = shifted and pos == "first"
                self.assertEqual(out[f"{pos} · Selected ν"], 1 if first else .75)
                self.assertEqual(out[f"{pos} · ν 0.75 · Half-width"], 35/64)
                self.assertEqual(out[f"{pos} · ν 0.75 · R²"], (-4441 if first else 15015)/16384)
                self.assertEqual(out[f"{pos} · Refit · Prediction at 2"],
                                 1/8 if first else 3 if shifted else 2)

    def test_a_constant_tube_needs_a_certificate_not_just_agreement(self):
        (_, _, data, _, tol, _), *_ = epsilon_tube.cases()
        labels, values = epsilon_tube.responses(API(), data, tol)
        outputs = dict(zip(labels, values, strict=True))
        for layout in data["layouts"]:
            self.assertEqual(outputs[f"{layout} · ε 0.1 · Supports"], 2)
            self.assertEqual(outputs[f"{layout} · ε 3 · Supports"], 0)
            self.assertEqual(outputs[f"{layout} · ε 3 · Prediction at -1"], 1)
        x, y = np.asarray(data["x"], float), np.asarray(data["y"], float)
        model = API()("SVR", kernel="linear", epsilon=3).fit(x, y)
        # Same zero coefficients, same predictions, but the endpoints
        # no longer fit. A simple round trip would still pass.
        model.epsilon = .1
        with self.assertRaisesRegex(AssertionError, "nonoptimal"):
            epsilon_tube.trace(API(), model, x, y, np.ones(4), x, x)

    def test_the_kernel_lookup_can_change_only_after_refitting(self):
        _, moved, _, features, gram = epsilon_tube.cases()
        from sklearn import svm
        with self.assertRaisesRegex(AssertionError, "support IDs"):
            epsilon_tube.responses(API(svm), moved[2], 0)
        self.assertEqual(dict(features[2], kernel="precomputed"), gram[2])
        for _, _, data, _, tol, _ in (features, gram):
            labels, values = epsilon_tube.responses(API(), data, tol)
            outputs = dict(zip(labels, values, strict=True))
            for pos in data["orders"]:
                first = pos == "first" and data["kernel"] == "precomputed"
                fourth = pos == "fourth" and data["kernel"] == "precomputed"
                scores = [outputs[f"{pos} · ε {eps} · R²"] for eps in data["epsilon"]]
                self.assertEqual(scores, [0, -21/16, -9/64, -1/4] if first else [0, 11/16, 55/64, 3/4])
                self.assertEqual(outputs[f"{pos} · Selected ε"], 2 if first else .25)
                self.assertEqual(outputs[f"{pos} · Refit · Prediction at 2"],
                                 0 if first else 3.25 if fourth else 2.25)

    def test_empty_supports_do_not_waive_the_kernel_width_check(self):
        _, _, (name, _, data, *_), *_ = epsilon_tube.cases()
        self.assertIn("expecting 4 features", rejection(API(), name, data))
        self.assertIsNone(rejection(API(), name, dict(data, query=[[-4, 2, 0, -2]])))
        with patch("epsilon_tube.pickle.loads", side_effect=ValueError("bad checkpoint")):
            with self.assertRaisesRegex(ValueError, "bad checkpoint"):
                rejection(API(), name, data)

    def test_moving_the_zero_changes_the_lookup_but_not_the_dual(self):
        from sklearn import svm

        ordinary, difficult, *_ = support_columns.cases()
        self.assertEqual(support_columns.exact([3, 1, 2, 0], [1] * 4, .5),
                         ([1, 3], [1, 1], Fraction(3, 2)))
        keys, values = support_columns.responses(API(), ordinary[2])
        self.assertEqual(dict(zip(keys, values, strict=True))["CSR · Label at 1.5"], -1)
        keys, values = support_columns.responses(API(), difficult[2])
        outputs = dict(zip(keys, values, strict=True))
        for position in ("first", "last"):
            self.assertEqual([outputs[f"{position} · {name}"] for name in ("Dual 1", "Dual 2", "Offset")],
                             [.5, 1., 5.])
        self.assertEqual(outputs["first · Decision at 2"], 1.)
        self.assertEqual(outputs["last · Decision at 2"], 0.)
        # A reference implementation in place of the port must fail the
        # original-ID check, even with correct coefficients and offset.
        with self.assertRaises(AssertionError):
            support_columns.responses(API(svm), difficult[2])

    def test_grid_order_only_breaks_the_precomputed_tie_with_the_zero_first(self):
        *_, features, gram = support_columns.cases()
        self.assertEqual(dict(features[2], kernel="precomputed"), gram[2])
        for _, _, data, _, _ in (features, gram):
            for first, second in ((.75, .5), (.5, .75)):
                keys, values = support_columns.responses(API(), dict(data, nu=[first, second, .125]))
                outputs = dict(zip(keys, values, strict=True))
                for pos in ("first", "last"):
                    tied = pos == "first" and data["kernel"] == "precomputed"
                    prefix = f"{pos} · "
                    self.assertEqual(outputs[prefix + "Selected ν"], first if tied else .5)
                    self.assertEqual(outputs[prefix + "Best score"], .5 if tied else 1.)

    def test_missing_column_must_be_rejected_by_the_reloaded_predictor(self):
        _, _, (name, _, data, _, _), *_ = support_columns.cases()
        self.assertIn("expecting 4 features", rejection(API(), name, data))
        self.assertIsNone(rejection(API(), name, dict(data, query=[[0, 8, 2, 4]])))
        with self.assertRaisesRegex(ValueError, "square"):
            rejection(API(), name, dict(data, x=data["x"][:-1], weights=data["weights"][:-1]))

    def test_refitted_labels_hide_a_different_penalty(self):
        (_, ordinary), (_, tied), _ = ridge_slopes.cases()
        (train, test), = tied["options"]["cv"]
        for alpha in (1, 2):
            slopes, labels = ridge_slopes.exact(tied, train, test, alpha)
            self.assertEqual(slopes, [Fraction(v, 7 + alpha) for v in (1, 1, -3)])
            self.assertEqual(labels, [3, 97])
            slopes, labels = ridge_slopes.exact(tied, range(7), test, alpha)
            self.assertEqual(slopes, [Fraction(v, 9 + alpha) for v in (3, 1, -5)])
            self.assertEqual(labels, [3, 97])
        # With the +1 label flipped, both accuracies fall to 1/2. The
        # first penalty still wins, including when we change its order.
        ordinary["y"][5] = 41
        ordinary["options"]["alphas"].reverse()
        names, values = ridge_slopes.responses(API(), ordinary, 1e-14)
        result = dict(zip(names, values, strict=True))
        for layout in ordinary["layouts"]:
            self.assertEqual(result[f"{layout} · Selected α"], 2)
            self.assertEqual(result[f"{layout} · Best score"], .5)

    def test_rejecting_a_reading_after_splitting_does_not_count(self):
        _, (_, valid), (_, bad) = ridge_slopes.cases()
        name = "RidgeClassifierCV"
        self.assertIn("NaN", rejection(API(), name, bad))
        self.assertIsNone(rejection(API(), name, dict(bad, x=valid["x"])))

        def late_error(name, **options):
            class Late:
                def fit(self, *args, **kwargs):
                    next(options["cv"])
                    raise ValueError("input contains NaN")
            return Late()

        with self.assertRaisesRegex(AssertionError, "consumed"):
            rejection(late_error, name, bad)

    def test_repeated_coordinates_reach_both_searches_before_any_reduction(self):
        for name, case, data, _, tol, _ in search_weights.cases():
            if case != "difficult":
                continue
            for dtype in data["storage"]:
                matrix = search_weights.fit_call(API(), data, dtype).args[0]
                self.assertEqual((matrix.format, matrix.dtype.name, matrix.nnz), ("coo", dtype, 12))
                self.assertEqual(matrix.data[-2:].tolist(), [150, 150])
            scores, alpha, margins = search_weights.exact(data, wrap=False)
            self.assertEqual(alpha, 1_000_000)
            self.assertEqual(margins, [Fraction(v, 2797) for v in (-81, 27, 135)])
            self.assertEqual(scores[-1], [Fraction(1, 3)] * 2)
            labels, values = search_weights.responses(API(), data, tol)
            result = dict(zip(labels, values, strict=True))
            self.assertEqual(result["uint8 · Selected α"], 10000)
            self.assertEqual(result["float64 · Selected α"], alpha)
            # Keep both coordinates but lower the last sum to 255.
            data["x"][-1][-1] = 105
            self.assertEqual(search_weights.exact(data, wrap=False),
                             search_weights.exact(data, wrap=True))
            _, values = search_weights.responses(API(), data, tol)
            a, b = np.split(np.asarray(values), 2)
            np.testing.assert_array_equal(a, b)

    def test_validation_weight_and_candidate_order_are_separate_interventions(self):
        for name, case, data, _, tol, _ in search_weights.cases():
            if case == "invalid":
                self.assertIn("sample_weight.shape", rejection(API(), name, data))
                self.assertIsNone(rejection(API(), name, dict(data, weights=[1] * 6)))
            if case != "ordinary":
                continue
            labels, values = search_weights.responses(API(), data, tol)
            scores = dict(zip(labels, values, strict=True))
            for key, choice, best in [("sample_weight", 1, 5/7), ("guess__sample_weight", 0, 2/3)]:
                self.assertEqual(scores[f"{key} · Selected constant"], choice)
                self.assertEqual(scores[f"{key} · Best score"], best)
                self.assertEqual(scores[f"{key} · Prior 1"], 5/7)
            if name == "RandomizedSearchCV":
                data["options"]["random_state"] = 0
                with self.assertRaisesRegex(ValueError, "draw order"):
                    search_weights.responses(API(), data, tol)

    def test_zero_weight_rejection_disappears_with_positive_mass(self):
        for name, case, data, _ in linear_margins.cases():
            if case == "invalid":
                self.assertIn("non-zero", rejection(API(), name, data))
                self.assertIsNone(rejection(API(), name, dict(data, weights=[1, 1])))

    def test_hinge_boundary_needs_enough_mass_in_each_group(self):
        data = linear_margins.fixture()
        linear_margins.certify(data)
        # Keep both classes and all six groups present, but remove the
        # leverage of the correctly labelled sky/medium examples.
        for i, (x, y) in enumerate(zip(data["x"], data["y"], strict=True)):
            if x == ["sky", "medium"] and y == "sky":
                data["weights"][i] = 0.
        with self.assertRaisesRegex(ValueError, "insufficient hinge mass"):
            linear_margins.certify(data)

    def test_only_the_second_batch_can_satisfy_an_mlp_rejection(self):
        for name, case, data, _, _ in mlp_restart.cases():
            if case != "invalid":
                continue
            classifier = name == "MLPClassifier"
            message = rejection(API(), name, data)
            self.assertIn("not in `self.classes_`" if classifier else "expecting 1 features", message)
            with self.assertRaises(ValueError):
                rejection(API(), name, dict(data, y=[7]))
            with patch("mlp_restart.pickle.loads", side_effect=ValueError("bad checkpoint")):
                with self.assertRaisesRegex(ValueError, "bad checkpoint"):
                    rejection(API(), name, data)
            fixed = dict(data, update=dict(x=[[0], [2]], y=data["y"]))
            self.assertIsNone(rejection(API(), name, fixed))

    def test_the_two_mlp_updates_start_from_the_same_saved_fit(self):
        for name, case, data, _, _ in mlp_restart.cases():
            if case != "ordinary":
                continue
            def observations(order):
                labels, values = mlp_restart.responses(API(), dict(data, calls=order), 1e-12)
                return dict(zip(labels, values, strict=True))

            result = observations(data["calls"])
            self.assertEqual(result, observations(data["calls"][::-1]))
            self.assertEqual(result["partial_fit · Last loss"], result["fit · Last loss"])
            self.assertEqual(result["partial_fit · Samples"], result["fit · Samples"])
            if name == "MLPClassifier":
                self.assertEqual(result["partial_fit · query 1 · Label"], 7)
                self.assertEqual(result["fit · query 1 · Label"], 41)
            else:
                self.assertEqual(result["partial_fit · Last loss"], 0)
                self.assertEqual(result["fit · Prediction"], 2)
                self.assertGreater(result["partial_fit · Prediction"], 2)

    def test_a_later_batch_does_not_rewrite_the_recorded_fit(self):
        for name, case, data, _, _ in bayes_counts.cases():
            if case != "difficult" or "update" not in data:
                continue
            names, parts = bayes_counts.responses(API(), data, 1e-14)
            values = dict(zip(names, np.concatenate([np.ravel(p) for p in parts]), strict=True))
            if name == "CategoricalNB":
                for stage, mass, width, p in [("2 rows", 1., 2, 10/19), ("3 rows", 1., 4, 14/29),
                                               ("Update", 1.5, 1, 35/57)]:
                    self.assertEqual(values[f"{stage} · Mass 7"], mass)
                    self.assertEqual(values[f"{stage} · Batch width 1"], width)
                    self.assertAlmostEqual(values[f"{stage} · query 1 · P(7)"], p)
            else:
                self.assertEqual(values["Fit · Mass 99"], 0)
                self.assertEqual(values["Fit · Count 99 · word 1"], 0)
                self.assertEqual(values["Update · Mass 99"], .5)
                self.assertEqual(values["Update · Count 99 · word 1"],
                                 .5 if name == "BernoulliNB" else 1.5)

    def test_only_the_zero_mass_update_is_rejected(self):
        for name, case, data, _, _ in bayes_counts.cases():
            if case == "invalid":
                self.assertIn("non-zero", rejection(API(), name, data))
                with self.assertRaises(ValueError):
                    rejection(API(), name, dict(data, weights=[0] * len(data["x"])))
                fixed = dict(data, update=dict(data["update"], weights=[0, 1]))
                self.assertIsNone(rejection(API(), name, fixed))

    def test_centroid_rejection_requires_a_fitted_two_column_model(self):
        bad = next(row[-1] for row in cases() if row[0] == "NearestCentroid")
        self.assertIn("expecting 2 features", rejection(API(), "NearestCentroid", bad))
        with self.assertRaises(ValueError):
            rejection(API(), "NearestCentroid", dict(bad, y=[7] * len(bad["x"])))
        self.assertIsNone(rejection(API(), "NearestCentroid", dict(bad, query=[[0, 0]])))

    def test_an_empty_document_is_a_row_even_when_it_adds_no_tokens(self):
        data = empty_documents.fixture()
        x, q = map(empty_documents.counts, (data["x"], data["query"]))
        before, after = [empty_documents.solve(x[:n], data["y"][:n], q) for n in data["train_sizes"]]
        self.assertEqual(before[1][1], [0, 2])
        self.assertEqual(after[1][1], [0, 1])
        self.assertEqual(before[2], [7, 99, 7, 7])
        self.assertEqual(after[2], [99, 99, 7, 99])
        self.assertEqual(before[0], after[0])

    def test_only_the_query_between_the_two_midpoints_changes_class(self):
        data = empty_documents.boundary()
        exact, divided = [empty_documents.solve(data["x"], data["y"], data["query"], divide_first=b)
                          for b in (False, True)]
        self.assertEqual(exact[1][1], [Fraction(1, 3)])
        self.assertEqual(divided[1][1], [Fraction(5, 16)])
        self.assertEqual(exact[2], [7, 7, 7, 99])
        self.assertEqual(divided[2], [7, 7, 99, 99])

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

    def test_a_gap_in_a_new_column_is_not_a_fit_error(self):
        bad = next(row[-1] for row in cases() if row[0] == "MissingIndicator")
        self.assertIn("features [0]", rejection(API(), "MissingIndicator", bad))
        self.assertIsNone(rejection(API(), "MissingIndicator", sparse_readings.fixture()))
        relaxed = dict(bad, options={"error_on_new": False})
        self.assertIsNone(rejection(API(), "MissingIndicator", relaxed))

    def test_equal_dense_queries_can_have_different_sparse_evidence(self):
        data = sparse_readings.pipeline_fixture()
        implicit = dict(data, stored_query_zeros=[])
        _, original = sparse_readings.matrices(data)
        _, collapsed = sparse_readings.matrices(implicit)
        np.testing.assert_array_equal(original.toarray(), collapsed.toarray())
        self.assertNotEqual(encode_fixture(data)[1], encode_fixture(implicit)[1])
        self.assertEqual(original.nnz, collapsed.nnz + 1)
        with self.assertRaises(ValueError):
            sparse_readings.matrices(dict(data, stored_query_zeros=[[2, 3]]))

    def test_the_flag_changes_the_decision_even_though_the_fill_is_zero(self):
        data = sparse_readings.pipeline_fixture()
        without, with_flags = [sparse_readings.exact(data, v) for v in (False, True)]
        self.assertEqual(without, [Fraction(-197689928, 3998069879)] * 3)
        self.assertEqual(with_flags[0], with_flags[1])
        self.assertGreater(with_flags[1], 0)
        self.assertLess(with_flags[2], 0)
        # Replacing NaN with a stored zero should erase just this difference.
        data["query"][2][3] = 0
        data["stored_query_zeros"].append([2, 3])
        self.assertEqual(sparse_readings.exact(data, True), [with_flags[0]] * 3)
        names, values = sparse_readings.pipeline(API(), data, 1e-12)
        self.assertEqual(dict(zip(names, values))["Flags on · query 3 · Label"], 99)


if __name__ == "__main__":
    unittest.main()
