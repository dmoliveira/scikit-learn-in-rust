"""Compare calibrated probabilities with the same base models and held-out rows."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV as Reference
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils import get_tags

import sklearn_rust as rust


def test_sigmoid_on_identical_logistic_folds():
    x = np.array([-3., -2., -1., 1., 2., 3.] * 2)[:, None]
    y = np.array((["no"] * 3 + ["yes"] * 3) * 2)
    q = np.array([[-2.5], [0.], [2.5]])
    model = rust.CalibratedClassifierCV(LogisticRegression(), cv=2).fit(x, y)
    ref = Reference(LogisticRegression(), cv=2).fit(x, y)
    assert_array_equal(model.classes_, ref.classes_)
    assert_allclose(model.predict_proba(q), ref.predict_proba(q), rtol=0, atol=1e-6)
    assert_array_equal(model.predict(q), ref.predict(q))


@pytest.mark.parametrize("ensemble", [True, False])
@pytest.mark.parametrize("base", [LogisticRegression(), KNeighborsClassifier(5), RidgeClassifier()])
@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrated_multiclass_columns_and_normalization(base, method, ensemble):
    rng = np.random.default_rng(220)
    x = rng.normal(size=(153, 3))
    y = np.array(["pear", "apple", "lime"])[(x + rng.normal(size=x.shape)).argmax(axis=1)]
    q = rng.normal(size=(37, 3))
    model = rust.CalibratedClassifierCV(base, cv=3, method=method, ensemble=ensemble).fit(x, y)
    ref = Reference(base, cv=3, method=method, ensemble=ensemble).fit(x, y)
    assert not hasattr(base, "classes_")
    assert len(model.calibrated_classifiers_) == (3 if ensemble else 1)
    assert_array_equal(model.classes_, ref.classes_)
    p = model.predict_proba(q)
    assert_allclose(p.sum(axis=1), 1., rtol=0, atol=1e-14)
    # Different optimizers: the pin stops at a 1e-6 gradient, Rust at 1e-10.
    # Compare probabilities to the native reference test's absolute tolerance.
    assert_allclose(p, ref.predict_proba(q), rtol=0, atol=1e-6 if method == "sigmoid" else 1e-12)
    assert_array_equal(model.predict(q), ref.predict(q))


class _Margins(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def decision_function(self, X):
        return X


def test_normalize_each_curve_set_before_averaging_even_if_one_has_no_mass():
    # The first holdout interpolates from 0 to 1, the second from 1 to 2.
    x = np.vstack([np.eye(3), np.eye(3) + 1.])
    y = [7, 13, 90] * 2
    model = rust.CalibratedClassifierCV(_Margins(), method="isotonic", cv=2).fit(x, y)
    q = np.array([[0., 0., 0.], [0., 0., np.nextafter(0., 1.)],
                  [1.5, 1.5, 0.], [.5, 1.25, 1.75]])
    # Even the smallest positive score gets the entire first fold's mass.
    # Only the second fold contributes uniformly to that row.
    assert_allclose(model.predict_proba(q), [
        [1/3, 1/3, 1/3], [1/6, 1/6, 2/3], [.5, .5, 0.], [1/10, 13/40, 23/40],
    ], rtol=0, atol=2e-16)
    assert_array_equal(model.predict(q), [7, 90, 7, 90])


class _ReportedProbability(ClassifierMixin, BaseEstimator):
    def __init__(self, reverse=False):
        self.reverse = reverse

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        if self.reverse:
            self.classes_ = self.classes_[::-1]
        return self

    def predict_proba(self, X):
        p = np.column_stack([1. - X[:, 0], X[:, 0]])
        return p[:, ::-1] if self.reverse else p

    def decision_function(self, X):
        raise AssertionError("1.10 prefers predict_proba when both responses exist")


def test_older_calibration_keeps_the_fitted_response_even_if_a_method_appears():
    x = np.array([0., 1.] * 4)[:, None]
    y = np.array([11, 37] * 4)
    model = rust.CalibratedClassifierCV(_Margins(), method="isotonic", cv=2).fit(x, y)
    # Older folds stored the response type in the native curve alone.
    # A new probability method would invert every prediction if preferred.
    del model.ensemble, model._response_inputs
    for fitted, _ in model.calibrated_classifiers_:
        fitted.predict_proba = lambda X: np.column_stack([X[:, 0], 1. - X[:, 0]])
    saved = copy(model.set_params(estimator=_ReportedProbability(True)))
    assert_array_equal(saved.predict(x), y)
    assert saved.get_params()["ensemble"] is True
    with pytest.raises(ValueError, match="at least two classes"):
        saved.fit(x, np.zeros(len(y)))
    assert_array_equal(saved.predict(x), y)
    assert_array_equal(saved.fit(x, y).predict(x), y)
    # On refit the new classifier uses probabilities in reverse class order.
    del saved._response_inputs
    assert_array_equal(copy(saved).predict(x), y)


def test_older_pairwise_calibration_keeps_its_training_columns():
    x = np.arange(8.)
    distances = abs(x[:, None] - x)
    model = rust.CalibratedClassifierCV(KNeighborsClassifier(1, metric="precomputed"), cv=2)
    model.fit(distances, [11, 11, 37, 37] * 2)
    before = model.predict_proba(distances)
    del model.ensemble  # Fold column orders were saved before pooling was supported.
    saved = copy(model.set_params(cv=3))
    assert saved.get_params()["ensemble"] is True
    assert_array_equal(saved.predict_proba(distances), before)


def test_older_unfitted_calibration_still_averages_frozen_classifiers(restore):
    x = np.arange(8.)[:, None]
    y = np.array([11, 37] * 4)
    base = rust.FrozenEstimator(_Margins().fit(x, y))
    model = rust.CalibratedClassifierCV(base, cv=2)
    del model.ensemble
    saved = restore(model)
    assert not hasattr(saved, "calibrated_classifiers_")
    assert len(saved.fit(x, y).calibrated_classifiers_) == 2


@pytest.mark.parametrize("reverse", [False, True])
def test_platt_targets_use_only_held_out_counts_and_probability_log_odds(reverse):
    # Two examples per class on the holdout give Platt targets 1/4 and 3/4.
    # Those equal the reported probabilities, so the correct map is the
    # identity even between the two knots. Training counts would change it.
    x = np.array([.9, .1, .25, .75, .25, .75])[:, None]
    y = np.array([11, 37] * 3)
    cv = [([0, 1], [2, 3, 4, 5])]
    q = np.array([[.1], [.35], [.6], [.9]])
    model = rust.CalibratedClassifierCV(_ReportedProbability(reverse), cv=cv).fit(x, y)
    assert_allclose(model.predict_proba(q)[:, 1], q[:, 0], rtol=0, atol=1e-8)
    assert_array_equal(model.predict(q), [11, 11, 37, 37])


def test_invalid_calibration_folds_leave_the_previous_model_usable():
    x = np.arange(8.)[:, None]
    y = np.array(["a", "b"] * 4)
    base = rust.LogisticRegression().fit(x, y[::-1])
    original = base.predict_proba(x)
    model = rust.CalibratedClassifierCV(base, cv=2).fit(x, y)
    before = model.predict_proba(x)
    for cv, message in [
        ([], "at least one"),
        ([([0, 2, 4, 6], [1, 3])], "every class"),
        ([([0, 1, 2, 3], [3, 4])], "disjoint"),
    ]:
        with pytest.raises(ValueError, match=message):
            model.set_params(cv=cv).fit(x, y)
        assert_array_equal(model.predict_proba(x), before)
    assert_array_equal(base.predict_proba(x), original)


@pytest.mark.parametrize("last", [
    ([0, 2], [1, 3]), ([2, 1], [0, 1]), ([1, 1, 2], [3, 0]), ([1, 2], [0, 0]),
])
def test_calibration_checks_the_last_fold_before_the_first_fit(last):
    calls = []

    class Recording(_Margins):
        def fit(self, X, y):
            calls.append(len(X))
            return super().fit(X, y)

    plan = [([0, 3], [2, 1]), last]
    with pytest.raises(ValueError):
        rust.CalibratedClassifierCV(Recording(), cv=plan).fit(np.arange(4.)[:, None], [4, 20] * 2)
    assert calls == []


def test_calibration_splitter_cannot_change_the_plan_or_training_data():
    class Splitter:
        def split(self, X, y):
            model.set_params(estimator=None, method="sigmoid")
            X[:] = 0.
            y[:] = 4
            yield [0, 3], [2, 1]
            yield [1, 2], [3, 0]

    x = np.arange(4.)[:, None]
    y = np.array([4, 20] * 2)
    model = rust.CalibratedClassifierCV(_Margins(), cv=Splitter(), method="isotonic")
    model.fit(x, y)
    assert_array_equal(x[:, 0], np.arange(4.))
    assert_array_equal(y, [4, 20] * 2)
    assert_allclose(model.predict_proba(x)[:, 1], [.25, 5/12, 7/12, .75])


def test_calibration_ensemble_preserves_query_rows_across_in_place_responses():
    class InPlace(_Margins):
        def decision_function(self, X):
            saved = X.copy()
            X.fill(0.)
            return saved

    x = np.arange(6.)[:, None]
    y = [4, 20] * 3
    model = rust.CalibratedClassifierCV(InPlace(), cv=3, method="isotonic").fit(x, y)
    expected = rust.CalibratedClassifierCV(_Margins(), cv=3, method="isotonic").fit(x, y)
    query = x.copy()
    assert_array_equal(model.predict_proba(query), expected.predict_proba(x))
    assert_array_equal(query, x)


@pytest.mark.parametrize("method", ["isotonic", "sigmoid"])
@pytest.mark.parametrize("ensemble", [True, False])
def test_calibration_pairwise_replays_each_training_column_order(method, ensemble):
    x = np.random.default_rng(385).normal(size=18)
    y = np.array([4, 20, 20, 4, 4, 20] * 3)
    query = np.array([-.72, .12, .5, 2.])
    rows = np.arange(len(x))
    cv = [(rows[rows % 3 != f][::-1], rows[rows % 3 == f][::-1]) for f in range(3)]
    base = KNeighborsClassifier(3, metric="precomputed")
    model = rust.CalibratedClassifierCV(base, method=method, cv=cv, ensemble=ensemble)
    distances = abs(x[:, None] - x)
    actual = model.fit(distances, y)
    assert get_tags(actual).input_tags.pairwise
    expected = Reference(KNeighborsClassifier(3), cv=cv, method=method, ensemble=ensemble).fit(x[:, None], y)
    q = abs(query[:, None] - x)
    assert_allclose(actual.predict_proba(q), expected.predict_proba(query[:, None]), atol=1e-6)
    before = actual.predict_proba(q)
    with pytest.raises(ValueError, match="square"):
        model.fit(distances[:, :-1], y)
    assert_array_equal(actual.predict_proba(q), before)


@pytest.mark.parametrize("invalid", [np.full(2, -1e-30), np.array([.5+1j, .2+2j])])
def test_calibration_checks_single_responses_before_reversing_them(invalid):
    class Reversed(_ReportedProbability):
        def predict_proba(self, X):
            return invalid

    # 1 - (-1e-30) would round to the valid probability one.
    with pytest.raises(ValueError):
        rust.CalibratedClassifierCV(Reversed(True), cv=2).fit(np.arange(4.)[:, None], [4, 20] * 2)


@pytest.mark.parametrize("freeze", [FrozenEstimator, rust.FrozenEstimator])
def test_auto_pools_frozen_responses_with_the_original_reference_columns(freeze):
    train = np.arange(-2., 4.)
    labels = [11] * 3 + [37] * 3
    x = np.array([-3., -2., -1., .1, .25, .5, .75, 1., 2., 3., 4., 5.])
    y = np.array([11, 11, 11, 11, 11, 37, 11, 37, 37, 37, 37, 37])
    distances = abs(x[:, None] - train)
    base = KNeighborsClassifier(3, metric="precomputed").fit(abs(train[:, None] - train), labels)
    reference = KNeighborsClassifier(3).fit(train[:, None], labels)
    for params in [{}, {"ensemble": True}, {"ensemble": False}]:
        model = rust.CalibratedClassifierCV(freeze(base), cv=3, method="isotonic", **params)
        ref = Reference(FrozenEstimator(reference), cv=3, method="isotonic", **params)
        model.fit(distances, y)
        ref.fit(x[:, None], y)
        assert not get_tags(model).input_tags.pairwise
        assert len(model.calibrated_classifiers_) == len(ref.calibrated_classifiers_)
        assert_array_equal(model.predict_proba(distances), ref.predict_proba(x[:, None]))
        assert base.n_samples_fit_ == len(train)


@pytest.mark.parametrize("probabilities", [True, False])
def test_pooled_calibration_reorders_responses_then_refits_once(probabilities):
    calls = []
    scratch = np.empty((4, 2))

    class Recorder(_Margins):
        def fit(self, X, y):
            super().fit(X, y)
            self.ids = tuple(X[:, 0].astype(int))
            calls.append(("fit", self.ids, tuple(y)))
            if self.ids[0] != 1:
                self.classes_ = self.classes_[::-1]
            if probabilities:
                self.predict_proba = self.decision_function
            return self

        def decision_function(self, X):
            calls.append(("response", self.ids, tuple(X[:, 0])))
            p = X[:, 0] / 4.
            if self.ids[0] == 1:
                scratch[:len(p), 0] = 1. - p if probabilities else -p
                scratch[:len(p), 1] = p
                return scratch[:len(p)]
            scratch[:len(p), 0] = 1. - p if probabilities else -p
            return scratch[:len(p), 0]

    x = np.arange(4.)[:, None]
    y = np.array([2**63, 2**63 + 1] * 2, dtype=np.uint64)
    folds = [([3, 0], [2, 1]), ([1, 2], [3, 0])]
    model = rust.CalibratedClassifierCV(Recorder(), cv=folds, method="isotonic", ensemble=False).fit(x, y)
    assert calls == [
        ("fit", (3, 0), tuple(y[[3, 0]])), ("response", (3, 0), (2, 1)),
        ("fit", (1, 2), tuple(y[[1, 2]])), ("response", (1, 2), (3, 0)),
        ("fit", (0, 1, 2, 3), tuple(y)),
    ]
    # The middle observations pool. A fold-ordered concatenation would pair
    # different scores with the hard targets and give different knots.
    assert_array_equal(model.predict_proba(x)[:, 1], [0., .5, .5, 1.])
    assert calls[-1] == ("response", (0, 1, 2, 3), (0, 1, 2, 3))
    assert_array_equal(model.predict(x), y[[0, 0, 0, 1]])


def test_only_pooled_calibration_needs_complete_nonrepeating_holdouts():
    calls = []

    class Recording(_Margins):
        def fit(self, X, y):
            calls.append(len(X))
            return super().fit(X, y)

    x = np.arange(4.)[:, None]
    y = [4, 20] * 2
    model = rust.CalibratedClassifierCV(Recording(), method="isotonic")
    for last in [([0, 3], [2, 1]), ([1, 2], [3])]:
        model.set_params(ensemble=True, cv=[([0, 3], [2, 1]), last]).fit(x, y)
        before = model.predict_proba(x)
        assert calls == [2, 2]
        calls.clear()
        with pytest.raises(ValueError, match="partition"):
            model.set_params(ensemble=False).fit(x, y)
        assert calls == []
        assert_array_equal(model.predict_proba(x), before)


@pytest.mark.parametrize("error", ["fold units", "refit units", "refit labels"])
def test_pooled_inconsistent_fold_or_refit_keeps_the_fitted_model(error):
    x = np.arange(4.)[:, None]
    y = [4, 20] * 2
    cv = [([0, 3], [2, 1]), ([1, 2], [3, 0])]
    model = rust.CalibratedClassifierCV(_Margins(), cv=cv, ensemble=False).fit(x, y)
    before = model.predict_proba(x)

    class Inconsistent(_Margins):
        def fit(self, X, y):
            super().fit(X, y)
            if (error == "fold units" and X[0, 0] == 1) or (error == "refit units" and len(X) == 4):
                self.predict_proba = lambda z: z / 4.
            if error == "refit labels" and len(X) == 4:
                self.classes_ = [4, 4]
            return self

    with pytest.raises(ValueError, match="response|classes"):
        model.set_params(estimator=Inconsistent()).fit(x, y)
    assert_array_equal(model.predict_proba(x), before)


@pytest.mark.parametrize("ensemble", [None, "false", 1, ["auto"]])
def test_invalid_calibration_ensemble_is_not_a_truth_value(ensemble):
    with pytest.raises(ValueError, match="ensemble"):
        rust.CalibratedClassifierCV(_Margins(), cv=2, ensemble=ensemble).fit(
            np.arange(4.)[:, None], [4, 20] * 2,
        )


def test_pooled_isotonic_half_plateau_keeps_the_first_label():
    x = np.arange(6.)[:, None]
    y = [37, 37, 11, 37, 11, 11]
    model = rust.CalibratedClassifierCV(_Margins(), method="isotonic", ensemble=False, cv=3).fit(x, y)
    assert_array_equal(model.predict_proba(x), np.full((6, 2), .5))
    assert_array_equal(model.predict(x), [11] * 6)
