"""Thresholds are in one positive class's units, including when fits swap columns."""
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import sklearn_rust as rust


class _Response:
    def __init__(self, reverse_fold=False, reverse_refit=False):
        self.reverse_fold = reverse_fold
        self.reverse_refit = reverse_refit

    def fit(self, x, y):
        self.reverse = self.reverse_fold if len(x) == 4 else self.reverse_refit
        self.classes_ = np.unique(y).astype(np.int64)
        if self.reverse:
            self.classes_ = self.classes_[::-1]
        return self

    def predict_proba(self, x):
        p = np.column_stack([1 - x[:, 0], x[:, 0]])
        return p[:, ::-1] if self.reverse else p

    def decision_function(self, x):
        return .5 - x[:, 0] if self.reverse else x[:, 0] - .5


X = np.tile([.125, .25, .5625, .875], 2)[:, None]
KEYS = np.array([2**53, 2**53 + 1], dtype=np.uint64)
Y = KEYS[[0, 0, 1, 1] * 2]
FOLDS = [(np.arange(4), np.arange(4, 8)), (np.arange(4, 8), np.arange(4))]


@pytest.mark.parametrize("method", ["predict_proba", "decision_function"])
@pytest.mark.parametrize("fold,refit", [(True, False), (False, True), (True, True), (True, None)])
@pytest.mark.parametrize("automatic", [False, True])
def test_threshold_uses_one_label_for_folds_and_prediction(method, fold, refit, automatic):
    offset = .5 if method == "decision_function" else 0.
    grid = np.linspace(.125, .875, 7) if automatic else np.array([.75, .3125, .5, .25, .5])
    scores = [np.mean((X[:, 0] >= t) == (Y == KEYS[1])) for t in grid]
    model = rust.TunedThresholdClassifierCV(
        _Response(fold, refit), scoring="accuracy", response_method=method,
        thresholds=7 if automatic else grid - offset, store_cv_results=True,
        cv=FOLDS[:1] if refit is None else FOLDS, refit=refit is not None,
    ).fit(X, Y)
    assert_array_equal(model.cv_results_["thresholds"], grid - offset)
    assert_array_equal(model.cv_results_["scores"], scores)
    cut = grid[np.argmax(scores)]
    assert model.best_threshold_ == cut - offset
    # The tied cutoffs agree on held-out rows but disagree on new ones.
    query = np.array([.25, .3125, .375, .5, .5625])[:, None]
    assert model.predict(query).tolist() == KEYS[(query[:, 0] >= cut).astype(int)].tolist()
    assert_array_equal(getattr(model, method)(query), getattr(model.estimator_, method)(query))


@pytest.mark.parametrize("method", ["predict_proba", "decision_function"])
def test_float32_response_uses_the_same_cutoff_at_validation_and_prediction(method):
    x = np.array([.5, .75], dtype=np.float32)[:, None]
    y = np.array([3, 7])
    base = _Response().fit(x, y)
    edge = .5 if method == "predict_proba" else 0.
    cutoff = float(np.nextafter(edge, 1.))
    tuned = rust.TunedThresholdClassifierCV(
        base, cv="prefit", refit=False, response_method=method, scoring="accuracy",
        thresholds=[cutoff, edge],
    ).fit(x, y)
    assert tuned.best_score_ == 1.
    assert tuned.best_threshold_ == cutoff
    assert_array_equal(tuned.predict(x), y)
    assert_array_equal(rust.FixedThresholdClassifier(base, threshold=cutoff, response_method=method).predict(x), y)


@pytest.mark.parametrize("when", ["fold", "refit"])
@pytest.mark.parametrize("invalid", [[2**53, 2**53], [2**53, 2**53 + 2]])
def test_threshold_rejects_changed_class_identity_before_publishing(when, invalid):
    class Wrong(_Response):
        def fit(self, x, y):
            super().fit(x, y)
            if (len(x) == 4) == (when == "fold"):
                self.classes_ = np.array(invalid)
            return self

    model = rust.TunedThresholdClassifierCV(_Response(), cv=FOLDS, thresholds=[.5, .875]).fit(X, Y)
    before = model.estimator_
    with pytest.raises(ValueError, match="classes"):
        model.set_params(estimator=Wrong()).fit(X, Y)
    assert model.estimator_ is before
    assert model.predict(X).tolist() == Y.tolist()


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_thresholds_reject_nonfinite_cutoffs_and_responses(invalid):
    base = _Response().fit(X, Y)
    with pytest.raises(ValueError, match="finite"):
        rust.FixedThresholdClassifier(base, threshold=invalid).predict(X)
    x = X.copy()
    x[2, 0] = invalid
    with pytest.raises(ValueError, match="finite"):
        rust.FixedThresholdClassifier(base).predict(x)
    with pytest.raises(ValueError, match="finite"):
        rust.TunedThresholdClassifierCV(base, thresholds=[.5, .875], cv="prefit", refit=False).fit(x, Y)


@pytest.mark.parametrize("method", ["predict_proba", "decision_function"])
def test_threshold_requires_one_binary_response_per_row(method):
    base = _Response().fit(X, Y)
    setattr(base, method, lambda x: np.zeros((len(x), 3)))
    with pytest.raises(ValueError, match="response"):
        rust.FixedThresholdClassifier(base, response_method=method).predict(X)
    with pytest.raises(ValueError, match="response"):
        rust.TunedThresholdClassifierCV(
            base, thresholds=[.5, .875], cv="prefit", refit=False, response_method=method,
        ).fit(X, Y)


def test_callable_gets_each_original_holdout_and_cutoff_even_on_ties():
    y = Y.copy()
    base = _Response().fit(X, y)
    shared = base.predict_proba(X)
    base.predict_proba = lambda x: shared
    grid = np.array([.75, .3125, .5, .75, .25])
    saved = grid.copy()
    calls = []
    scratch = np.empty(())

    def score(actual, predicted):
        calls.append((actual.tolist(), predicted.tolist()))
        scratch[()] = sum(a == b for a, b in zip(*calls[-1])) / len(actual)
        actual.fill(0)
        predicted.fill(0)
        shared.fill(0)
        grid.fill(0)
        return scratch

    model = rust.TunedThresholdClassifierCV(
        base, scoring=score, cv="prefit", refit=False, thresholds=grid, store_cv_results=True,
    ).fit(X, y)
    assert_array_equal(y, Y)
    assert calls == [(Y.tolist(), KEYS[(X[:, 0] >= t).astype(int)].tolist()) for t in saved]
    assert_array_equal(model.cv_results_["thresholds"], saved)
    assert_array_equal(model.cv_results_["scores"], [.75, 1., 1., .75, .75])
    assert model.best_threshold_ == .3125


def test_splitter_cannot_replace_the_threshold_plan_or_refit():
    grid = np.array([.75, .5])

    def split():
        grid[:] = 1.
        model.set_params(estimator=None, scoring="f1", refit=False, store_cv_results=False)
        yield from FOLDS

    model = rust.TunedThresholdClassifierCV(
        _Response(), cv=split(), scoring="accuracy", thresholds=grid, store_cv_results=True,
    )
    model.fit(X, Y)
    assert_array_equal(model.cv_results_["thresholds"], [.75, .5])
    assert_array_equal(model.cv_results_["scores"], [.75, 1.])
    assert model.predict(X).tolist() == Y.tolist()


@pytest.mark.parametrize("bad", [np.nan, -np.inf, np.inf, [1., 0.]])
def test_threshold_invalid_callback_score_preserves_previous_fit(bad):
    model = rust.TunedThresholdClassifierCV(_Response(), cv=FOLDS, thresholds=[.5, .875]).fit(X, Y)
    before = model.estimator_
    with pytest.raises(ValueError, match="finite.*score"):
        model.set_params(scoring=lambda y, p: bad).fit(X, Y)
    assert model.estimator_ is before
    assert model.predict(X).tolist() == Y.tolist()


@pytest.mark.parametrize("metric", ["accuracy", "balanced_accuracy", "f1"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("truth", [[0] * 6, [1] * 6, [1, 0, 0, 1, 0, 0]])
def test_threshold_counts_match_independent_predictions(metric, reverse, truth):
    # The middle response occurs under both labels. At the next float above
    # it, every tied row must move at once. One-class holdouts are valid.
    x = np.array([.75, .25, .5, .5, .75, .5])[:, None]
    model = _Response(reverse_refit=reverse).fit(X, Y)
    grid = [.5, np.nextafter(.5, 1.), 1., .75, .25, .5, 0., .625]
    y = KEYS[truth]
    expected = []
    for t in grid:
        pred = model.classes_[(model.predict_proba(x)[:, 1] >= t).astype(int)]
        opts = {"pos_label": model.classes_[1]} if metric == "f1" else {}
        expected.append(getattr(rust.metrics, metric + "_score")(y, pred, **opts))
    search = rust.TunedThresholdClassifierCV(
        model, cv="prefit", refit=False, scoring=metric, thresholds=grid, store_cv_results=True,
    ).fit(x, y)
    assert_array_equal(search.cv_results_["scores"], expected)
    assert search.best_threshold_ == grid[np.argmax(expected)]
    assert search.best_score_ == max(expected)


class _Margins:
    def fit(self, x, y):
        self.classes_ = np.unique(y)
        return self

    def decision_function(self, x):
        return x[:, 0]


def test_fold_permutations_keep_the_first_tied_accuracy_cutoff():
    # The two cutoffs get the same three fold accuracies in different
    # orders. Adding .8 + .2 + .2 or .2 + .2 + .8 can break the tie.
    x = np.repeat([.5, 1., .5], 5)[:, None]
    y = [1] * 4 + [0] + [1, 0, 0, 0, 0] * 2
    rows = np.arange(len(x))
    splits = [(rows[rows//5 != f], rows[rows//5 == f]) for f in range(3)]
    for cv in (splits, splits[::-1]):
        for grid in ([0., 1.], [1., 0.]):
            model = rust.TunedThresholdClassifierCV(
                _Margins(), cv=cv, scoring="accuracy", thresholds=grid, store_cv_results=True,
            ).fit(x, y)
            assert_array_equal(model.cv_results_["scores"], [.4, .4])
            assert model.best_threshold_ == grid[0]
            assert_array_equal(model.predict(x), x[:, 0] >= grid[0])


def test_rare_f1_preserves_the_low_bits_of_each_fold():
    # At the first cutoff all 2050 rows are positive predictions.
    # Vary the ground truth so just one fold needs the second word.
    size = 2050
    x = np.full((3 * size, 1), .5)
    rows = np.arange(len(x))
    hits = [1, 3, 3]
    y = np.concatenate([np.arange(size) < h for h in hits])
    cv = [(rows[rows//size != i], rows[rows//size == i]) for i in range(3)]
    expected = float(sum(Fraction(2 * h / (size + h)) for h in hits) / 3)
    for order in (cv, cv[::-1]):
        model = rust.TunedThresholdClassifierCV(
            _Margins(), cv=order, scoring="f1", thresholds=[0., 1.], store_cv_results=True,
        ).fit(x, y)
        assert_array_equal(model.cv_results_["scores"], [expected, 0.])


LIMIT = float(np.finfo(float).max)
PAIRS = [([0, 1], [2, 3]), ([2, 3], [0, 1])]


@pytest.mark.parametrize("margins,count,expected", [
    ([-LIMIT, LIMIT, -LIMIT, LIMIT], 3, [.5, 1., 1.]),
    ([-LIMIT, 0., 0., LIMIT], 5, [.5, .75, .75, 1., 1.]),
])
def test_finite_margins_can_span_more_than_the_largest_float(margins, count, expected):
    x = np.asarray(margins)[:, None]
    with np.errstate(all="raise"):
        model = rust.TunedThresholdClassifierCV(
            _Margins(), cv=PAIRS, thresholds=count, scoring="accuracy", store_cv_results=True,
        ).fit(x, [0, 1, 0, 1])
    grid = np.linspace(-1., 1., count) * LIMIT
    assert_array_equal(model.cv_results_["thresholds"], grid)
    assert_array_equal(model.cv_results_["scores"], expected)
    assert model.best_threshold_ == grid[np.argmax(expected)]
    assert_array_equal(model.predict(grid[:, None]), grid >= model.best_threshold_)


@pytest.mark.parametrize("hi", [0., 1.e6])
def test_automatic_grid_uses_the_upper_endpoint_for_closeness_and_keeps_the_previous_fit(hi):
    lo = hi - (1e-8 + 1e-5 * abs(hi))
    near, far = np.nextafter(lo, hi), np.nextafter(lo, -np.inf)
    assert np.isclose(near, hi) and not np.isclose(far, hi)
    model = rust.TunedThresholdClassifierCV(
        _Margins(), cv=PAIRS, thresholds=3, scoring="accuracy", store_cv_results=True,
    )
    model.fit(np.array([far, hi] * 2)[:, None], [0, 1] * 2)
    previous = model.estimator_
    report = model.cv_results_
    with pytest.raises(ValueError, match="constant predictions"):
        model.fit(np.array([near, hi, far, hi])[:, None], [0, 1] * 2)
    assert model.estimator_ is previous and model.cv_results_ is report


@pytest.mark.parametrize("unit,values,expected", [
    (1., [0., -LIMIT, LIMIT], [0., 0., LIMIT / 2.]),
    (2.**1021, [0., 0., 2.**-700], [0., 2.**-702, 2.**-701]),
])
def test_interpolated_fold_score_survives_an_unrepresentable_slope(unit, values, expected):
    # First holdout: 0, 1, 2. Second: 1, 2, 3. Only 1.5 needs interpolation.
    x = np.array([1., 3., 0., 2.])[:, None] * unit
    scores = iter(values + [0.] * 3)
    with np.errstate(all="raise"):
        model = rust.TunedThresholdClassifierCV(
            _Margins(), cv=PAIRS, thresholds=3, scoring=lambda y, p: next(scores), store_cv_results=True,
        ).fit(x, [0, 1] * 2)
    assert_array_equal(model.cv_results_["scores"], expected)
    assert model.best_threshold_ == 3 * unit
    assert next(scores, None) is None


@pytest.mark.parametrize("grid", [2, [0., 1.]])
@pytest.mark.parametrize("folds,expected", [
    ([(LIMIT * .75, LIMIT)] * 2, [LIMIT * .75, LIMIT]),
    ([(LIMIT, LIMIT), (0., 3.), (-LIMIT, -LIMIT)], [0., 1.]),
    ([(LIMIT, LIMIT), (0., 1.5e-323), (-LIMIT, -LIMIT)], [0., 5e-324]),
    ([(LIMIT, LIMIT), (0., 3.), (LIMIT, LIMIT), (-LIMIT, -LIMIT), (-LIMIT, -LIMIT)], [0., .6]),
])
def test_finite_callback_means_preserve_the_winner_without_replaying_scores(grid, folds, expected):
    scores = iter(value for pair in folds for value in pair)
    x = np.array([0., 1.] * 2)[:, None]
    with np.errstate(all="raise"):
        model = rust.TunedThresholdClassifierCV(
            _Margins(), cv=PAIRS[:1] * len(folds), thresholds=grid,
            scoring=lambda y, p: next(scores), store_cv_results=True,
        ).fit(x, [0, 1] * 2)
    assert_array_equal(model.cv_results_["scores"], expected)
    assert model.best_threshold_ == 1. and model.best_score_ == expected[1]
    assert_array_equal(model.predict(x), [0, 1] * 2)
    assert next(scores, None) is None
