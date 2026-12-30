"""Ridge validation against an independent solver, including per-row errors."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import linear_model as ref
from sklearn.base import clone
from sklearn.exceptions import DataConversionWarning
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.utils import get_tags

import sklearn_rust as rust


@pytest.mark.parametrize("rows", [sparse.csr_matrix, sparse.csr_array])
@pytest.mark.parametrize("cls", [rust.LinearRegression, rust.Ridge, rust.RidgeCV,
                                 rust.RidgeClassifier, rust.RidgeClassifierCV, rust.RANSACRegressor])
def test_oversized_csr_refit_preserves_predictions(cls, rows):
    x = np.arange(4.)[:, None]
    y = np.array([0, 1, 0, 1])
    model = cls(min_samples=2, random_state=9) if cls is rust.RANSACRegressor else cls()
    before = model.fit(x, y).predict(x)
    with pytest.raises(ValueError, match="too many features"):
        model.fit(rows((len(x), sys.maxsize)), y)
    assert model.n_features_in_ == 1
    assert_array_equal(model.predict(x), before)


@pytest.mark.parametrize("cls", [rust.RidgeCV, rust.RidgeClassifierCV])
def test_oversized_ridge_workspace_leaves_the_split_generator_unused(cls):
    x = np.arange(6.)[:, None]
    binary = np.array([0, 1, 0, 1, 0, 1])
    labels = np.arange(6) % 3
    multiple = labels if cls is rust.RidgeClassifierCV else np.column_stack([binary, labels, -labels])
    limit = sys.maxsize // 8
    ready = False

    def folds():
        assert ready, "invalid dimensions consumed the split generator"
        yield from KFold(2).split(x)

    model = cls(cv=folds())
    # With one output the full refit's damping rows exceed the limit.
    # With three, the coefficient matrix alone is one column too wide.
    for width, target in [(limit - len(x) + 1, binary), (limit // 3 + 1, multiple)]:
        with pytest.raises(ValueError, match="too many features"):
            model.fit(sparse.csr_array((len(x), width)), target)
    ready = True
    model.fit(x, multiple)
    expected = cls(cv=list(KFold(2).split(x))).fit(x, multiple)
    assert_array_equal(model.scores_, expected.scores_)
    assert_array_equal(model.predict(x), expected.predict(x))


def test_failed_partial_fit_is_absent_from_the_next_ridge_model(restore):
    b = 2.**27
    model = rust.Ridge().partial_fit([[0., 0.]], [0.])
    clean = rust.Ridge().partial_fit([[0., 0.]], [0.])
    with pytest.raises(ValueError, match="ill-conditioned"):
        model.partial_fit([[b, 2*b], [-b, -2*b]] * 2, [b, -b] * 2)
    assert_array_equal(model.predict([[1., 0.]]), [0.])
    resumed = restore(model)
    for fit in (resumed, clean):
        fit.partial_fit([[0., b], [0., -b]], [0., 0.])
        assert_array_equal(fit.predict([[1., 0.]]), [0.])
        fit.partial_fit([[1., 0.], [-1., 0.]], [3., -3.])
        assert_allclose(fit.coef_, [2., 0.], rtol=1e-13)
    assert_array_equal(resumed.coef_, clean.coef_)


@pytest.mark.parametrize("rows", [np.asarray, sparse.csr_array])
def test_weighted_slopes_and_deleted_errors_keep_informative_rows(rows):
    fit = rust.LinearRegression().fit(rows([[3.]] * 3), [0., 0., 1.])
    assert_array_equal(fit.coef_, [0.])
    assert_allclose(fit.predict([[3.]]), [1/3])
    base = 2.**52
    x = rows([[base], [base + 1.]])
    for estimator, slope in [(rust.LinearRegression(), 1.), (rust.Ridge(alpha=.75), .5)]:
        estimator.fit(x, [0., 1.], sample_weight=[1., 3.])
        assert_allclose(estimator.coef_, [slope], rtol=1e-12)
    huge = 2.**600
    fit = rust.Ridge(alpha=huge, fit_intercept=False).fit(
        rows([[0.], [huge]]), [0., huge], sample_weight=[huge, 1/huge])
    assert_allclose(fit.coef_, [.5], rtol=1e-12)
    b = 2.**27
    selected = rust.RidgeCV(alphas=[.5, 2., 8.], store_cv_results=True).fit(
        rows([[0.], [1.], [b]]), [0., 1., b/2])
    assert selected.alpha_ == .5
    assert_allclose(selected.cv_results_[2, 0], .0625, atol=6e-8, rtol=0)


@pytest.mark.parametrize("shape", [(19, 27), (1031, 33)])
def test_dense_full_centering_keeps_unit_weight_results_with_large_offsets(shape):
    rng = np.random.default_rng(137)
    x = 1e10 + rng.normal(size=shape)
    y = 1e8 + rng.normal(size=(len(x), 2))
    params = dict(store_cv_results=True, alpha_per_target=True)
    plain = rust.RidgeCV(**params).fit(x, y)
    weighted = rust.RidgeCV(**params).fit(x, y, sample_weight=np.ones(len(x)))
    for field in ("alpha_", "coef_", "intercept_", "scores_", "cv_results_"):
        assert_array_equal(getattr(plain, field), getattr(weighted, field))


def test_centered_blocks_do_not_subtract_overflowing_ignored_values():
    rng = np.random.default_rng(943)
    x = rng.normal(size=(1027, 17))
    y = rng.normal(size=(len(x), 2))
    w = np.ones(len(x))
    w[512] = 0.
    # All included values in this column are identical. Centering an
    # excluded value before checking its weight would yield 0 * infinity.
    x[:, 0] = 1e308
    expected = rust.RidgeCV(store_cv_results=True).fit(x, y, sample_weight=w)
    x[512, 0] = -1e308
    actual = rust.RidgeCV(store_cv_results=True).fit(x, y, sample_weight=w)
    assert_array_equal(actual.scores_, expected.scores_)
    assert_array_equal(actual.cv_results_, expected.cv_results_)
    assert_array_equal(actual.cv_results_[512], 0.)


@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize("mode", ["single", "shared", "per_target", "class"])
def test_blocked_deleted_errors_and_holdout_match_independent_fits(intercept, mode, restore):
    rng = np.random.default_rng(733)
    x = rng.normal(size=(1031, 32))
    x[:, -1] = x[:, 1]
    y = x[:, :3] + rng.normal(size=(len(x), 3))
    if mode == "single":
        y = y[:, 0]
    if mode == "class":
        y = np.array([2, 4, 11])[y.argmax(axis=1)]
    w = rng.uniform(.1, 2., len(x))
    w[::11] = 0.
    q = rng.normal(size=(97, x.shape[1]))
    grid = np.logspace(-2, 3, 31)
    args = dict(alphas=grid, fit_intercept=intercept, store_cv_results=True)
    if mode == "class":
        cls, baseline = rust.RidgeClassifierCV, ref.RidgeClassifierCV
    else:
        cls, baseline = rust.RidgeCV, ref.RidgeCV
        args["alpha_per_target"] = mode == "per_target"
    expected = baseline(**args).fit(x, y, sample_weight=w)
    fit = restore(cls(**args).fit(np.asfortranarray(x), y, sample_weight=w))
    assert_array_equal(fit.alpha_, expected.alpha_)
    assert_allclose(fit.best_score_, expected.best_score_, rtol=0, atol=1e-9)
    assert_allclose(fit.cv_results_, expected.cv_results_, rtol=0, atol=1e-8)
    assert_array_equal(fit.cv_results_[::11], 0.)
    assert_allclose(fit.predict(q), expected.predict(q), rtol=0, atol=1e-9)
    # Delete actual observations on both sides of a block boundary.
    for i in (1, 511, 512, len(x) - 1):
        keep = np.arange(len(x)) != i
        estimator = ref.RidgeClassifier if mode == "class" else ref.Ridge
        oracle = estimator(alpha=grid[12], fit_intercept=intercept, solver="svd")
        oracle.fit(x[keep], y[keep], sample_weight=w[keep])
        if mode == "class":
            residual = np.where(oracle.classes_ == y[i], 1., -1.) - oracle.decision_function(x[[i]])[0]
        else:
            residual = y[i] - oracle.predict(x[[i]])[0]
        assert_allclose(fit.cv_results_[i, ..., 12], w[i] * residual**2, rtol=0, atol=1e-9)


def test_deleted_ties_and_late_high_leverage_replay_all_errors():
    rng = np.random.default_rng(319)
    x = rng.normal(size=(1027, 18))
    x[:, -1] = 0.
    x[-1, -1] = 500.
    y = rng.normal(size=len(x))
    args = dict(alphas=[1., 3., 1.], store_cv_results=True)
    fit = rust.RidgeCV(**args).fit(x, y)
    assert_array_equal(fit.cv_results_[:, 0], fit.cv_results_[:, 2])
    for i in (31, 513, len(x) - 1):
        keep = np.arange(len(x)) != i
        for j, alpha in enumerate(args["alphas"]):
            model = ref.Ridge(alpha=alpha, solver="svd").fit(x[keep], y[keep])
            expected = (y[i] - model.predict(x[[i]])[0])**2
            assert_allclose(fit.cv_results_[i, j], expected, rtol=0, atol=1e-8)
    tied = rust.RidgeCV(alphas=[5., 1., 5.]).fit(x, np.zeros(len(x)))
    assert tied.alpha_ == 5.
    assert_array_equal(tied.scores_, 0.)


@pytest.mark.parametrize("classification", [True, False])
@pytest.mark.parametrize("intercept", [True, False])
def test_tall_fold_products_use_only_weighted_training_rows(classification, intercept, restore):
    # A different permutation in every fold, plus ignored rows, repeated
    # columns and a final partial block. A tiny penalty needs the SVD.
    rng = np.random.default_rng(113)
    x = rng.normal(size=(917, 16))
    x[:, -1] = x[:, 2]
    y = x[:, :3] + rng.normal(size=(len(x), 3))
    if classification:
        y = np.array([7, 23, 56])[y.argmax(axis=1)]
    w = rng.uniform(.25, 2, len(x))
    w[::7] = 0
    folds = [(rng.permutation(train), rng.permutation(test))
             for train, test in KFold(3, shuffle=True, random_state=10).split(x)]
    grid = (1., 1e-10, 25., 1., 500.)
    cls = rust.RidgeClassifierCV if classification else rust.RidgeCV
    fitted = restore(cls(alphas=grid, cv=folds, fit_intercept=intercept).fit(x, y, sample_weight=w))
    # Independent SVD solutions at each penalty. Explicit weighting also
    # covers versions of sklearn CV that do not route weights to scoring.
    def reference(alpha, rows):
        base = ref.RidgeClassifier if classification else ref.Ridge
        return base(alpha=alpha, solver="svd", fit_intercept=intercept).fit(
            x[rows], y[rows], sample_weight=w[rows])

    scores = [np.mean([reference(a, i).score(x[j], y[j], sample_weight=w[j])
                       for i, j in folds]) for a in grid]
    assert_allclose(fitted.scores_.ravel(), scores, atol=1e-9, rtol=0)
    assert fitted.alpha_ == grid[np.argmax(scores)]
    oracle = reference(fitted.alpha_, slice(None))
    assert_allclose(fitted.predict(x), oracle.predict(x), atol=1e-9, rtol=0)


def test_tall_classifier_equal_scores_keep_first_penalty():
    x = np.tile([[1., -1.], [-1., 1.]], (400, 1))
    y = np.tile([13, 7], 400)
    fit = rust.RidgeClassifierCV(alphas=[7., 3., 1.], cv=4).fit(x, y)
    assert_array_equal(fit.scores_.ravel(), np.ones(3))
    assert fit.alpha_ == 7.


def test_incremental_ridge_retains_a_fractional_mean_after_reload(restore):
    b = 2.**52
    model = rust.Ridge(alpha=.5).fit([[b], [b + 1]], [0., 1.])
    assert_allclose(model.coef_, [.5], rtol=1e-12)
    resumed = restore(model)
    resumed.partial_fit([[b + 2]], [2.])
    assert_allclose(resumed.coef_, [.8], rtol=1e-12)


@pytest.mark.parametrize("rows", [np.asarray, sparse.csr_array])
def test_ridge_balancing_counts_a_row_even_if_its_loss_has_zero_weight(rows, restore):
    # The same inputs as the native comparison, plus a query between two
    # decision boundaries. Keep the set of classes fixed through deletion.
    path = Path(__file__).resolve().parents[1] / "benchmarks/fixtures/ridge-classifier.json"
    case = json.loads(path.read_bytes())
    x, y, w = (np.asarray(case[k]) for k in ("x", "y", "weights"))
    q = rows([*case["query"], [.75, .75]])
    assert w[-1] == 0 and np.count_nonzero(y == y[-1]) > 1
    for balance, include, winner in [(None, True, 3), (None, False, 3),
                                     ("balanced", True, 41), ("balanced", False, 3)]:
        take = slice(None if include else -1)
        params = dict(alpha=case["alpha"], class_weight=balance)
        train = rows(x[take]), y[take]
        expected = ref.RidgeClassifier(**params).fit(*train, sample_weight=w[take])
        model = rust.RidgeClassifier(**params).fit(*train, sample_weight=w[take])
        saved = restore(model)
        assert_array_equal(saved.classes_, [3, 41, 97])
        assert_array_equal(saved.classes_, expected.classes_)
        prediction = saved.predict(q)
        assert_array_equal(prediction, expected.predict(q))
        assert prediction[-1] == winner
        assert_allclose(saved.decision_function(q), expected.decision_function(q), rtol=0, atol=1e-10)
        if balance and include:
            # Explicit n / (3 * count). Replacing counts by weight sums
            # would make deletion indistinguishable from masking.
            factors = {3: 8 / 15, 41: 8 / 6, 97: 8 / 3}
            adjusted = w * [factors[label] for label in y]
            explicit = rust.RidgeClassifier(alpha=case["alpha"]).fit(*train, sample_weight=adjusted)
            assert_allclose(explicit.decision_function(q), saved.decision_function(q), rtol=0, atol=1e-10)


@pytest.mark.parametrize("rows", [np.asarray, sparse.csr_array])
def test_ridge_balancing_requires_a_matching_weight_vector_with_positive_mass(rows):
    for cls in (ref.RidgeClassifier, rust.RidgeClassifier):
        for invalid in ([1., 1.], [0., 0., 0.]):
            with pytest.raises(ValueError):
                cls(class_weight="balanced").fit(rows([[0.], [1.], [2.]]), [3, 41, 97], sample_weight=invalid)


@pytest.mark.parametrize("cls", [ref.RidgeClassifier, rust.RidgeClassifier])
def test_one_feature_explains_the_zero_weight_reversal(cls):
    # Solve the 2x2 slope/intercept equations by hand (docs/sample-weights.md).
    for value in (-500., 500.):
        x = [[0.], [1.], [2.], [value]]
        y, w = [3, 41, 97, 3], [1., 1., 1., 0.]
        kept = cls(class_weight="balanced").fit(x, y, sample_weight=w)
        dropped = cls(class_weight="balanced").fit(x[:-1], y[:-1])
        for fit, margins, label in [(kept, np.array([-9, -3, -31]) / 43, 41),
                                    (dropped, np.array([0, -1, -2]) / 3, 3)]:
            assert_array_equal(fit.classes_, [3, 41, 97])
            assert_allclose(fit.decision_function([[.5]])[0], margins, rtol=0, atol=1e-12)
            assert_array_equal(fit.predict([[.5]]), [label])


@pytest.mark.parametrize("rows", [np.asarray, sparse.csr_array])
def test_through_origin_slopes_keep_a_class_tie_across_penalties(rows, restore):
    x = np.array([-1., 0., -1., 1., 2., 1., -1.])[:, None]
    y = np.array([3, 41, 97, 41, 3, 3, 97])
    train, test = [0, 1, 2, 3, 4], [5, 6]
    options = dict(fit_intercept=False, alphas=[1., 2.], cv=[(train, test)])
    selected = restore(rust.RidgeClassifierCV(**options).fit(rows(x), y))
    oracle = ref.RidgeClassifierCV(**options).fit(rows(x), y)
    assert selected.alpha_ == oracle.alpha_ == 1.
    assert selected.best_score_ == oracle.best_score_ == 1.
    assert_array_equal(selected.scores_.ravel(), [1., 1.])
    assert_allclose(selected.coef_, oracle.coef_, rtol=0, atol=1e-14)
    for alpha in options["alphas"]:
        fit = rust.RidgeClassifier(alpha=alpha, fit_intercept=False).fit(rows(x[train]), y[train])
        # At x = 1 the first two classes tie. A small coefficient error
        # can still cost one of the two validation points.
        assert_array_equal(fit.coef_[:, 0], np.array([1., 1., -3.]) / (7 + alpha))
        assert_array_equal(fit.predict(rows(x[test])), y[test])


def test_large_ridge_query_keeps_near_ties_in_the_final_rows():
    # At 784 columns, slicing every 4 MiB leaves 247 rows on a different
    # matrix product on macOS. A few ulps can change the winning class.
    rng = np.random.default_rng(1476)
    x = rng.normal(size=(117, 784))
    model = rust.RidgeClassifier(fit_intercept=False).fit(x, np.arange(len(x)) % 10)
    rows = rng.normal(size=(97, x.shape[1]))
    first, second = np.argsort(rows @ model.coef_.T, axis=1)[:, -2:].T
    normal = model.coef_[first] - model.coef_[second]
    rows -= normal * ((rows * normal).sum(axis=1) / (normal * normal).sum(axis=1))[:, None]
    rows[0] = 0
    q = rows[np.arange(3587) % len(rows)]
    # Compare to the unsplit native call, including exactly tied zero rows.
    margins = model._model.decision(rust._native.Input(q))
    assert_array_equal(model.decision_function(q), margins)
    assert_array_equal(model.predict(q), margins.argmax(axis=1))


def test_large_binary_ridge_query_validates_the_tail_after_restore(restore):
    x = np.eye(256)
    labels = np.where(np.arange(len(x)) % 2, "oak", "ash")
    model = restore(rust.RidgeClassifierCV(alphas=[1.], fit_intercept=False).fit(x, labels))
    q = np.zeros((4099, 256), dtype=np.float32)
    q[-2:] = x[:2]
    assert_array_equal(model.predict(q)[-3:], ["ash", "ash", "oak"])
    assert_allclose(model.decision_function(q)[-3:], [0., -.5, .5], rtol=1e-14)
    q[-1, -1] = np.nan
    for method in (model.predict, model.decision_function):
        with pytest.raises(ValueError, match="NaN"):
            method(q)


@pytest.mark.parametrize("cls", ["RidgeClassifier", "RidgeClassifierCV"])
@pytest.mark.parametrize("rows", [np.asarray, sparse.csr_matrix])
def test_column_labels_and_a_scalar_weight_keep_the_class_order(cls, rows):
    x = rows([[1., 0.], [0., 2.], [1., -1.], [0., 1.], [-1., 0.], [1., 1.]])
    y = np.array(["red", "blue", "green", "blue", "blue", "red"])
    query = rows([[.1, 1.], [.9, -.5]])
    opts = dict(class_weight={"red": 1.5})
    expected = getattr(ref, cls)(**opts).fit(x, y, sample_weight=np.full(len(y), 2.5))
    with pytest.warns(DataConversionWarning, match="column-vector"):
        model = getattr(rust, cls)(**opts).fit(x, y[:, None], sample_weight=2.5)
    assert_array_equal(model.classes_, expected.classes_)
    assert_array_equal(model.predict(query), expected.predict(query))
    assert_allclose(model.decision_function(query), expected.decision_function(query), atol=1e-10)
    if cls == "RidgeClassifierCV":
        assert model.alpha_ == expected.alpha_


@pytest.mark.parametrize("cls", [rust.RidgeClassifier, rust.RidgeClassifierCV])
def test_invalid_ridge_rows_do_not_overwrite_a_fitted_classifier(cls):
    x = np.arange(24.).reshape(6, 4)[:, ::2]
    y = np.array([3, 3, 41, 41, 97, 97])
    model = cls().fit(x, y)
    margins, labels = model.decision_function(x), model.predict(x)
    for bad, error in [(x[:, :0], "0 feature"), (x[:0], "one sample"),
                       (x[0], "Reshape"), (x + 1j, "Complex"),
                       (sparse.csc_array(x + 1j), "Complex"), (x * np.nan, "NaN")]:
        with pytest.raises(ValueError, match=error):
            model.fit(bad, y)
        for method in (model.predict, model.decision_function):
            with pytest.raises(ValueError, match=error):
                method(bad)
    for method in (model.predict, model.decision_function):
        with pytest.raises(ValueError, match=rf"1 features, but {cls.__name__} is expecting 2"):
            method(sparse.csr_array(x[:, :1]))
    for bad_y in (None, y + .1, y + 1j, np.column_stack([y, y])):
        with pytest.raises(ValueError):
            model.fit(x, bad_y)
    for bad_weight in (0., -1., np.ones(len(y)) + 1j):
        with pytest.raises(ValueError):
            model.fit(x, y, sample_weight=bad_weight)
    assert_array_equal(model.predict(x), labels)
    assert_array_equal(model.decision_function(x), margins)


@pytest.mark.parametrize("cls", [rust.RidgeCV, rust.RidgeClassifierCV])
@pytest.mark.parametrize("rows", [np.asarray, sparse.csr_array, sparse.coo_matrix])
def test_rejected_ridge_refit_preserves_the_model_and_one_shot_folds(cls, rows):
    x = np.arange(12.).reshape(6, 2)
    y = np.array([0, 1, 0, 1, 0, 1])
    w = np.arange(1., 7.)
    model = cls(store_cv_results=True).fit(rows(x), y)
    before = model.predict(x), model.scores_.copy(), model.cv_results_.copy(), model.alpha_
    model.set_params(cv=KFold(2).split(x), store_cv_results=False)
    bad = x.copy()
    bad[1, 0] = np.nan
    for design, target, weights in [
        (rows(bad), y, w), (rows(x + 1j), y, w), (rows(x), None, w),
        (rows(x), y[:-1], w), (rows(x), y + 1j, w), (rows(x), y * np.nan, w),
        (rows(x), y, w[:-1]), (rows(x), y, -w), (rows(x), y, w * 0),
        (rows(x), y, w + 1j), (rows(x), y, w * np.inf), (rows(x), y, w[:, None]),
    ]:
        with pytest.raises(ValueError):
            model.fit(design, target, sample_weight=weights)
    assert_array_equal(model.predict(x), before[0])
    assert_array_equal(model.scores_, before[1])
    assert_array_equal(model.cv_results_, before[2])
    assert model.alpha_ == before[3]

    # The same generator must still yield both splits after the correction.
    model.fit(rows(x), y, sample_weight=w)
    expected = cls(cv=list(KFold(2).split(x))).fit(rows(x), y, sample_weight=w)
    assert not hasattr(model, "cv_results_")
    assert model.alpha_ == expected.alpha_
    assert_array_equal(model.scores_, expected.scores_)
    assert_array_equal(model.predict(x), expected.predict(x))


@pytest.mark.parametrize("cls", [rust.RidgeCV, rust.RidgeClassifierCV])
def test_ridge_checks_settings_before_calling_a_grouped_splitter(cls):
    x = [[0.], [1.], [2.], [3.], [4.], [5.]]
    y = [3, 41, 97] * 2
    keys = ["first"] * 3 + ["last"] * 3

    class Inspect:
        calls = 0

        def split(self, X, target, *, groups):
            self.calls += 1
            assert X is x and target is y and groups is keys
            return KFold(2).split(X)

    cv = Inspect()
    invalid = [dict(alphas=a) for a in ([], [[1.]], [-1.], [np.inf], np.array([1j]))]
    invalid.extend([dict(store_cv_results=True), dict(fit_intercept="yes")])
    if cls is rust.RidgeCV:
        invalid.append(dict(alpha_per_target=True))
    else:
        invalid.extend([dict(class_weight={3: -1.}), dict(class_weight={k: 0. for k in y}),
                        dict(class_weight={k: [1.] for k in y})])
        with pytest.raises(ValueError, match="one class"):
            cls(cv=cv).fit(x, [3] * len(y), groups=keys)
    for params in invalid:
        with pytest.raises(ValueError):
            cls(cv=cv, **params).fit(x, y, groups=keys)
    assert cv.calls == 0
    cls(alphas=[0., 1.], cv=cv).fit(x, y, groups=keys)
    assert cv.calls == 1


def data(n, p):
    rng = np.random.default_rng(473)
    x = rng.normal(size=(n, 2 * p))[:, ::2]
    x[np.abs(x) < .6] = 0.
    x[:, 2] = 2.5 * x[:, 1]
    y = np.column_stack((3 + 2 * x[:, 0] + .1 * rng.normal(size=n), rng.normal(size=n)))
    return x, y, rng.uniform(.1, 3., size=n)


@pytest.mark.parametrize("cv", [None, 4, KFold(4, shuffle=True, random_state=17)])
def test_ridge_cv_scalar_weight_scales_the_penalty_for_each_response(cv):
    x, y, _ = data(48, 6)
    # Multiplying the loss by four is equivalent to dividing alpha by four.
    grid = np.array([.5, 8., 128.])
    expected = ref.RidgeCV(alphas=grid / 4, cv=cv).fit(x, y)
    for design in (x, sparse.csc_matrix(x)):
        scalar = rust.RidgeCV(alphas=grid, cv=cv).fit(design, y, sample_weight=4.)
        vector = rust.RidgeCV(alphas=grid, cv=cv).fit(design, y, sample_weight=np.full(len(y), 4.))
        assert_array_equal(scalar.scores_, vector.scores_)
        assert_array_equal(scalar.predict(x), vector.predict(x))
        assert scalar.alpha_ == 4 * expected.alpha_
        assert_allclose(scalar.predict(x), expected.predict(x), rtol=0, atol=1e-10)


@pytest.mark.parametrize("outputs", [1, 2])
def test_ridge_cv_checks_queries_for_vector_and_matrix_targets(outputs, restore):
    x, y, w = data(48, 6)
    if outputs == 1:
        y = y[:, 0]
    model = rust.RidgeCV(cv=3)
    tags = get_tags(rust.Pipeline([("ridge", model)])).target_tags
    assert tags.single_output and tags.multi_output
    expected = ref.RidgeCV(cv=3).fit(x, y, sample_weight=w).predict(x)
    saved = restore(model.fit(x, y, sample_weight=w))
    bad = x.copy()
    bad[0, 1] = np.inf
    for rows in (np.asarray, sparse.csr_array):
        with pytest.raises(ValueError, match="5 features, but RidgeCV is expecting 6"):
            saved.predict(rows(x[:, :-1]))
        with pytest.raises(ValueError, match="Complex"):
            saved.predict(rows(x + 1j))
        with pytest.raises(ValueError, match="NaN|inf|finite"):
            saved.predict(rows(bad))
        assert_allclose(saved.predict(rows(x)), expected, rtol=0, atol=1e-10)
    with pytest.raises(ValueError, match="Reshape"):
        saved.predict(x[0])


@pytest.mark.parametrize("dims", [(301, 9), (15, 60)])
@pytest.mark.parametrize("intercept", [False, True])
@pytest.mark.parametrize("mode", ["single", "shared", "per_target"])
def test_weighted_ridge_and_deleted_errors(dims, intercept, mode):
    x, y, w = data(*dims)
    if mode == "single":
        y = y[:, 0]
    args = dict(alphas=(.15, 3., 85., 1800.), fit_intercept=intercept, cv=None,
                store_cv_results=True, alpha_per_target=mode == "per_target")
    expected = ref.RidgeCV(**args).fit(x, y, sample_weight=w)
    fixed = ref.Ridge(alpha=3., fit_intercept=intercept).fit(x, y, sample_weight=w)
    for design in [x, sparse.csr_matrix(x)]:
        model = rust.RidgeCV(**args).fit(design, y, sample_weight=w)
        assert clone(model).get_params() == args
        assert_allclose(model.alpha_, expected.alpha_)
        assert_allclose(model.best_score_, expected.best_score_, atol=1e-8)
        assert_allclose(model.cv_results_, expected.cv_results_, atol=2e-8)
        direct = rust.Ridge(alpha=3., fit_intercept=intercept).fit(design, y, sample_weight=w)
        for fit, control in [(model, expected), (direct, fixed)]:
            assert_allclose(fit.coef_, control.coef_, atol=2e-8)
            assert_allclose(fit.intercept_, control.intercept_, atol=2e-8)
            assert_allclose(fit.predict(design), control.predict(x), atol=1e-7)


@pytest.mark.parametrize("classes", [2, 3])
@pytest.mark.parametrize("cv", [None, 4])
@pytest.mark.parametrize("weights", [None, "balanced", {"green": 2.3}])
def test_ridge_class_weights_margins_and_folds(classes, cv, weights):
    x, y, w = data(141, 11)
    labels = np.where(y[:, 0] >= 3.3, "green", "blue")
    if classes == 3:
        labels[x[:, 3] > 1.] = "red"
    args = dict(class_weight=weights, fit_intercept=weights is not None)
    grid = dict(alphas=(.3, 7., 173.), cv=cv, store_cv_results=cv is None, **args)
    expected = ref.RidgeClassifierCV(**grid).fit(x, labels, sample_weight=w)
    fixed = ref.RidgeClassifier(**args).fit(x, labels, sample_weight=w)
    for design in [x, sparse.csc_array(x)]:
        fit = rust.RidgeClassifierCV(**grid).fit(design, labels, sample_weight=w)
        assert clone(fit).get_params() == grid
        assert_allclose(fit.alpha_, expected.alpha_)
        assert_allclose(fit.best_score_, expected.best_score_, atol=1e-9)
        if cv is None:
            assert_allclose(fit.cv_results_, expected.cv_results_, atol=1e-8)
        else:
            assert not hasattr(fit, "cv_results_")
        direct = rust.RidgeClassifier(**args).fit(design, labels, sample_weight=w)
        for model, control in [(fit, expected), (direct, fixed)]:
            assert_array_equal(model.classes_, control.classes_)
            assert_array_equal(model.predict(design), control.predict(x))
            assert_allclose(model.decision_function(design), control.decision_function(x), atol=1e-8)
            assert_allclose(model.coef_, np.atleast_2d(control.coef_), atol=1e-8)
            assert_allclose(model.intercept_, control.intercept_, atol=1e-8)


@pytest.mark.parametrize("alpha", [0., .002])
def test_unequal_contiguous_regression_folds_and_refit(alpha):
    x, y, w = data(57, 8)
    if alpha == 0:
        # Cholesky at zero penalty requires a full-rank reference design.
        x = np.delete(x, 2, axis=1)
    args = dict(alphas=(alpha, .01, 3., 740.), cv=5)
    expected = ref.RidgeCV(**args).fit(x, y, sample_weight=w)
    fit = rust.RidgeCV(store_cv_results=True).fit(x, y)
    assert fit.cv_results_.shape == (57, 2, 3)
    fit.set_params(**args, store_cv_results=False).fit(sparse.csr_array(x), y, sample_weight=w)
    assert not hasattr(fit, "cv_results_")
    assert_allclose(fit.alpha_, expected.alpha_)
    assert_allclose(fit.best_score_, expected.best_score_, atol=1e-9)
    assert_allclose(fit.predict(x), expected.predict(x), atol=1e-8)
    for invalid in [dict(cv=1), dict(alphas=[]), dict(alphas=[0.]), dict(cv=3, alpha_per_target=True)]:
        with pytest.raises(ValueError):
            rust.RidgeCV(**invalid).fit(x, y)


def test_zero_penalty_on_singular_folds_uses_minimum_norm():
    x, y, w = data(57, 8)
    scores = []
    for train, test in KFold(5).split(x):
        fit = ref.LinearRegression().fit(x[train], y[train], sample_weight=w[train])
        scores.append(r2_score(y[test], fit.predict(x[test]), sample_weight=w[test]))
    for design in [x, sparse.csr_array(x)]:
        model = rust.RidgeCV(alphas=[0.], cv=5).fit(design, y, sample_weight=w)
        assert_allclose(model.best_score_, np.mean(scores), atol=1e-9)
