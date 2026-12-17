"""Compare complete stratified paths and refits with scikit-learn."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone
from sklearn.exceptions import DataConversionWarning
from sklearn.linear_model import LogisticRegressionCV as Reference
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

import sklearn_rust as rust


def problem(multiclass):
    rng = np.random.default_rng(374)
    x = rng.normal(size=(159, 16))[:, ::2]
    x[abs(x) < .6] = 0.
    margins = x[:, 0] - .8 * x[:, 1] + rng.normal(size=len(x))
    y = np.where(margins > .35, "green", "blue")
    if multiclass:
        y[x[:, 3] + rng.normal(size=len(x)) > .9] = "red"
    return x, y, rng.uniform(.2, 3., len(x))


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("score", ["accuracy", "neg_log_loss"])
@pytest.mark.parametrize("refit", [False, True])
def test_logistic_validation(multi, score, refit):
    x, y, w = problem(multi)
    opts = dict(alphas=(50., 5., .5, .05), cv=4, scoring=score, refit=refit,
                max_iter=500, tol=1e-9, class_weight="balanced", fit_intercept=refit)
    ref = Reference(solver="lbfgs", **opts).fit(x, y, sample_weight=w)
    for design in [x, sparse.csr_array(x)]:
        model = rust.LogisticRegressionCV(**opts).fit(design, y, sample_weight=w)
        assert clone(model).get_params() == model.get_params()
        assert_allclose(model.alphas_, ref.alphas_)
        assert_allclose(model.alpha_, ref.alpha_)
        assert_allclose(model.scores_, ref.scores_, atol=3e-6)
        assert_allclose(model.coefs_paths_, ref.coefs_paths_, atol=2e-5)
        assert model.n_iter_.shape == ref.n_iter_.shape
        assert_allclose(model.coef_, ref.coef_, atol=1e-5)
        assert_allclose(model.intercept_, ref.intercept_, atol=1e-5)
        assert_allclose(model.predict_proba(design), ref.predict_proba(x), atol=1e-5)
        assert_array_equal(model.predict(design), ref.predict(x))
        if score == "neg_log_loss":
            expected = -log_loss(y, ref.predict_proba(x), sample_weight=w)
        else:
            expected = np.average(ref.predict(x) == y, weights=w)
        assert_allclose(model.score(design, y, sample_weight=w), expected, atol=1e-6)


def test_logistic_elastic_net_against_newton_coordinate_descent():
    x, y, w = problem(False)
    opts = dict(alphas=(16., 4., 1.), l1_ratios=(.25, .75, 1.), scoring="neg_log_loss",
                cv=3, max_iter=800, tol=1e-8)
    ref = Reference(solver="newton-cd", **opts).fit(x, y, sample_weight=w)
    model = rust.LogisticRegressionCV(**opts).fit(sparse.csr_matrix(x), y, sample_weight=w)
    assert_allclose(model.scores_, ref.scores_, atol=2e-5)
    assert_allclose(model.alpha_, ref.alpha_)
    assert_allclose(model.l1_ratio_, ref.l1_ratio_)
    assert_allclose(model.coef_, ref.coef_, atol=3e-5)
    assert_allclose(model.coefs_paths_, ref.coefs_paths_, atol=3e-5)


def test_log_grid_and_low_memory_fit():
    x, y, w = problem(False)
    m = rust.LogisticRegressionCV(alphas=5, cv=3, store_paths=False, parallel_folds=1)
    m.fit(x, y, sample_weight=w)
    assert_allclose(m.alphas_, np.logspace(4, -4, 5))
    assert m.coefs_paths_ is None and m.scores_.shape == (3, 1, 5)
    before = m.predict(x)
    with pytest.raises(ValueError):
        m.fit(x, y, sample_weight=np.zeros_like(w))
    assert_array_equal(m.predict(x), before)
    with pytest.raises(ValueError):
        m.score(x, ["unknown"] * len(x))


@pytest.mark.parametrize("rows", [np.asarray, sparse.csr_array])
@pytest.mark.parametrize("scoring", ["accuracy", "neg_log_loss"])
def test_grouped_column_target_uses_one_label_per_row(rows, scoring):
    x, y, w = problem(True)
    groups = np.arange(len(y)) // 7
    opts = dict(alphas=(3., .3), scoring=scoring, tol=1e-9, max_iter=500)
    folds = list(GroupKFold(3).split(x, y, groups))
    expected = Reference(cv=folds, solver="lbfgs", **opts).fit(x, y, sample_weight=w)
    model = rust.LogisticRegressionCV(cv=GroupKFold(3), **opts)
    with pytest.warns(DataConversionWarning, match="column-vector") as caught:
        model.fit(rows(x), y[:, None], sample_weight=w, groups=groups)
    assert len(caught) == 1
    assert_array_equal(model.classes_, expected.classes_)
    assert_allclose(model.scores_, expected.scores_, atol=3e-6)
    assert_allclose(model.score(rows(x), y[:, None], sample_weight=w),
                    expected.score(x, y, sample_weight=w), atol=1e-6)


@pytest.mark.parametrize("rows", [np.asarray, sparse.csc_matrix])
def test_bad_shapes_preserve_the_fitted_model_and_the_next_split(rows):
    x, y, _ = problem(False)
    folds = list(GroupKFold(3).split(x, y, np.arange(len(y)) // 8))
    model = rust.LogisticRegressionCV(cv=folds, alphas=[1.], scoring="accuracy").fit(rows(x), y)
    previous = model.decision_function(x)
    # A malformed refit must not exhaust a one-shot source of valid folds.
    model.set_params(cv=iter(folds))
    for design, target, message in [
        (x[0], y, "Reshape"), (rows(x[:0]), y, "one sample"),
        (rows(x[:, :0]), y, "0 feature"), (rows(x + 1j), y, "Complex"),
        (rows(x), None, "requires y"), (rows(x), y[:-1], "one label per row"),
        (rows(x), np.column_stack([y, y]), "one label per row"),
    ]:
        with pytest.raises(ValueError, match=message):
            model.fit(design, target)
    with pytest.raises(ValueError, match="1 features, but LogisticRegressionCV is expecting 8"):
        model.score(rows(x[:, :1]), y)
    assert_array_equal(model.decision_function(x), previous)
    assert_array_equal(model.fit(rows(x), y).decision_function(x), previous)


@pytest.mark.parametrize("rows", [np.asarray, sparse.csr_array])
def test_invalid_values_do_not_draw_external_folds(rows):
    x, y, w = problem(False)
    folds = iter(GroupKFold(3).split(x, y, np.arange(len(y)) // 8))
    model = rust.LogisticRegressionCV(cv=folds, alphas=[1.], scoring="accuracy")
    bad = x.copy()
    bad[1, 0] = np.nan
    complex_weights = np.array([np.complex128(1 + 2j)] * len(y), dtype=object)
    with pytest.raises(ValueError, match="Complex"):
        model.fit(rows(x), y, sample_weight=complex_weights)
    with pytest.raises(ValueError, match="Complex"):
        model.fit(rows(x), np.full(y.shape, 1j, dtype=object))
    with pytest.raises(ValueError, match="two classes"):
        model.fit(rows(x), np.zeros(len(y)))
    with pytest.raises(ValueError, match="finite"):
        model.fit(rows(bad), y)
    for invalid in (-w, w * np.nan, w * 0, w[:-1]):
        with pytest.raises(ValueError, match="weight"):
            model.fit(rows(x), y, sample_weight=invalid)
    assert model.fit(rows(x), y, sample_weight=w).scores_.shape == (3, 1, 1)


def test_scoring_distinguishes_adjacent_integer_keys_above_int64():
    x = [[1., 0.], [0., 2.], [3., 1.], [1., 3.]] * 4
    y = [2**63, 2**63 + 1, 0, 2**63 + 1] * 4
    model = rust.LogisticRegressionCV(cv=2, alphas=[1.], scoring="accuracy").fit(x, y)
    assert model.predict(x).tolist() == y
    assert model.score(x, y) == 1.
    assert model.score(x, [[v] for v in y]) == 1.
    assert model.score(x, [2**63] * len(x)) == .25


@pytest.mark.parametrize("scoring", ["accuracy", "neg_log_loss"])
@pytest.mark.parametrize("train,query", [(np.int64, np.uint64), (np.uint64, np.int64)])
def test_score_looks_up_the_actual_integer_key(scoring, train, query):
    x = sparse.csr_array([[-1.], [1.]] * 8)
    y = np.array([2**53, 2**53 + 1] * 8, dtype=train)
    model = rust.LogisticRegressionCV(cv=2, alphas=[1.], scoring=scoring).fit(x, y)
    weights = np.arange(1., 17.)
    for answers in (y, y[::-1]):
        expected = model.score(x, answers, sample_weight=weights)
        assert model.score(x, answers.astype(query), sample_weight=weights) == expected
    # A search between two even keys must not accept the odd key in the gap.
    model.fit(x, np.array([2**53, 2**53 + 2] * 8, dtype=train))
    with pytest.raises(ValueError, match="known labels"):
        model.score(x, y.astype(query))


def test_score_checks_the_matrix_and_weight_vector_before_casting():
    x, y, w = problem(False)
    model = rust.LogisticRegressionCV(cv=2, alphas=[1.], scoring="neg_log_loss").fit(x, y)
    for design in (x + 1j, sparse.csr_array(x + 1j)):
        with pytest.raises(ValueError, match="Complex"):
            model.score(design, y)
    for bad in (w + 1j, (w + 1j).astype(object), w[:, None], w[:-1], 2.):
        with pytest.raises(ValueError):
            model.score(x, y, sample_weight=bad)


@pytest.mark.parametrize("cls", [rust.LogisticRegressionCV, Reference])
def test_reusing_an_optimum_can_take_zero_steps(cls):
    x = [[-1.], [1.]] * 10
    y = [7, 41] * 10
    model = cls(cv=2, alphas=[1., 1.], scoring="accuracy").fit(x, y)
    assert (model.n_iter_[:, 0, 0] > 0).all()
    assert (model.n_iter_[:, 0, 1] == 0).all()
    assert_array_equal(model.coefs_paths_[:, 0, 0], model.coefs_paths_[:, 0, 1])
