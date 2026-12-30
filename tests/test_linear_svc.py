"""Linear classification: row costs, one-vs-rest margins and exact ties."""
import sys
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone, get_tags
from sklearn.exceptions import DataConversionWarning
from sklearn.svm import LinearSVC as Reference

from sklearn_rust import LinearSVC, _native


@pytest.mark.parametrize("rows", [sparse.csr_matrix, sparse.csr_array])
@pytest.mark.parametrize("labels, planes", [([1, 1, 2], 1), ([1, 2, 3], 3)])
def test_oversized_sparse_refit_keeps_the_previous_margins(rows, labels, planes):
    x = rows([[-1.], [0.], [1.]])
    model = LinearSVC().fit(x, labels)
    before = model.decision_function(x)
    with pytest.raises(ValueError, match="linear SVM workspace"):
        model.fit(rows((3, sys.maxsize // 8 // planes + 1)), labels, sample_weight=[1., 2., 1.])
    assert model.n_features_in_ == 1
    assert_array_equal(model.decision_function(x), before)


@pytest.mark.parametrize("loss", ["hinge", "squared_hinge"])
def test_balancing_uses_weighted_class_mass_only_on_the_positive_side_of_ovr(loss):
    x = sparse.csr_array(np.eye(6))
    y = np.array([9, 9, 9, 6, 6, 2])
    w = np.array([0., 1., 2., 3., 4., 5.])
    # Total mass 15, split 5 / 7 / 3 in sorted class order. With unit
    # indicator features each coefficient solves a separate 1D problem.
    positive = y == np.array([[2], [6], [9]])
    costs = .125 * w * np.where(positive, [[1.], [5/7], [5/3]], 1.)
    magnitude = np.minimum(costs, 1.) if loss == "hinge" else 2 * costs / (1 + 2 * costs)
    expected = np.where(positive, magnitude, -magnitude)
    opts = dict(C=.125, dual=True, fit_intercept=False, class_weight="balanced", loss=loss)
    for model in (LinearSVC(**opts), Reference(**opts, random_state=42)):
        model.fit(x, y, sample_weight=w)
        assert_array_equal(model.classes_, [2, 6, 9])
        assert_allclose(model.coef_, expected, atol=1e-14, rtol=0.)
        assert_array_equal(model.predict(x), [2, 9, 9, 6, 6, 2])


@pytest.mark.parametrize("loss", ["hinge", "squared_hinge"])
@pytest.mark.parametrize("count", [2, 3])
def test_both_layouts_keep_weighted_decisions_and_class_order(loss, count, restore):
    rng = np.random.default_rng(162)
    x = rng.uniform(-1., 1., size=(70, 26))[:, ::2]
    x[abs(x) < .55] = 0.
    labels = np.array(["sky", "sea", "ash"][:count])[np.arange(70) % count]
    w = rng.uniform(.25, 2., 112)[::-2]
    w[::7] = 0.
    opts = dict(loss=loss, dual=True, class_weight={"sky": 1.75, "sea": .625},
                intercept_scaling=1.25, C=.15, tol=1e-9, max_iter=20_000)
    ref = Reference(random_state=42, **opts).fit(x[:56], labels[:56], w)
    dense = LinearSVC(**opts).fit(x[:56], labels[:56], w)
    assert get_tags(dense).input_tags.sparse
    assert dense.converged_ and dense.violation_ <= dense.tol
    assert_array_equal(dense.classes_, ref.classes_)
    assert_allclose(dense.coef_, ref.coef_, atol=1e-7)
    assert_allclose(dense.intercept_, ref.intercept_, atol=1e-7)
    query = x[56:]
    margins = dense.decision_function(query)
    assert_allclose(margins, ref.decision_function(query), atol=1e-7)
    compact = clone(dense).fit(sparse.csc_matrix(x[:56]), labels[:56], w)
    saved = restore(compact)
    compact.set_params(C=.01).fit(x[:56], labels[1:57])
    assert_array_equal(saved.coef_, dense.coef_)
    assert_array_equal(saved.intercept_, dense.intercept_)
    assert (saved.n_iter_, saved.violation_) == (dense.n_iter_, dense.violation_)
    for rows in [query, sparse.csr_array(query)]:
        assert_array_equal(saved.decision_function(rows), margins)
        assert_array_equal(saved.predict(rows), ref.predict(query))
        assert saved.score(rows, labels[56:], w[:14]) == pytest.approx(ref.score(query, labels[56:], w[:14]))


def test_wide_ids_and_zero_margins_choose_the_first_class():
    x = sparse.csr_matrix([[1.], [-1.], [2.**550]])
    low, high = 2**63, 2**63 + 1
    model = LinearSVC(loss="hinge", fit_intercept=False, class_weight={low: .5, high: 2.})
    with pytest.warns(DataConversionWarning, match="column-vector"):
        model.fit(x, [[high], [low], [low]], sample_weight=[.25, .25, 0.])
    assert_array_equal(model.classes_, np.array([low, high], dtype=np.uint64))
    assert_array_equal(model.coef_, [[.625]])
    assert_array_equal(model.predict([[0.], [1.]]), np.array([low, high], dtype=np.uint64))
    assert model.score([[0.], [1.]], [high, high]) == .5


def test_primal_scores_accumulate_in_solver_order_even_after_reload(restore):
    x = np.zeros((2, 512))
    x[0, ::2] = x[1, 1::2] = 1.
    model = restore(LinearSVC(loss="hinge", fit_intercept=False).fit(x, [3, 9]))
    query = np.zeros((9, 512))
    query[0, [0, 256, 511]] = [-2.**63, 2.**63, 256.]
    for rows in [query, sparse.csr_array(query)]:
        assert_array_equal(model.decision_function(rows), [1.] + [0.] * 8)
        assert_array_equal(model.predict(rows), [9] + [3] * 8)


def test_sparse_scoring_never_expands_the_design_or_merges_the_callers_duplicates():
    class SparseOnly(sparse.csr_matrix):
        def toarray(self, *args, **kwargs):
            raise AssertionError("expanded the design")

    p = 65_537
    x = SparseOnly(([1., 1., -2., 0.], [p - 1, p - 1, p - 1, 3], [0, 2, 3, 4, 4]), shape=(4, p))
    model = LinearSVC(loss="hinge", fit_intercept=False).fit(x, ["z", "a", "z", "a"], .25)
    assert_array_equal(np.flatnonzero(model.coef_), [p - 1])
    assert_array_equal(model.decision_function(x), [1., -1., 0., 0.])
    assert_array_equal(model.predict(x), ["z", "a", "a", "a"])
    assert x.nnz == 4 and not x.has_canonical_format


def test_iteration_warning_and_failed_updates_preserve_the_previous_fit():
    x = sparse.csc_array([[1.], [2.], [3.]])
    y = [3, 9, 3]
    model = LinearSVC(max_iter=1, fit_intercept=False)
    with pytest.warns(RuntimeWarning, match="max_iter"):
        model.fit(x, y)
    assert model.n_iter_ == 1 and not model.converged_ and model.violation_ > model.tol
    before = model.decision_function(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning):
            model.fit(x, ["red", "blue", "red"])
    for w in ([-1., 2., 1.], [1., 0., 1.], [0., 0., 0.], [1., np.inf, 1.], [1j, 1., 1.], [1.], [[1.]]):
        with pytest.raises(ValueError):
            model.fit(x, y, w)
    for factors in ({3: 0.}, {3: -1.}, {3: 0., 9: 0.}, {9: np.nan}, {3: np.complex128(2+1j)}, {"unknown": 1.}):
        with pytest.raises(ValueError):
            model.set_params(class_weight=factors).fit(x, y)
    model.set_params(class_weight="balanced")
    for w in ([1., 0., 1.], [0., 0., 0.]):
        with pytest.raises(ValueError, match="positive"):
            model.fit(x, y, w)
    for bad in ([[1., 2.]], x * np.nan, x * 1j):
        with pytest.raises(ValueError):
            model.predict(bad)
    assert_array_equal(model.classes_, [3, 9])
    assert_array_equal(model.decision_function(x), before)


@pytest.mark.parametrize("opts", [
    dict(loss="hinge", dual=False), dict(loss="hinge", penalty="l1"),
    dict(penalty="l1", dual=True), dict(loss="other"), dict(penalty="other"),
    dict(dual="other"), dict(multi_class="other"),
])
def test_incompatible_solver_options_are_rejected(opts):
    with pytest.raises(ValueError):
        LinearSVC(**opts).fit([[1.], [-1.]], [1, 2])


def test_invalid_solver_parameters_cannot_change_the_fitted_boundary():
    x = [[-1.], [1.]]
    model = LinearSVC().fit(x, [3, 9])
    # float(np.complex128(...)) drops the imaginary part with only a warning.
    for name in ("C", "tol", "intercept_scaling", "fit_intercept"):
        value = "off" if name == "fit_intercept" else np.complex128(.5 + 1j)
        original = getattr(model, name)
        with pytest.raises(ValueError, match=name):
            model.set_params(**{name: value}).fit(x, [9, 3])
        model.set_params(**{name: original})
    with pytest.raises(ValueError, match="intercept_scaling"):
        model.set_params(fit_intercept=False, intercept_scaling=-1.).fit(x, [9, 3])
    assert_array_equal(model.predict(x), [3, 9])


@pytest.mark.parametrize("opts", [dict(penalty="l1"), dict(multi_class="crammer_singer")])
def test_dense_only_solvers_keep_their_training_limits_and_share_the_predictor(opts, restore):
    x = np.array([[0., 1.], [0., -1.], [1., 0.], [-1., 0.]])
    y = ["a", "z", "a", "z"]
    model = LinearSVC(fit_intercept=False, **opts)
    assert not get_tags(model).input_tags.sparse
    if not hasattr(_native, "FerroSvc"):
        with pytest.raises(RuntimeError, match="requires the 'full' feature"):
            model.fit(x, y)
        return
    model.fit(x, y)
    with pytest.raises(ValueError, match="sparse"):
        model.fit(sparse.csr_matrix(x), y)
    with pytest.raises(ValueError, match="sample_weight"):
        model.fit(x, y, np.ones(4))
    saved = restore(model)
    query = sparse.csr_matrix([[0., 0.], [1., 0.], [0., -1.]])
    assert_array_equal(saved.predict(query), ["a", "a", "z"])
    assert_array_equal(saved.decision_function(query), model.decision_function(query.toarray()))
    model.set_params(penalty="l2", multi_class="ovr").fit(query, ["a", "a", "z"])
    assert get_tags(model).input_tags.sparse and model.converged_
    model.set_params(**opts).fit(x, y)
    assert model.violation_ is None and model.converged_ is None
