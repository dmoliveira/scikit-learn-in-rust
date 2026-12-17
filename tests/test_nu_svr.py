"""Two fixed-mass blocks determine a learned epsilon tube."""
import pickle
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone, get_tags
from sklearn.exceptions import DataConversionWarning, NotFittedError

from sklearn_rust import GridSearchCV, NuSVR, Pipeline


X = np.array([[2.], [-1.], [0.], [1.]])
Y = 2. * X[:, 0]
W = np.array([0., .25, .5, 1.])


def test_free_support_on_each_edge_and_cancellation_at_full_nu():
    model = NuSVR(kernel="linear")
    with pytest.raises(NotFittedError):
        model.predict(X)
    with pytest.warns(DataConversionWarning, match="column-vector"):
        model.fit(sparse.csc_array(X), Y[:, None], sample_weight=W)
    assert_array_equal(model.support_, [1, 2, 3])
    # Each block holds 7/16. The row at -1 can supply just 4/16.
    assert_array_equal(model.dual_coef_.toarray(), [[-4/16, -3/16, 7/16]])
    assert_array_equal(model.coef_.toarray(), [[11/16]])
    residual = Y - model.predict(X)
    assert model.epsilon_ == model.intercept_[0] == 21/32
    assert_array_equal(residual[2:], [-model.epsilon_, model.epsilon_])
    assert residual[1] < -model.epsilon_
    assert model.fit_status_ == 0 and model.n_iter_ == 2

    # At nu=1 the blocks hold 7/8 each, but 1/8 cancels at x=1.
    model.set_params(nu=1.).fit(X, Y, W)
    assert_array_equal(model.dual_coef_, [[-.25, -.5, .75]])
    assert model.epsilon_ == 0.
    assert_array_equal(model.predict(X), [3., 0., 1., 2.])
    assert clone(model).get_params() == model.get_params()


@pytest.mark.parametrize("sign", [-1., 1.])
def test_translated_targets_keep_the_learned_radius_and_line(sign, restore):
    b = 2.**52
    x = sparse.csr_array([[0.], [2.]])
    model = NuSVR(kernel="linear", C=.25, nu=.5).fit(x, sign * np.array([b - 1, b + 3]))
    # Each side has mass 1/8. The slope magnitude is 2/8, so the
    # residual gap is 4 - 2/4 = 3.5. The exact intercept is ±(b + .75).
    for fit in (model, restore(model)):
        assert fit.epsilon_ == 1.75
        assert fit.intercept_[0] == sign * (b + 1)
        assert_array_equal(fit.predict([[0.], [2.], [10.]]), sign * np.array([b + 1, b + 1, b + 3]))


def test_saturated_blocks_use_both_edge_midpoints():
    # Ten penalties of .75 at nu=.2 give exactly .75 per side in the
    # reference reduction. One ulp less leaves both endpoints free.
    # The zero feature gives an upper interval [64,81] and lower [0,1].
    x = np.zeros((10, 1))
    y = np.arange(10.) ** 2
    model = NuSVR(kernel="linear", nu=.2, C=.75).fit(x, y)
    assert_array_equal(model.support_, [0, 9])
    assert_array_equal(model.dual_coef_, [[-.75, .75]])
    assert model.intercept_[0] == 36.5
    assert model.epsilon_ == 36.


@pytest.mark.parametrize("kernel", ["linear", "poly"])
def test_unlimited_and_zero_update_budgets(kernel):
    x = np.arange(-1., 3.)[:, None]
    y = 2. * x[:, 0]
    model = NuSVR(kernel=kernel, degree=1, gamma=1.).fit(x, y)
    assert model.n_iter_ == 1 and model.fit_status_ == 0
    assert_allclose(model.predict(x), y, atol=1e-15, rtol=0.)
    with pytest.warns(RuntimeWarning, match="terminated early"):
        model.set_params(max_iter=0).fit(x, y)
    assert model.n_iter_ == 0 and model.fit_status_ == 1
    assert model.support_.size == 0 and model.violation_ == 6.
    assert_array_equal(model.predict(x), np.zeros(4))


def test_failed_refit_does_not_replace_the_tube_or_training_columns(restore):
    gram = X @ X.T
    model = NuSVR(kernel="precomputed").fit(gram, Y, W)
    assert get_tags(model).input_tags.pairwise and not get_tags(model).input_tags.sparse
    assert model.support_vectors_.shape == (0, 0)
    assert_array_equal(model.support_, [1, 2, 3])
    for nu in (0., -1., 1.01, np.nan, np.inf, 1j):
        with pytest.raises(ValueError, match="nu"):
            model.set_params(nu=nu).fit(gram, Y, W)
    model.set_params(nu=.5)
    for w in (W[:-1], -W, np.zeros(4), 1j * W, np.inf):
        with pytest.raises(ValueError):
            model.fit(gram, Y, w)
    with pytest.raises(ValueError, match="Sparse precomputed"):
        model.fit(sparse.csr_matrix(gram), Y, W)
    with warnings.catch_warnings(), pytest.raises(RuntimeWarning, match="terminated early"):
        warnings.simplefilter("error")
        model.set_params(kernel="rbf", max_iter=0).fit(X, -Y)
    saved = restore(model)
    assert saved.epsilon_ == 21/32
    assert_array_equal(saved.predict(gram), np.array([65., -1., 21., 43.]) / 32)
    with pytest.raises(ValueError, match="features"):
        saved.predict(gram[:, saved.support_])
    with pytest.raises(ValueError, match="Sparse precomputed"):
        saved.predict(sparse.csc_array(gram))


@pytest.mark.parametrize("kernel", ["linear", "precomputed"])
@pytest.mark.parametrize("unused", [0, 3, 5])
def test_nested_search_preserves_the_validation_and_refit_columns(kernel, unused, restore):
    # Put the unused row first, last in training, or last in the refit.
    # A compressed ID can change the winner, or only the refit.
    order = np.insert(np.arange(1, 6), unused, 0)
    x = np.vstack((X, [[-2.], [2.]]))[order]
    y = np.r_[Y, -2., 2.][order]
    weights = np.r_[W, 1., 2.][order]
    train, test = np.flatnonzero(order < 4), np.flatnonzero(order >= 4)
    rows = x @ x.T if kernel == "precomputed" else sparse.csr_array(x)
    pipe = Pipeline([("reg", NuSVR(kernel=kernel))])
    grid = GridSearchCV(pipe, {"reg__nu": [.125, .25, .5, .75, 1.]}, cv=[(train, test)])
    grid.fit(rows, y, reg__sample_weight=weights)
    # At nu=3/4 the validation line is (58x + 35)/64. The errors
    # -47/64 and -23/64 give 1 - (47² + 23²)/(8 * 64²).
    assert_array_equal(grid.cv_results_["mean_test_score"],
                       [399/1024, 175/256, 3255/4096, 15015/16384, .75])
    assert grid.best_params_ == {"reg__nu": .75}
    loaded = restore(grid)
    fit = loaded.best_estimator_.named_steps["reg"]
    assert fit.epsilon_ == 0. and fit.shape_fit_ == rows.shape
    assert unused not in fit.support_
    assert_array_equal(loaded.predict(rows[test]), [-2., 2.])


def test_initial_cancellation_keeps_a_constant_target_on_wide_rows(restore):
    width = 2**32 + 7
    rows = sparse.csr_matrix((1e10 * X[:, 0], (np.arange(4), [width-1] * 4)), shape=(4, width))
    model = NuSVR(kernel="linear").fit(rows, [3.] * 4)
    assert len(pickle.dumps(model)) < 32_768
    fit = restore(model)
    assert fit.n_iter_ == 0 and fit.epsilon_ == 0.
    assert fit.coef_.nnz == 0 and fit.coef_.shape == (1, width)
    assert fit.support_vectors_.shape == (0, width)
    assert fit.dual_coef_.shape == (1, 0)
    assert_array_equal(fit.n_support_, [0])
    assert_array_equal(fit.predict(rows), [3.] * 4)
