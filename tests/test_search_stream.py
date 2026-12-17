"""Compare position draws and the *next* use of a shared RandomState."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import uniform
from sklearn.base import BaseEstimator
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterSampler, RandomizedSearchCV

import sklearn_rust as rust
from sklearn_rust.model_selection import _parameter_samples


def _warm():
    rng = np.random.RandomState(218)
    rng.normal()  # Leave a cached Gaussian and a nonzero position in the state.
    return rng


def _same_next_draws(actual, expected):
    assert_array_equal(actual.normal(size=5), expected.normal(size=5))
    assert_array_equal(actual.randint(2**31, size=5), expected.randint(2**31, size=5))


@pytest.mark.parametrize("size,draws", [
    (1_000_000, 3), (300, 3), (9, 5), (100, 99), (7, 7),
])
def test_finite_shared_stream_tracks_each_sampling_regime(size, draws):
    space = {"alpha": range(1, size + 1)}
    expected, actual = _warm(), _warm()
    for _ in range(2):
        reference = list(ParameterSampler(space, draws, random_state=expected))
        assert list(_parameter_samples(space, draws, actual)) == reference
        _same_next_draws(actual, expected)


@pytest.mark.parametrize("alphas", [[.1, 1., 3., 4., 5.], uniform(.1, 3.)])
def test_unseeded_search_uses_the_global_stream_in_place(alphas):
    space = {"alpha": alphas, "fit_intercept": [True, False]}
    old = np.random.get_state()
    try:
        expected = _warm()
        np.random.set_state(expected.get_state())
        reference = list(ParameterSampler(space, 4, random_state=expected))
        assert list(_parameter_samples(space, 4, None)) == reference
        _same_next_draws(np.random, expected)
    finally:
        np.random.set_state(old)


def test_custom_distribution_consumes_the_callers_stream_in_sorted_key_order():
    class Average:
        def __init__(self, expected):
            self.expected = expected

        def rvs(self, random_state):
            assert random_state is self.expected
            return random_state.uniform(size=3).mean()

    def space(rng):
        return {"fit_intercept": [False, True], "alpha": Average(rng)}

    expected, actual = _warm(), _warm()
    reference = list(ParameterSampler(space(expected), 5, random_state=expected))
    assert list(_parameter_samples(space(actual), 5, actual)) == reference
    _same_next_draws(actual, expected)


def test_mutable_draw_is_captured_before_a_second_key_or_candidate_reuses_it():
    class Shared:
        def __init__(self):
            self.buffer = np.empty(1, dtype=np.int64)

        def rvs(self, random_state):
            self.buffer[0] = random_state.randint(100)
            return self.buffer

    class Pair(BaseEstimator):
        def __init__(self, a=None, b=None):
            self.a, self.b = a, b

        def fit(self, x, y):
            return self

        def score(self, x, y):
            return 100 * self.a[0] + self.b[0]

    expected, actual = _warm(), _warm()
    pairs = []
    for _ in range(7):
        expected.randint(1)  # choice of dictionary
        pairs.append([expected.randint(100), expected.randint(100)])
    dist = Shared()
    model = rust.RandomizedSearchCV(Pair(), {"b": dist, "a": dist}, n_iter=len(pairs),
                                    cv=2, random_state=actual).fit(np.arange(8)[:, None], np.arange(8))
    dist.buffer[:] = -1
    _same_next_draws(actual, expected)
    scores = [100 * a + b for a, b in pairs]
    assert_array_equal(model.cv_results_["mean_test_score"], scores)
    assert model.best_index_ == np.argmax(scores)
    assert model.best_estimator_.score(None, None) == max(scores)
    for i, pair in enumerate(pairs):
        for key, value in zip(("a", "b"), pair):
            assert_array_equal(model.cv_results_["params"][i][key], [value])
            assert_array_equal(model.cv_results_["param_" + key][i], [value])


def test_invalid_grid_does_not_advance_a_supplied_stream():
    expected, actual = _warm(), _warm()
    with pytest.raises(ValueError, match="empty"):
        list(_parameter_samples([{"alpha": uniform()}, {"alpha": []}], 5, actual))
    _same_next_draws(actual, expected)


@pytest.mark.parametrize("shared", [True, False])
def test_distribution_candidates_and_refit_follow_one_stream(shared):
    x = np.random.default_rng(218).normal(size=(41, 3))
    y = 2. + x[:, 1] - x[:, 2]
    query = np.random.default_rng(219).normal(size=(7, 3))
    space = [{"fit_intercept": [True, False], "alpha": uniform(.1, 3.)},
             {"alpha": [2., 4.]}]
    expected, actual = (_warm(), _warm()) if shared else (218, 218)
    ref = RandomizedSearchCV(Ridge(), space, n_iter=8, cv=3, random_state=expected).fit(x, y)
    model = rust.RandomizedSearchCV(rust.Ridge(), space, n_iter=8, cv=3, random_state=actual).fit(x, y)
    assert model.cv_results_["params"] == ref.cv_results_["params"]
    assert_allclose(model.cv_results_["mean_test_score"], ref.cv_results_["mean_test_score"], atol=1e-12)
    assert model.best_params_ == ref.best_params_
    assert_allclose(model.predict(query), ref.predict(query), atol=1e-12)
    if shared:
        _same_next_draws(actual, expected)
