"""A search result should explain the winning row, even without a refit."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import model_selection as ref
from sklearn.linear_model import Ridge

import sklearn_rust as rust


X = np.random.default_rng(227).normal(size=(53, 4))
Y = 2. + 3. * X[:, 0] - X[:, 2] + np.random.default_rng(228).normal(size=len(X))


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("refit", [True, False])
def test_each_result_row_matches_the_grid_and_ordered_time_splits(kind, refit):
    grid = [{"alpha": [.1, 1., 100.]}, {"fit_intercept": [False]}]
    opts = {} if kind == "GridSearchCV" else dict(n_iter=4, random_state=7)
    folds = list(ref.TimeSeriesSplit(4, gap=3).split(X))[::-1]
    expected = getattr(ref, kind)(Ridge(), grid, cv=folds, refit=refit, **opts).fit(X, Y)
    actual = getattr(rust, kind)(rust.Ridge(), grid, cv=iter(folds), refit=refit, **opts).fit(X, Y)
    result, control = actual.cv_results_, expected.cv_results_
    assert result.keys() == control.keys()
    assert result["params"] == control["params"]
    assert actual.n_splits_ == expected.n_splits_ == 4
    assert actual.best_index_ == expected.best_index_
    assert actual.best_params_ == result["params"][actual.best_index_]
    assert actual.best_score_ == result["mean_test_score"][actual.best_index_]
    for key, values in result.items():
        if key == "params":
            continue
        assert values.shape == control[key].shape
        assert values.dtype == control[key].dtype
        if key.startswith("param_"):
            assert_array_equal(values.mask, control[key].mask)
            assert_array_equal(values.compressed(), control[key].compressed())
        elif key.endswith("_time"):
            assert np.all(np.isfinite(values) & (values >= 0))
        else:
            assert_allclose(values, control[key], rtol=0, atol=1e-12)
    assert hasattr(actual, "refit_time_") == refit
    if refit:
        assert np.isfinite(actual.refit_time_) and actual.refit_time_ >= 0
        actual.set_params(cv=3, refit=False).fit(X, Y)
        assert not hasattr(actual, "refit_time_")
        assert actual.n_splits_ == 3
        assert "split3_test_score" not in actual.cv_results_


def test_unsorted_grid_cannot_change_the_first_best_candidate():
    class Tie(Ridge):
        def score(self, x, y):
            return float(self.fit_intercept == (self.alpha == 1.))

    grid = {"fit_intercept": [True, False], "alpha": [.1, 1.]}
    expected = ref.GridSearchCV(Tie(), grid, cv=3).fit(X, Y)
    actual = rust.GridSearchCV(Tie(), grid, cv=3).fit(X, Y)
    assert actual.best_params_ == expected.best_params_ == {"alpha": .1, "fit_intercept": False}
    assert actual.cv_results_["params"] == list(ref.ParameterGrid(grid))
    assert actual.best_index_ == 1
    assert_allclose(actual.predict(X[:4]), expected.predict(X[:4]))


@pytest.mark.parametrize("labels", [["x", "longer"], [[1], [2, 3]], [(1, 2), (3, 4)]])
def test_parameter_cells_can_hold_whole_sequences(labels):
    class LabeledRidge(Ridge):
        def __init__(self, label=None):
            self.label = label
            super().__init__()

    grid = [{"label": labels}, {}]
    expected = ref.GridSearchCV(LabeledRidge(), grid, cv=3).fit(X, Y)
    actual = rust.GridSearchCV(LabeledRidge(), grid, cv=3).fit(X, Y)
    values = actual.cv_results_["param_label"]
    assert values.shape == (3,) and values.dtype == object
    assert_array_equal(values.mask, [False, False, True])
    assert values.tolist() == expected.cv_results_["param_label"].tolist()


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_undefined_scores_refit_first_ranked_candidate(kind):
    class Undefined(Ridge):
        def score(self, x, y):
            return np.nan

    grid = {"alpha": [3., .1]}
    opts = {} if kind == "GridSearchCV" else dict(n_iter=2, random_state=7)
    with pytest.warns(UserWarning, match="non-finite"):
        expected = getattr(ref, kind)(Undefined(), grid, cv=3, **opts).fit(X, Y)
    with pytest.warns(UserWarning, match="non-finite"):
        actual = getattr(rust, kind)(Undefined(), grid, cv=3, **opts).fit(X, Y)
    assert actual.best_index_ == expected.best_index_ == 0
    assert actual.best_params_ == expected.best_params_
    assert np.isnan(actual.best_score_)
    assert_array_equal(actual.cv_results_["rank_test_score"], [1, 1])
    assert_allclose(actual.predict(X[:4]), expected.predict(X[:4]))


@pytest.mark.parametrize("invalid", [[], {"alpha": []}, [{"alpha": [2.]}, {"alpha": []}]])
def test_empty_grid_rejected_before_any_fit_or_loss_of_results(invalid):
    class NoExtraFit(Ridge):
        def fit(self, x, y):
            if np.any(y > 100.):
                raise AssertionError("validated the grid too late")
            return super().fit(x, y)

    search = rust.GridSearchCV(NoExtraFit(), {}, cv=3, refit=False).fit(X, Y)
    results = search.cv_results_
    with pytest.raises(ValueError):
        search.set_params(param_grid=invalid).fit(X, Y + 200.)
    assert search.cv_results_ is results
