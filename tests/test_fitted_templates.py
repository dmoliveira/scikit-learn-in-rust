"""A template supplies settings. Only an explicit freeze reuses predictions."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal

import sklearn_rust as rust


X = np.random.default_rng(161).normal(size=(36, 4))
Y = 2. * X[:, 0] - X[:, 2]
QUERY = np.random.default_rng(162).normal(size=(9, 4))


def _pipeline():
    return rust.Pipeline([("scale", rust.StandardScaler()), ("line", rust.Ridge())])


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_search_clones_a_fitted_pipeline_for_every_fold_and_refit(kind):
    def search(template):
        opts = {} if kind == "GridSearchCV" else dict(n_iter=3, random_state=0)
        grid = {"line__alpha": [.01, 1., 10.]}
        return getattr(rust, kind)(template, grid, cv=5, **opts).fit(X, Y)

    pipe = _pipeline().fit(X + 2., -Y)
    before = pipe.predict(QUERY)
    fitted, control = search(pipe), search(_pipeline())
    assert fitted.best_params_ == control.best_params_
    assert_array_equal(fitted.cv_results_["mean_test_score"], control.cv_results_["mean_test_score"])
    assert_array_equal(fitted.predict(QUERY), control.predict(QUERY))
    assert_array_equal(pipe.predict(QUERY), before)
    assert fitted.best_estimator_.named_steps["scale"] is not pipe.named_steps["scale"]


def test_search_step_replacements_do_not_train_the_parameter_grid():
    line = rust.Ridge(alpha=.25).fit(X, -Y)
    before = line.predict(QUERY)
    search = rust.GridSearchCV(_pipeline(), {"line": [line]}, cv=3).fit(X, Y)
    assert_array_equal(line.predict(QUERY), before)
    assert search.best_params_["line"] is line
    assert search.cv_results_["param_line"][0] is line
    assert search.best_estimator_.named_steps["line"] is not line
    expected = _pipeline().set_params(line__alpha=.25).fit(X, Y)
    assert_array_equal(search.predict(QUERY), expected.predict(QUERY))


@pytest.mark.parametrize("wrap", [
    rust.SelectFromModel,
    lambda est: rust.SequentialFeatureSelector(est, n_features_to_select=2, cv=3),
], ids=["importance", "sequential"])
def test_selection_uses_the_new_targets_only(wrap):
    template = rust.Ridge(alpha=.25).fit(X, X[:, 1])
    before = template.predict(QUERY)
    actual = wrap(template).fit(X, Y)
    assert_array_equal(actual.get_support(indices=True), [0, 2])
    assert_array_equal(template.predict(QUERY), before)


def test_multioutput_regression_refits_each_column_unless_frozen():
    targets = np.c_[Y, -Y]
    line = rust.Ridge(alpha=2.).fit(X, 3. * Y)
    before = line.predict(QUERY)
    model = rust.MultiOutputRegressor(line).fit(X, targets)
    assert model.estimators_[0] is not model.estimators_[1]
    expected = [rust.Ridge(alpha=2.).fit(X, col).predict(QUERY) for col in targets.T]
    assert_array_equal(model.predict(QUERY), np.column_stack(expected))
    locked = rust.MultiOutputRegressor(rust.FrozenEstimator(line)).fit(X, targets)
    assert_array_equal(locked.predict(QUERY), np.c_[before, before])
    assert_array_equal(line.predict(QUERY), before)


@pytest.mark.parametrize("wrap, labels", [
    (rust.MultiOutputClassifier, np.c_[Y > 0., X[:, 1] > 0.]),
    (rust.OneVsRestClassifier, np.digitize(Y, [-1., 1.])),
    (lambda est: rust.TunedThresholdClassifierCV(est, cv=3, thresholds=[.3, .5, .7]), Y > 0.),
], ids=["multioutput", "one_vs_rest", "threshold"])
def test_classification_templates_keep_their_probabilities(wrap, labels):
    template = rust.LogisticRegression(alpha=.25).fit(X, Y < 0.)
    before = template.predict_proba(QUERY)
    fit = wrap(template).fit(X, labels)
    control = wrap(rust.LogisticRegression(alpha=.25)).fit(X, labels)
    assert_array_equal(fit.predict(QUERY), control.predict(QUERY))
    assert_array_equal(fit.predict_proba(QUERY), control.predict_proba(QUERY))
    assert_array_equal(template.predict_proba(QUERY), before)


def test_rejected_one_vs_rest_refit_preserves_the_original_class_names():
    labels = np.digitize(Y, [-1., 1.])
    model = rust.OneVsRestClassifier(rust.LogisticRegression()).fit(X, labels)
    before = model.predict(QUERY)
    with pytest.raises(ValueError):
        model.fit(X[:-1], labels + 100)
    assert_array_equal(model.predict(QUERY), before)
    model.set_params(estimator__C=0.)
    with pytest.raises(ValueError):
        model.fit(X, labels + 100)
    assert_array_equal(model.predict(QUERY), before)


@pytest.mark.parametrize("wrap, estimator, labels", [
    (rust.MultiOutputRegressor, rust.Ridge(), np.c_[Y, -Y]),
    (rust.MultiOutputClassifier, rust.LogisticRegression(), np.c_[Y > 0., X[:, 1] > 0.]),
])
def test_empty_refit_cannot_erase_output_models(wrap, estimator, labels):
    model = wrap(estimator).fit(X, labels)
    before = model.predict(QUERY)
    with pytest.raises(ValueError):
        model.fit(X, labels[:, :0])
    assert_array_equal(model.predict(QUERY), before)
