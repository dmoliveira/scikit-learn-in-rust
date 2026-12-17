"""A template supplies settings. Only an explicit freeze reuses predictions."""
from itertools import permutations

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


@pytest.mark.parametrize("kind", [rust.GridSearchCV, rust.RandomizedSearchCV])
def test_search_replaces_nested_steps_before_setting_their_parameters(kind):
    # Grid search emits ascending keys; the finite sampler decodes in reverse.
    # The old, intermediate and replacement pipelines have different names.
    line = rust.Ridge(alpha=16.).fit(X, -Y)
    before = line.predict(QUERY)
    steps = [["scale", rust.StandardScaler()], ("line", "passthrough")]
    middle = rust.Pipeline([("unused", rust.Ridge())])
    grid = {"model__line__alpha": [.25, 10.], "model__line": [line],
            "model__steps": [steps], "model": [middle]}
    opts = {} if kind is rust.GridSearchCV else dict(n_iter=2, random_state=0)
    source = rust.Pipeline([("model", rust.Ridge())])
    fit = kind(source, grid, cv=3, **opts).fit(X, Y)
    control = rust.GridSearchCV(_pipeline(), {"line__alpha": [.25, 10.]}, cv=3).fit(X, Y)
    assert_array_equal(fit.cv_results_["mean_test_score"], control.cv_results_["mean_test_score"])
    assert_array_equal(fit.predict(QUERY), control.predict(QUERY))
    assert fit.best_params_["model__line"] is line
    assert fit.best_params_["model__steps"] is steps
    assert fit.best_estimator_.get_params()["model__line__alpha"] == control.best_params_["line__alpha"]
    assert steps[1][1] == "passthrough" and list(middle.named_steps) == ["unused"]
    assert line.alpha == 16.
    assert_array_equal(line.predict(QUERY), before)


@pytest.mark.parametrize("kind, key", [
    (rust.Pipeline, "steps"), (rust.FeatureUnion, "transformer_list"),
    (rust.ColumnTransformer, "transformers"), (rust.VotingRegressor, "estimators"),
    (rust.VotingClassifier, "estimators"), (rust.StackingRegressor, "estimators"),
    (rust.StackingClassifier, "estimators"),
])
def test_named_settings_follow_the_new_slots_in_every_order(kind, key):
    columns = [2, 0]
    tail = [columns] if key == "transformers" else []
    transformer = key in ("transformers", "transformer_list")
    member = rust.StandardScaler if transformer else (
        rust.RidgeClassifier if kind.__name__.endswith("Classifier") else rust.Ridge)
    setting, value = ("with_std", False) if transformer else ("alpha", .25)
    steps = (["new", member(), *tail], ("keep", member(), *tail))
    for order in permutations([key, "new", f"new__{setting}", "keep"]):
        new, keep = member(), member()
        params = {key: steps, "new": new, f"new__{setting}": value, "keep": keep}
        model = kind([("old", member(), *tail)]).set_params(**{k: params[k] for k in order})
        deep = model.get_params()
        assert "old" not in deep and "new" not in model.get_params(deep=False)
        assert deep["new"] is new and deep["keep"] is keep
        assert deep[f"new__{setting}"] == value and getattr(steps[0][1], setting) != value
        assert [s[0] for s in deep[key]] == ["new", "keep"]
        if tail:
            assert all(s[2] is columns for s in deep[key])


def test_categories_are_values_even_when_they_look_like_named_steps():
    categories = [("red", "blue"), ("categories", "green")]
    encoder = rust.TargetEncoder(categories=categories)
    assert encoder.get_params() == encoder.get_params(deep=False)
    with pytest.raises(ValueError, match="red"):
        encoder.set_params(red="yellow")
    model = rust.Pipeline([("color", encoder), ("line", rust.Ridge())])
    colors = np.tile([["red", "categories"], ["blue", "green"]], (len(Y) // 2, 1))
    with pytest.raises(ValueError, match="red"):
        rust.GridSearchCV(model, {"color__red": ["yellow"]}, cv=2).fit(colors, Y)
    assert encoder.categories is categories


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
