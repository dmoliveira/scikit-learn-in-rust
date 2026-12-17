import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline

import sklearn_rust as rust


@pytest.mark.parametrize("freeze", [rust.FrozenEstimator, FrozenEstimator])
@pytest.mark.parametrize("wrap", [
    lambda t: rust.Pipeline([("s", t), ("skip", "passthrough")]),
    lambda t: rust.Pipeline([("s", t)]),
    lambda t: rust.ColumnTransformer([("s", t, [0])]),
    lambda t: rust.FeatureUnion([("s", t)]),
], ids=["prefix", "final", "column", "union"])
def test_frozen_fit_transform_uses_original_mapping(wrap, freeze):
    x = np.arange(6.)[:, None]
    scaler = rust.StandardScaler().fit(x)
    z = x + 100.
    expected = scaler.transform(z)
    model = wrap(freeze(scaler))
    actual = model.fit_transform(z)
    np.testing.assert_array_equal(scaler.mean_, [2.5])
    np.testing.assert_array_equal(actual, expected)
    query = np.array([[0.25], [102.5]])
    np.testing.assert_array_equal(model.transform(query), scaler.transform(query))


@pytest.mark.parametrize("freeze", [rust.FrozenEstimator, FrozenEstimator])
@pytest.mark.parametrize("kind", ["union", "columns", "remainder"])
def test_fitted_branches_keep_their_mapping_across_template_edits(freeze, kind):
    x = np.arange(6.)[:, None]
    old, new = (rust.StandardScaler().fit(x + shift) for shift in (0., 100.))
    step = Pipeline([("fixed", freeze(old))])
    if kind == "union":
        model = rust.FeatureUnion([("branch", step)])
    elif kind == "columns":
        model = rust.ColumnTransformer([("branch", step, [0])])
    else:
        model = rust.ColumnTransformer([], remainder=step)
    model.fit(x)
    prefix = "remainder" if kind == "remainder" else "branch"
    model.set_params(**{prefix + "__fixed__estimator": new})
    np.testing.assert_array_equal(model.transform(x), old.transform(x))
    np.testing.assert_array_equal(model.fit_transform(x), new.transform(x))
    model.set_params(**{prefix + "__fixed__estimator": rust.StandardScaler()})
    with pytest.raises(NotFittedError):
        model.fit(x)
    np.testing.assert_array_equal(model.transform(x), new.transform(x))


def test_freeze_hides_combined_training_methods_and_inner_parameters():
    x = np.arange(6.)[:, None]
    centers = rust.KMeans(2, random_state=0).fit(x)
    frozen = rust.FrozenEstimator(centers)
    reference = FrozenEstimator(centers)
    assert clone(frozen) is frozen
    for name in ("fit_predict", "fit_transform"):
        assert hasattr(centers, name)
        assert not hasattr(frozen, name) and not hasattr(reference, name)
    for deep in (False, True):
        assert frozen.get_params(deep=deep) == reference.get_params(deep=deep)
    with pytest.raises(ValueError):
        frozen.set_params(estimator__n_clusters=3)
    assert centers.n_clusters == 2
    replacement = rust.KMeans(3, random_state=0).fit(x)
    assert frozen.set_params(estimator=replacement).fit(x) is frozen
    np.testing.assert_array_equal(frozen.predict(x), replacement.predict(x))


def test_freezing_an_untrained_step_does_not_train_it():
    scaler = rust.StandardScaler()
    frozen = rust.FrozenEstimator(scaler)
    with pytest.raises(NotFittedError):
        frozen.fit([[1.], [2.]])
    with pytest.raises(NotFittedError):
        rust.Pipeline([("scale", frozen)]).fit_transform([[1.], [2.]])
    assert not hasattr(scaler, "mean_")


def test_frozen_centerer_uses_external_training_means_in_sklearn_folds():
    from sklearn.model_selection import cross_val_predict
    from sklearn.utils import get_tags

    rng = np.random.default_rng(76)
    refs, x = rng.normal(size=(7, 3)), rng.normal(size=(15, 3))
    kernel, y = x @ refs.T, x[:, 1]
    center = rust.KernelCenterer().fit(refs @ refs.T)
    fixed = rust.FrozenEstimator(center)
    assert not get_tags(fixed).input_tags.pairwise
    assert get_tags(center).input_tags.pairwise
    pipe = Pipeline([("center", fixed), ("reg", rust.Ridge())])
    expected = cross_val_predict(rust.Ridge(), center.transform(kernel), y, cv=3)
    np.testing.assert_allclose(cross_val_predict(pipe, kernel, y, cv=3), expected, atol=1e-12)


@pytest.mark.parametrize("search", [rust.GridSearchCV, rust.RandomizedSearchCV])
@pytest.mark.parametrize("freeze", [rust.FrozenEstimator, FrozenEstimator])
@pytest.mark.parametrize("pipeline", [rust.Pipeline, Pipeline])
def test_search_keeps_frozen_replacements_local_to_one_candidate(search, freeze, pipeline):
    train = np.arange(12.)[:, None]
    x = train + .5
    y = x[:, 0]
    original = rust.Ridge(.1).fit(train, train[:, 0])
    locked = freeze(original)
    opposite = freeze(rust.Ridge(.1).fit(train, -train[:, 0]))
    # The second candidate should still see the original frozen payload.
    space = [{"line__estimator": [opposite]}, {}]
    opts = {} if search is rust.GridSearchCV else dict(n_iter=2, random_state=0)
    source = pipeline([("line", locked)])
    model = search(source, space, cv=3, **opts).fit(x, y)
    assert model.best_index_ == 1
    assert locked.estimator is original
    for i, test in enumerate(np.split(np.arange(len(x)), 3)):
        np.testing.assert_array_equal(model.cv_results_[f"split{i}_test_score"],
                                      [m.score(x[test], y[test]) for m in (opposite, original)])
    assert model.best_estimator_.named_steps["line"].estimator is original
    # Even a failing next search must not retarget the published winner.
    space[0] = {"line__estimator": [rust.Ridge()]}
    with pytest.raises(NotFittedError):
        model.fit(x, y)
    assert locked.estimator is original
    np.testing.assert_array_equal(model.predict(x), original.predict(x))


@pytest.mark.parametrize("pipeline", [rust.Pipeline, Pipeline])
def test_two_frozen_slots_can_share_a_source_but_take_different_settings(pipeline):
    x = np.arange(12.)[:, None]
    y = x[:, 0]
    first = rust.StandardScaler().fit(x)
    second = rust.StandardScaler().fit(-x)
    shared, other = rust.FrozenEstimator(first), rust.FrozenEstimator(second)
    template = pipeline([("a", shared), ("b", shared), ("line", rust.Ridge())])
    grid = {"b__estimator": [other]}
    fit = rust.GridSearchCV(template, grid, cv=2).fit(x, y)
    assert fit.best_params_["b__estimator"] is other
    assert shared.estimator is first
    expected = second.transform(first.transform(x))
    control = rust.Ridge().fit(expected, y)
    shared.set_params(estimator=second)
    other.set_params(estimator=first)
    np.testing.assert_array_equal(fit.predict(x), control.predict(expected))


@pytest.mark.parametrize("freeze", [rust.FrozenEstimator, FrozenEstimator])
@pytest.mark.parametrize("pipeline", [rust.Pipeline, Pipeline])
def test_member_templates_do_not_redirect_saved_outputs_on_a_failed_refit(freeze, pipeline):
    x = np.arange(12.)[:, None]
    y = np.array([1, 2] * 6)
    first, second = (rust.DummyClassifier(strategy="constant", constant=c).fit(x, y)
                     for c in (1, 2))
    locked = freeze(first)
    member = pipeline([("predictor", locked)])
    voters = [("model", member)]
    targets = np.column_stack([y, y])
    for model, target in [
        (rust.VotingClassifier(voters), y),
        (rust.StackingClassifier(voters, member, cv=3, stack_method="predict"), y),
        (rust.MultiOutputClassifier(member), targets),
        (rust.ClassifierChain(member), targets),
    ]:
        locked.set_params(estimator=first)
        model.fit(x, target)
        locked.set_params(estimator=second)
        np.testing.assert_array_equal(model.predict(x), np.ones_like(target))
        if isinstance(model, rust.StackingClassifier):
            np.testing.assert_array_equal(model.transform(x), np.zeros((len(x), 1)))
        model.fit(x, target)
        locked.set_params(estimator=rust.DummyClassifier())
        with pytest.raises(NotFittedError):
            model.fit(x, target)
        np.testing.assert_array_equal(model.predict(x), np.full_like(target, 2))
        assert model.estimators_[0].named_steps["predictor"].estimator is second


def test_sampled_frozen_wrapper_remembers_the_model_at_draw_time():
    x = np.arange(8.)[:, None]
    y = x[:, 0]
    a, b = (rust.Ridge().fit(x, target) for target in (y, -y))
    scratch = rust.FrozenEstimator(a)

    class Models:
        remaining = iter([b, a, b])

        def rvs(self, random_state):
            return scratch.set_params(estimator=next(self.remaining))

    template = rust.Pipeline([("line", rust.Ridge())])
    fit = rust.RandomizedSearchCV(template, {"line": Models()}, n_iter=3, cv=2, random_state=1).fit(x, y)
    scratch.set_params(estimator=a)
    assert [slot.estimator for slot in fit.cv_results_["param_line"]] == [b, a, b]
    assert fit.best_index_ == 1
    np.testing.assert_array_equal(fit.predict(x), a.predict(x))


def test_native_freeze_needs_no_sklearn_at_fit_time(monkeypatch):
    import sys

    for name in ("sklearn", "sklearn.utils.validation", "sklearn.exceptions"):
        monkeypatch.setitem(sys.modules, name, None)
    x = np.arange(6.)[:, None]
    pipe = rust.Pipeline([("scale", rust.StandardScaler())])
    frozen = rust.FrozenEstimator(pipe)
    with pytest.raises(ValueError):
        frozen.fit(x)
    pipe.fit(x)
    expected = pipe.transform(x)
    np.testing.assert_array_equal(frozen.fit(10 * x).transform(x), expected)
    # A GP can return its prior without training.
    prior = rust.FrozenEstimator(rust.GaussianProcessRegressor())
    np.testing.assert_array_equal(prior.fit(x).predict(x), np.zeros(len(x)))
