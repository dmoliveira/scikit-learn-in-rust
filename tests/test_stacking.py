"""One fitted schema for held-out training rows and future stacking queries."""
import pickle
from threading import Barrier, get_ident

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import ensemble
from sklearn.exceptions import NotFittedError
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import KFold

import sklearn_rust as rust


@pytest.mark.parametrize("classes", [2, 3])
@pytest.mark.parametrize("passthrough", [False, True])
def test_classifier_matches_mixed_member_scores_after_reload(classes, passthrough):
    x = np.random.default_rng(6).normal(size=(42, 4))
    y = np.array(["red", "green", "blue"])[np.arange(len(x)) % classes]
    members = [("p", rust.LogisticRegression()), ("unused", "drop"), ("s", rust.RidgeClassifier())]
    opts = dict(estimators=members, final_estimator=rust.LogisticRegression(), cv=3,
                passthrough=passthrough)
    ref = ensemble.StackingClassifier(**opts).fit(x, y)
    model = rust.StackingClassifier(**opts, n_jobs=2).fit(x, y)
    saved = pickle.loads(pickle.dumps(model))
    assert saved.stack_method_ == ref.stack_method_ == ["predict_proba", "decision_function"]
    assert saved.named_estimators_.unused == "drop"
    assert saved.named_estimators_.s is saved.estimators_[1]
    query = x[:6] + .17
    for names in (None, ["a", "b", "c", "d"]):
        assert_array_equal(saved.get_feature_names_out(names), ref.get_feature_names_out(names), strict=True)
    with pytest.raises(ValueError):
        saved.get_feature_names_out(["a", "b"])
    assert_allclose(saved.transform(query), ref.transform(query))
    assert_allclose(saved.decision_function(query), ref.decision_function(query))
    assert_allclose(saved.predict_proba(query), ref.predict_proba(query))
    assert_array_equal(saved.predict(query), ref.predict(query))


@pytest.mark.parametrize("method", ["predict", "decision_function", "predict_proba"])
def test_explicit_binary_responses_are_single_columns(method):
    x = np.random.default_rng(4).normal(size=(36, 3))
    y = np.where(x[:, 0] > 0, "positive", "negative")
    opts = dict(estimators=[("member", rust.LogisticRegression())], cv=3,
                final_estimator=rust.RidgeClassifier(), stack_method=method)
    stack = rust.StackingClassifier(**opts).fit(x, y)
    ref = ensemble.StackingClassifier(**opts).fit(x, y)
    assert not hasattr(stack, "predict_proba")
    assert stack.transform(x).shape == (len(x), 1)
    assert_array_equal(stack.get_feature_names_out(), ["stackingclassifier_member"])
    assert_allclose(stack.transform(x), ref.transform(x))
    assert_array_equal(stack.predict(x), ref.predict(x))


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize("name", ["StackingClassifier", "StackingRegressor"])
def test_passthrough_keeps_input_storage_and_routes_weights_to_folds(storage, name):
    x = np.random.default_rng(43).normal(size=(36, 3))
    y = x[:, 0] - x[:, 2] + x[:, 1] ** 2
    w = np.linspace(.25, 3., len(x))
    if name == "StackingClassifier":
        y = np.where(y > 0, "yes", "no")
        members = [("a", rust.LogisticRegression()), ("b", rust.RidgeClassifier(4.))]
        final = rust.LogisticRegression()
    else:
        members = [("a", rust.Ridge(.1)), ("b", rust.Ridge(4.))]
        final = None
    opts = dict(estimators=members, final_estimator=final, cv=3, passthrough=True)
    model = getattr(rust, name)(**opts).fit(storage(x), y, sample_weight=w)
    ref = getattr(ensemble, name)(**opts).fit(storage(x), y, sample_weight=w)
    query = storage(x[:5] + .1)
    assert_array_equal(model.get_feature_names_out(list("abc")), ref.get_feature_names_out(list("abc")))
    actual, expected = model.transform(query), ref.transform(query)
    if sparse.issparse(query):
        assert actual.format == expected.format == query.format
        actual, expected = actual.toarray(), expected.toarray()
    assert_allclose(actual, expected)
    if name == "StackingClassifier":
        assert_array_equal(model.predict(query), ref.predict(query))
        assert_allclose(model.predict_proba(query), ref.predict_proba(query))
    else:
        assert isinstance(model.final_estimator_, rust.RidgeCV)
        assert model.final_estimator_.alpha_ == ref.final_estimator_.alpha_
        assert_allclose(model.predict(query), ref.predict(query), atol=1e-10)


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_stacking_selects_training_columns_only_for_the_precomputed_member(storage):
    rng = np.random.default_rng(334)
    x = rng.normal(size=(18, 4))
    gram, query = x @ x.T, rng.normal(size=(5, 4)) @ x.T
    design = storage(gram)
    y, w = x[:, 1] ** 2 - x[:, 0], np.linspace(.25, 2., len(x))
    cv = [(a[::-1], b[::-1]) for a, b in KFold(3, shuffle=True, random_state=7).split(x)]
    # The final linear kernel ridge exposes the actual held-out training block.
    opts = dict(final_estimator=rust.KernelRidge(), cv=cv, passthrough=True)
    expected = ensemble.StackingRegressor(
        [("gram", KernelRidge(kernel="precomputed")), ("features", rust.Ridge())], **opts,
    ).fit(gram, y, sample_weight=w)
    actual = rust.StackingRegressor(
        [("gram", rust.KernelRidge(kernel="precomputed")), ("features", rust.Ridge())],
        n_jobs=2, **opts,
    ).fit(design, y, sample_weight=w)
    block = actual.final_estimator_.X_fit_
    if sparse.issparse(design):
        assert sparse.issparse(block)
        block = block.toarray()
    assert_allclose(block, expected.final_estimator_.X_fit_, rtol=0, atol=1e-12)
    before = actual.predict(storage(query))
    assert_allclose(before, expected.predict(query), rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        actual.fit(storage(gram[:, :-1]), y)
    assert_array_equal(actual.predict(storage(query)), before)


@pytest.mark.parametrize("storage", [sparse.coo_matrix, sparse.coo_array])
def test_held_out_stack_features_keep_small_readings_at_repeated_coordinates(storage):
    y = np.tile([-1., 1.], 6)
    rows = np.arange(len(y)).repeat(3)
    # The middle term vanishes if the three readings are added in float32.
    values = np.column_stack([np.full_like(y, 2**25), y, np.full_like(y, -2**25)]).astype(np.float32)
    x = storage((values.ravel(), (rows, np.zeros_like(rows))), shape=(len(y), 1))
    stack = rust.StackingRegressor(
        [("member", rust.Ridge(alpha=2.))], final_estimator=rust.KernelRidge(), cv=3,
    ).fit(x, y)
    # Each centered training fold has sum of squares 8; the refit has 12.
    assert_allclose(stack.final_estimator_.X_fit_[:, 0], (8 / 10) * y, rtol=1e-13)
    assert_allclose(stack.transform(x)[:, 0], (12 / 14) * y, rtol=1e-13)


def test_member_parallelism_is_bounded_and_preserves_template_order():
    x = np.random.default_rng(334).normal(size=(30, 3))
    y = x[:, 0] + x[:, 1] ** 2
    workers = set()
    rendezvous = Barrier(2, timeout=10)

    class Member(rust.Ridge):
        def fit(self, X, y):
            workers.add(get_ident())
            if len(X) == len(x) and self.alpha in (3., 1.):
                # Require overlap without making assumptions about fit times.
                rendezvous.wait()
            return super().fit(X, y)

    alphas = [3., 1., 5., 2.]
    templates = [(str(a), Member(a)) for a in alphas]
    parallel = rust.StackingRegressor(templates, cv=3, n_jobs=2).fit(x, y)
    assert len(workers) == 2
    assert [m.alpha for m in parallel.estimators_] == alphas
    assert all(not hasattr(m, "coef_") for _, m in templates)
    serial = rust.StackingRegressor([(str(a), rust.Ridge(a)) for a in alphas], cv=3, n_jobs=1).fit(x, y)
    assert_array_equal(parallel.transform(x), serial.transform(x))
    assert_allclose(parallel.predict(x), serial.predict(x))


def test_prefit_reuses_members_and_rejected_refits_keep_previous_schema():
    x = np.random.default_rng(3).normal(size=(45, 2))
    y = (x[:, 0] < x[:, 1]).astype(int)
    member = rust.LogisticRegression()
    model = rust.StackingClassifier([("original", member)], cv="prefit", passthrough=True)
    with pytest.raises(NotFittedError):
        model.get_feature_names_out()
    with pytest.raises(NotFittedError):
        model.fit(x, y)
    member.fit(x[:25], y[:25])
    original = member.predict_proba(x)
    model.fit(x[25:], y[25:])
    assert model.estimators_[0] is member
    assert_array_equal(model.transform(x), np.column_stack((original[:, 1], x)))
    before = model.predict(x)
    names = model.get_feature_names_out()
    model.set_params(estimators=[("bad", rust.RidgeClassifier())], cv=3,
                     stack_method="predict_proba", passthrough=False)
    with pytest.raises(ValueError, match="predict_proba"):
        model.fit(x, y + 7)
    assert_array_equal(model.get_feature_names_out(), names)
    assert_array_equal(model.predict(x), before)
