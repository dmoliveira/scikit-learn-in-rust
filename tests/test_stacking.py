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


@pytest.mark.parametrize("storage", [sparse.coo_array, sparse.coo_matrix])
@pytest.mark.parametrize("classifier", [False, True])
def test_stacking_widens_duplicate_readings_before_selecting_folds(storage, classifier):
    rows = np.arange(4).repeat(2)
    data = np.array([30, 150, 30, 100], dtype=np.uint8).repeat(2)
    x = storage((data, (rows, rows * 0)), shape=(4, 1))
    before = x.copy()
    dense = np.array([[60.], [300.], [60.], [200.]])
    y = np.array([0, 1, 0, 1])
    for design in [x, x.astype(float), storage(dense), dense]:
        if classifier:
            model = rust.StackingClassifier([("near", rust.KNeighborsClassifier(1))],
                                             final_estimator=rust.KNeighborsClassifier(1), cv=2)
        else:
            model = rust.StackingRegressor([("near", rust.KNeighborsRegressor(1))],
                                            final_estimator=rust.KernelRidge(), cv=2)
        model.fit(design, y)
        assert_array_equal(model.transform(dense)[:, 0], y)
        if classifier:
            assert_array_equal(model.predict(dense), y)
        else:
            assert_allclose(model.final_estimator_.X_fit_[:, 0], y, rtol=0., atol=1e-12)
            assert_allclose(model.predict([[300.]]), [2/3], rtol=0., atol=1e-12)
    for field in ("data", "row", "col"):
        assert_array_equal(getattr(x, field), getattr(before, field), strict=True)


@pytest.mark.parametrize("classifier", [False, True])
@pytest.mark.parametrize("mask_train", [False, True])
@pytest.mark.parametrize("mask_test", [False, True])
def test_stacking_rejects_overlap_in_last_fold_before_any_fit(classifier, mask_train, mask_test):
    def select(rows, mask):
        return np.isin(np.arange(6), rows) if mask else np.array(rows, dtype=np.uint8)

    def plan(last):
        return [(select(a, mask_train), select(b, mask_test)) for a, b in [
            ([2, 3], [0, 1]), ([0, 1], [2, 3]), (last, [4, 5]),
        ]]

    x = np.arange(6.)[:, None]
    y = [0, 1] * 3
    wrapper = rust.StackingClassifier if classifier else rust.StackingRegressor
    near = rust.KNeighborsClassifier if classifier else rust.KNeighborsRegressor
    model = wrapper([("near", near(1))], cv=plan([0, 1, 2, 3])).fit(x, y)
    before = model.predict(x)

    class MustNotFit:
        def fit(self, x, y):
            pytest.fail("member fit ran before the last fold was validated")

    model.set_params(estimators=[("trap", MustNotFit())], cv=plan([0, 1, 5]))
    with pytest.raises(ValueError, match=r"fold 3 .*row 5"):
        model.fit(x, y)
    assert_array_equal(model.predict(x), before)


def test_stacking_disjoint_predictions_stay_out_of_sample():
    x = np.arange(4.)[:, None]
    plan = [([2, 3], [0, 1]), ([0, 1], [2, 3])]
    model = rust.StackingRegressor([("near", rust.KNeighborsRegressor(1))],
                                   final_estimator=rust.KernelRidge(), cv=plan)
    model.fit(x, [0., 0., 1., 1.])
    assert_array_equal(model.final_estimator_.X_fit_[:, 0], [1., 1., 0., 0.])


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
