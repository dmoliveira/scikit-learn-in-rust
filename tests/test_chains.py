import numpy as np
import pytest
from scipy import sparse
from sklearn import linear_model, multioutput, neighbors
from sklearn.exceptions import NotFittedError

import sklearn_rust as rust


X = np.arange(6.)[:, None]
Y = np.c_[X, 10 + X]
LABELS = np.c_[X >= 2, X < 4].astype(int)


@pytest.mark.parametrize("storage", [sparse.csr_matrix, sparse.csc_array, sparse.coo_matrix])
@pytest.mark.parametrize("name,base,targets", [
    ("MultiOutputRegressor", "Ridge", Y), ("RegressorChain", "Ridge", Y),
    ("MultiOutputClassifier", "RidgeClassifier", LABELS), ("ClassifierChain", "RidgeClassifier", LABELS),
])
def test_sparse_multioutput_keeps_features_sparse_through_each_fit_and_query(monkeypatch, storage, name, base, targets):
    options = {"order": [1, 0]} if name.endswith("Chain") else {}
    train = storage(X)
    query = np.array([[.25], [2.5], [4.75]])
    reference = getattr(multioutput, name)(getattr(linear_model, base)(), **options).fit(train, targets)
    expected = reference.predict(storage(query))
    model = getattr(rust, name)(getattr(rust, base)(), **options)
    with pytest.raises(NotFittedError):
        model.predict(train)

    def reject_dense(*args, **kwargs):
        pytest.fail("expanded a sparse feature matrix")

    for kind in {storage, sparse.csr_matrix, sparse.csr_array}:
        monkeypatch.setattr(kind, "toarray", reject_dense)
    model.fit(train, targets)
    assert model.n_features_in_ == 1
    assert [m.n_features_in_ for m in model.estimators_] == ([1, 2] if options else [1, 1])
    with pytest.raises(ValueError):
        model.fit(train, targets[:-1])
    with pytest.raises(ValueError):
        model.predict(storage(Y))
    for rows in (query, storage(query)):
        if base == "Ridge":
            # Allow roundoff from the sparse and dense Ridge solves.
            np.testing.assert_allclose(model.predict(rows), expected, atol=1e-12, rtol=0)
        else:
            np.testing.assert_array_equal(model.predict(rows), expected)


def test_multioutput_probabilities_on_all_zero_sparse_rows():
    # A feature matrix with no stored entries is still a valid training set.
    x = sparse.csr_array((len(LABELS), 3))
    query = sparse.csc_matrix((2, 3))
    model = rust.MultiOutputClassifier(rust.LogisticRegression()).fit(x, LABELS)
    ref = multioutput.MultiOutputClassifier(rust.LogisticRegression()).fit(x, LABELS)
    for actual, expected in zip(model.predict_proba(query), ref.predict_proba(query), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_array, sparse.csc_matrix])
def test_fitted_classes_follow_links_but_scores_follow_target_columns(storage):
    # Unequal labels make feeding a probability to the next link observable.
    x = storage(np.arange(12.)[:, None])
    q = storage([[1.5], [5.], [10.]])
    y = np.c_[np.arange(12) % 2 + 2, np.arange(12) % 2 * 5 + 3, np.arange(12) % 2 + 9]
    base = rust.LogisticRegression()
    order = [2, 0, 1]
    model = rust.ClassifierChain(base, order=order).fit(x, y)
    ref = multioutput.ClassifierChain(base, order=order).fit(x, y)
    np.testing.assert_array_equal(model.classes_, [[9, 10], [2, 3], [3, 8]])
    np.testing.assert_array_equal(model.classes_, ref.classes_)
    assert model.chain_method_ == ref.chain_method_ == "predict"
    for method in ("predict", "predict_proba", "predict_log_proba", "decision_function"):
        # Both wrappers fit the same binary solver, so only stacking roundoff is allowed.
        np.testing.assert_allclose(getattr(model, method)(q), getattr(ref, method)(q), atol=1e-13, rtol=0.)
    with pytest.raises(ValueError):
        model.fit(x, np.c_[y[:, :2] + 50, y[:, 2] * 0])
    np.testing.assert_array_equal(model.classes_, ref.classes_)
    np.testing.assert_allclose(model.predict_proba(q), ref.predict_proba(q), atol=1e-13, rtol=0.)


@pytest.mark.parametrize("wrap", [rust.MultiOutputClassifier, rust.ClassifierChain])
def test_probability_availability_follows_the_fitted_classifier(wrap):
    model = wrap(rust.RidgeClassifier())
    assert not hasattr(model, "predict_proba")
    model.fit(X, LABELS)
    assert not hasattr(model, "predict_proba")
    if isinstance(model, rust.ClassifierChain):
        ref = multioutput.ClassifierChain(rust.RidgeClassifier()).fit(X, LABELS)
        np.testing.assert_array_equal(model.decision_function(X), ref.decision_function(X))


def test_chain_rejects_an_ambiguous_probability_column():
    model = rust.ClassifierChain(rust.DummyClassifier()).fit(X, np.c_[X[:, 0] % 3, LABELS])
    assert not hasattr(model, "decision_function")
    with pytest.raises(ValueError, match="two classes"):
        model.predict_proba(X)


def test_probability_feature_changes_the_last_neighbor_and_the_predicted_label():
    # With a hard 1 the third neighbor is row 3. With p=2/3 it is row 2.
    x = np.array([[0.], [.1], [.2], [.65]])
    y = np.array([[1, 1], [0, 1], [0, 0], [1, 1]])
    model = rust.ClassifierChain(rust.KNeighborsClassifier(3), order=[1, 0]).fit(x, y)
    np.testing.assert_array_equal(model.predict([[0.]]), [[1, 1]])
    methods = ["decision_function", "predict_proba", "predict"]
    model.set_params(chain_method=methods).fit(x, y)
    ref = multioutput.ClassifierChain(neighbors.KNeighborsClassifier(3), order=[1, 0],
                                     chain_method=methods).fit(x, y)
    assert model.chain_method_ == ref.chain_method_ == "predict_proba"
    np.testing.assert_array_equal(model.predict([[0.]]), [[0, 1]])
    np.testing.assert_array_equal(model.predict_proba([[0.]]), [[1 / 3, 2 / 3]])
    np.testing.assert_array_equal(model.predict_proba(x), ref.predict_proba(x))


@pytest.mark.parametrize("method", ["predict_log_proba", "decision_function"])
def test_classifier_chain_uses_the_fitted_feature_method_even_after_rejected_refit(method):
    x = sparse.csr_array(X)
    model = rust.ClassifierChain(rust.LogisticRegression(), chain_method=method).fit(x, LABELS)
    ref = multioutput.ClassifierChain(rust.LogisticRegression(), chain_method=method).fit(x, LABELS)
    for bad in ("fit", [], None, [method, 42]):
        with pytest.raises(ValueError, match="chain_method"):
            model.set_params(chain_method=bad).fit(x, LABELS)
    with pytest.raises(AttributeError, match="predict_proba"):
        model.set_params(base_estimator=rust.RidgeClassifier(), chain_method="predict_proba").fit(x, LABELS)
    assert model.chain_method_ == ref.chain_method_ == method
    for response in ("predict", "predict_proba", "decision_function"):
        # Both wrappers fit the same solver. Allow roundoff in the appended sparse column.
        np.testing.assert_allclose(getattr(model, response)(x), getattr(ref, response)(x),
                                   atol=1e-13, rtol=0)


@pytest.mark.parametrize("order", [None, [1, 0], np.array([1, 0]), "random"])
def test_chain_predictions_in_original_column_order(order):
    params = dict(order=order, random_state=0)
    expected_order = [0, 1] if order is None else [1, 0]
    query = np.array([[0.25], [2.5], [4.75]])

    reg = rust.RegressorChain(rust.Ridge(), **params).fit(X, Y)
    ref = multioutput.RegressorChain(linear_model.Ridge(), **params).fit(X, Y)
    np.testing.assert_array_equal(reg.order_, expected_order)
    np.testing.assert_array_equal(reg.order_, ref.order_)
    # Allow double-precision roundoff from the two Ridge solves.
    np.testing.assert_allclose(reg.predict(query), ref.predict(query), rtol=0, atol=1e-12)

    clf = rust.ClassifierChain(rust.RidgeClassifier(), **params).fit(X, LABELS)
    ref = multioutput.ClassifierChain(linear_model.RidgeClassifier(), **params).fit(X, LABELS)
    np.testing.assert_array_equal(clf.order_, expected_order)
    np.testing.assert_array_equal(clf.order_, ref.order_)
    np.testing.assert_array_equal(clf.predict(query), ref.predict(query))


def test_random_order_uses_callers_stream_across_refits():
    targets = np.c_[Y, -Y]
    chain = rust.RegressorChain(rust.Ridge(), order="random", random_state=np.random.RandomState(0))
    ref = multioutput.RegressorChain(
        linear_model.Ridge(), order="random", random_state=np.random.RandomState(0)
    )
    for _ in range(2):
        chain.fit(X, targets)
        ref.fit(X, targets)
        np.testing.assert_array_equal(chain.order_, ref.order_)


def test_invalid_order_rejected_before_first_estimator_fit(monkeypatch):
    def unexpected_fit(*args, **kwargs):
        pytest.fail("base estimator fit before order validation")

    monkeypatch.setattr(rust.Ridge, "fit", unexpected_fit)
    chain = rust.RegressorChain(rust.Ridge(), order=[0, 2])
    with pytest.raises(ValueError, match="order"):
        chain.fit(X, Y)
    assert not hasattr(chain, "order_")
    assert not hasattr(chain, "estimators_")


@pytest.mark.parametrize("order", [
    [0], [0, 1, 2], [0, 0], [-1, 0], [0, 2], [0, 1.5], [0., 1.],
    [False, 1], ["0", "1"], np.array([[0, 1]]), "unknown",
])
@pytest.mark.parametrize("classifier", [False, True])
def test_invalid_order_preserves_fitted_chain(order, classifier):
    if classifier:
        chain = rust.ClassifierChain(rust.RidgeClassifier())
        targets = LABELS
    else:
        chain = rust.RegressorChain(rust.Ridge())
        targets = Y
    chain.order = np.array([1, 0])
    chain.fit(X, targets)
    estimators = tuple(chain.estimators_)
    before = chain.predict(X)

    chain.order = order
    with pytest.raises(ValueError, match="order"):
        chain.fit(X, targets)
    np.testing.assert_array_equal(chain.order_, [1, 0])
    assert tuple(chain.estimators_) == estimators
    np.testing.assert_array_equal(chain.predict(X), before)


def test_second_target_nan_cannot_replace_a_ridge_chain_with_a_prefix():
    chain = rust.RegressorChain(rust.Ridge()).fit(X, Y)
    before = chain.predict([[2.]])
    with pytest.raises(ValueError, match="finite"):
        chain.fit(X, np.c_[X + 7, np.full(len(X), np.nan)])
    np.testing.assert_array_equal(chain.predict([[2.]]), before)


@pytest.mark.parametrize("chain_type,base,targets", [
    (rust.RegressorChain, rust.Ridge, Y),
    (rust.ClassifierChain, rust.RidgeClassifier, LABELS),
])
def test_chain_publishes_only_complete_fits(chain_type, base, targets, monkeypatch):
    old = chain_type(base()).fit(X, targets)
    before = old.predict(X)
    members = tuple(old.estimators_)
    old.set_params(order=[1, 0])
    fresh = chain_type(base(), order=[1, 0])
    new_x = np.c_[X, X**2]
    fit = base.fit

    def reject_second(self, x, y):
        if x.shape[1] == 3:
            raise RuntimeError("second fit failed")
        return fit(self, x, y)

    with monkeypatch.context() as patch:
        patch.setattr(base, "fit", reject_second)
        for model in (old, fresh):
            with pytest.raises(RuntimeError, match="second fit"):
                model.fit(new_x, targets)
    for name in ("order_", "estimators_", "n_features_in_", "classes_", "chain_method_"):
        assert not hasattr(fresh, name)
    with pytest.raises(NotFittedError):
        fresh.predict(new_x)
    assert old.n_features_in_ == 1
    np.testing.assert_array_equal(old.order_, [0, 1])
    assert tuple(old.estimators_) == members
    np.testing.assert_array_equal(old.predict(X), before)

    old.fit(new_x, targets)
    assert old.n_features_in_ == 2
    np.testing.assert_array_equal(old.order_, [1, 0])
    np.testing.assert_array_equal(old.predict(new_x), fresh.fit(new_x, targets).predict(new_x))


def test_empty_target_matrix_cannot_erase_a_chain():
    model = rust.RegressorChain(rust.Ridge()).fit(X, Y)
    before = model.predict(X)
    with pytest.raises(ValueError):
        model.fit(X, Y[:, :0])
    np.testing.assert_array_equal(model.predict(X), before)


def test_fitted_template_is_neither_refitted_nor_reused_by_a_chain():
    template = rust.Ridge().fit(X, -Y[:, 0])
    before = template.predict(X)
    chain = rust.RegressorChain(template).fit(X, Y)
    control = rust.RegressorChain(rust.Ridge()).fit(X, Y)
    np.testing.assert_array_equal(template.predict(X), before)
    np.testing.assert_array_equal(chain.predict(X), control.predict(X))
