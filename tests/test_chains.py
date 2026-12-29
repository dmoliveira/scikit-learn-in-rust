import numpy as np
import pytest
from sklearn import linear_model, multioutput

import sklearn_rust as rust


X = np.arange(6.)[:, None]
Y = np.c_[X, 10 + X]
LABELS = np.c_[X >= 2, X < 4].astype(int)


@pytest.mark.parametrize("wrapper", [rust.MultiOutputClassifier, rust.ClassifierChain])
def test_subset_accuracy_requires_exact_row_and_output_counts(wrapper):
    x = np.array([[0.], [1.]])
    y = np.array([[0, 0], [1, 1]])
    model = wrapper(rust.KNeighborsClassifier(1)).fit(x, y)
    assert model.score(x, y) == 1.
    assert model.score(x, [[0, 1], [1, 1]]) == .5
    for wrong in (y[:, :1], y[:1], y[:, 0], 1, np.stack([y])):
        with pytest.raises(ValueError, match="sample and output"):
            model.score(x, wrong)
    assert model.fit(x, y[:, :1]).score(x, y[:, :1]) == 1.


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
    from sklearn.exceptions import NotFittedError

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
    for name in ("order_", "estimators_", "n_features_in_"):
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
