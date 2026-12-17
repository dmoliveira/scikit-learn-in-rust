"""Check output identity against independent fits and explicit whole-row scores."""
import itertools

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import sklearn_rust as rust


@pytest.mark.parametrize("chain", [False, True])
@pytest.mark.parametrize("base", [2**53, 2**63])
def test_wide_column_targets_keep_their_identity_and_score_only_whole_rows(chain, base):
    x = np.arange(6.)[:, None]
    y = [[-3, base], [0, base + 1]] * 3
    model = (rust.ClassifierChain(rust.KNeighborsClassifier(1), order=[1, 0]) if chain else
             rust.MultiOutputClassifier(rust.KNeighborsClassifier(1))).fit(x, y)
    assert model.predict(x).tolist() == y
    assert model.score(x, y) == 1.
    changed = [row[:] for row in y]
    for i, j in [(0, 0), (0, 1), (2, 1), (4, 1)]:
        changed[i][j] = y[1][j]
    assert model.score(x, changed) == .5
    assert model.score(x, np.asarray(y, dtype=np.float64)) == .5
    for wrong in (y[:1], np.asarray(y, dtype=object)[:, :1], y[0]):
        with pytest.raises(ValueError, match="shape"):
            model.score(x, wrong)


@pytest.mark.parametrize("order", itertools.permutations(range(3)))
def test_classifier_chain_keeps_label_readout_separate_from_appended_features(order):
    class Record(rust.KNeighborsClassifier):
        def fit(self, X, y):
            self.train_ = X.copy()
            return super().fit(X, y)

        def predict(self, X):
            self.query_ = X.copy()
            return super().predict(X)

    x = np.arange(8.)[:, None]
    ids = np.array(list(itertools.product(range(2), repeat=3)))
    y = ids + np.array([2**62, 7, 2**53])
    model = rust.ClassifierChain(Record(1), order=order).fit(x, y)
    # Only the middle column can be used as-is in a float64 feature matrix.
    feed = ids + [0, 7, 0]
    for step, est in enumerate(model.estimators_):
        assert_array_equal(est.train_, np.column_stack([x, feed[:, order[:step]]]))
    assert model.predict(x[1::2]).tolist() == y[1::2].tolist()
    for est in model.estimators_:
        assert_array_equal(est.query_, est.train_[1::2])


@pytest.mark.parametrize("other", [["a", "b"], [2**63, 2**63 + 1], [10**400, 10**400 + 1]])
def test_numeric_chain_feature_does_not_depend_on_another_targets_storage(other):
    class Record(rust.KNeighborsClassifier):
        def fit(self, X, y):
            self.inputs_ = X.copy()
            return super().fit(X, y)

    x = np.arange(6.)[:, None]
    y = [[-3, other[0]], [7, other[1]]] * 3
    for order in ([0, 1], [1, 0]):
        chain = rust.ClassifierChain(Record(1), order=order).fit(x, y)
        expected = [-3, 7] if order[0] == 0 else [0, 1]
        assert_array_equal(chain.estimators_[1].inputs_[:, -1], expected * 3)
        assert chain.predict(x).tolist() == y
    independent = rust.MultiOutputClassifier(Record(1)).fit(x, y)
    assert independent.predict(x).tolist() == y
    assert independent.score(x, [[str(a), b] for a, b in y]) == 0.


@pytest.mark.parametrize("kind,base", [
    (rust.MultiOutputClassifier, rust.DummyClassifier),
    (rust.MultiOutputRegressor, rust.DummyRegressor),
    (rust.ClassifierChain, rust.DummyClassifier),
    (rust.RegressorChain, rust.DummyRegressor),
])
def test_one_target_cannot_supply_more_columns_or_broadcast_a_row(kind, base):
    x = np.arange(6.)[:, None]
    y = np.array([[0, 1], [1, 0]] * 3)
    model = kind(base()).fit(x, y)
    for shape in [(1,), (6, 2), (1, 6), ()]:
        model.estimators_[0].predict = lambda X: np.zeros(shape, dtype=int)
        with pytest.raises(ValueError, match="one prediction"):
            model.predict(x)
    for m in model.estimators_:
        m.predict = lambda X: np.ones((len(X), 1), dtype=int)
    assert_array_equal(model.predict(x), np.ones_like(y))
    if base is rust.DummyClassifier:
        model.estimators_[-1].predict = lambda X: np.full(len(X), 2)
        with pytest.raises(ValueError, match="known labels"):
            model.predict(x)
    else:
        model.estimators_[-1].predict = lambda X: np.full(len(X), np.inf)
        with pytest.raises(ValueError, match="finite"):
            model.predict(x)


def test_independent_probability_blocks_use_each_targets_own_keys():
    class Reversed(rust.DummyClassifier):
        def fit(self, X, y):
            super().fit(X, y)
            self.classes_ = self.classes_[::-1]
            return self

        def predict_proba(self, X):
            return super().predict_proba(X)[:, ::-1]

    x = np.arange(6.)[:, None]
    y = np.array([[7, 9, 1], [7, 3, 1], [7, 3, 1], [2, 1, 1], [7, 1, 1], [7, 1, 1]])
    model = rust.MultiOutputClassifier(Reversed()).fit(x, y)
    blocks = model.predict_proba(x[:2])
    for j, block in enumerate(blocks):
        keys, counts = np.unique(y[:, j], return_counts=True)
        assert_array_equal(model.classes_[j], keys)
        assert_array_equal(block, np.tile(counts / len(y), (2, 1)))
    model.estimators_[1].predict_proba = lambda X: np.ones((1, 3))
    with pytest.raises(ValueError, match="per sample"):
        model.predict_proba(x[:2])


def test_independent_outputs_capture_predictions_before_the_next_call():
    scratch = np.empty((4, 2))

    class Shared(rust.DummyClassifier):
        def predict_proba(self, X):
            scratch[:] = super().predict_proba(X)
            return scratch

    class Mean(rust.DummyRegressor):
        def predict(self, X):
            scratch[:, 0] = super().predict(X)
            return scratch[:, 0]

    x = np.arange(4.)[:, None]
    y = np.array([[0, 0], [0, 1], [0, 1], [1, 1]])
    blocks = rust.MultiOutputClassifier(Shared()).fit(x, y).predict_proba(x)
    values = rust.MultiOutputRegressor(Mean()).fit(x, y).predict(x)
    scratch.fill(-1)
    assert_array_equal(values, np.tile([.25, .75], (4, 1)))
    assert_array_equal(blocks[0], np.tile([.75, .25], (4, 1)))
    assert_array_equal(blocks[1], np.tile([.25, .75], (4, 1)))


@pytest.mark.parametrize("kind", [rust.MultiOutputClassifier, rust.MultiOutputRegressor,
                                  rust.ClassifierChain, rust.RegressorChain])
def test_in_place_steps_receive_only_the_original_input_and_prior_feedback(kind):
    class InPlace:
        def fit(self, X, y):
            self.train_ = X.copy()
            self.classes_ = np.unique(y)
            self.flip_ = y[0]
            X.fill(-1.)
            y.fill(-1)
            return self

        def predict(self, X):
            self.query_ = X.copy()
            prediction = (X[:, 0] + self.flip_) % 2
            X.fill(-1.)
            return prediction

        def predict_proba(self, X):
            p = self.predict(X)
            return np.column_stack([1. - p, p])

    x = np.array([[0., 7.], [1., 8.]] * 3)
    y = np.array([[0, 1, 0], [1, 0, 1]] * 3)
    design, targets = x.copy(), y.copy()
    chain = kind in (rust.ClassifierChain, rust.RegressorChain)
    order = [1, 2, 0] if chain else [0, 1, 2]
    model = (kind(InPlace(), order=order) if chain else kind(InPlace())).fit(x, y)
    assert_array_equal(x, design)
    assert_array_equal(y, targets)
    assert_array_equal(model.predict(x), targets)
    if kind is rust.MultiOutputClassifier:
        for j, p in enumerate(model.predict_proba(x)):
            assert_array_equal(p[:, 1], targets[:, j])
    assert_array_equal(x, design)
    for i, step in enumerate(model.estimators_):
        expected = np.column_stack([design, targets[:, order[:i]]]) if chain else design
        assert_array_equal(step.train_, expected)
        assert_array_equal(step.query_, expected)
