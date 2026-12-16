"""Compare target-only baselines, including the next draw after a restart."""
import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import dummy
from sklearn.base import clone
from sklearn.utils import get_tags

import sklearn_rust as rust


X = sparse.csr_matrix((6, 100_000_000))
QUERY = sparse.csr_matrix((31, 100_000_000))
WEIGHTS = np.array([0., 2., .5, 4., 1.5, 0.])


@pytest.mark.parametrize("strategy", ["prior", "most_frequent", "constant", "uniform", "stratified"])
@pytest.mark.parametrize("multi", [False, True])
def test_classifier_strategies_keep_label_order_and_random_stream(strategy, multi, restore):
    labels = np.array(["rare", "red", "red", "blue", "red", "blue"])
    y = np.column_stack([labels, list("aababb")]) if multi else labels
    constant = (["blue", "b"] if multi else "blue") if strategy == "constant" else None
    options = dict(strategy=strategy, constant=constant, random_state=np.random.RandomState(42))
    model = clone(rust.DummyClassifier(**options)).fit(X, y, sample_weight=WEIGHTS)
    ref = dummy.DummyClassifier(**options).fit(X, y, sample_weight=WEIGHTS)
    assert get_tags(model) == get_tags(ref)
    assert model.n_features_in_ == X.shape[1]
    assert model.n_classes_ == ref.n_classes_
    for name in ("classes_", "class_prior_"):
        actual, expected = getattr(model, name), getattr(ref, name)
        if multi:
            for a, b in zip(actual, expected):
                assert_array_equal(a, b)
        else:
            assert_array_equal(actual, expected)
    assert_array_equal(model.predict(QUERY), ref.predict(QUERY))
    saved = restore(model)
    for method in ("predict_proba", "predict_log_proba", "predict"):
        with np.errstate(divide="ignore"):
            result = getattr(saved, method)(QUERY)
            expected = getattr(ref, method)(QUERY)
        if isinstance(expected, list):
            assert len(result) == len(expected)
            for a, b in zip(result, expected):
                assert_array_equal(a, b)
        else:
            assert_array_equal(result, expected)
    assert saved.random_state.randint(10**6) == ref.random_state.randint(10**6)


def test_stratified_integer_seed_and_failed_constant_refit():
    y = np.array([5, 2, 5, 3, 2, 5])
    model = rust.DummyClassifier(strategy="stratified", random_state=8).fit(X, y)
    before = model.predict(QUERY)
    assert_array_equal(before, model.classes_[model.predict_proba(QUERY).argmax(axis=1)])
    with pytest.raises(ValueError):
        model.set_params(strategy="constant", constant=9).fit(X, y)
    assert_array_equal(model.predict(QUERY), before)


@pytest.mark.parametrize("pair", [
    [float(2**53), 2**53 + 1],
    [np.int64(2**62), np.uint64(2**62 + 1)],
])
def test_classifier_counts_adjacent_keys_before_numpy_can_round_them(pair):
    model = rust.DummyClassifier().fit(X, pair * 3, sample_weight=[1., 3.] * 3)
    assert model.classes_.tolist() == list(map(int, pair))
    assert_array_equal(model.class_prior_, [.25, .75])
    assert model.predict(X).tolist() == [int(pair[1])] * 6


def test_constant_uses_each_outputs_original_keys_and_rejects_rounded_unknowns():
    y = [[-3, 2**63, "blue"], [7, 2**63 + 1, "red"]] * 3
    chosen = [7, 2**63 + 1, "blue"]
    model = rust.DummyClassifier(strategy="constant", constant=chosen).fit(X, y)
    assert model.predict(X).tolist() == [chosen] * 6
    assert [p[0].tolist() for p in model.predict_proba(X)] == [[0, 1], [0, 1], [1, 0]]
    # Rounding down to the previous float must not select a neighboring key.
    model.set_params(constant=float(2**53))
    with pytest.raises(ValueError, match="known labels"):
        model.fit(X, [2**53 + 1, 2**53 + 2] * 3)
    assert model.predict(X).tolist() == [chosen] * 6


def test_classifier_score_compares_exact_keys_and_weights_whole_rows():
    high = 2**53 + 1
    y = np.array([high, high - 1] * 3, dtype=np.int64)
    model = rust.DummyClassifier(strategy="constant", constant=high).fit(X, y)
    assert model.score(X, y.astype(float)) == 0.
    assert model.score(None, y.astype(np.uint64)[:, None]) == .5
    assert model.score(X, sparse.csr_matrix(y[:, None]), sample_weight=[3., 1.] * 3) == .75

    rows = [[-1, 2**63, "a"], [-1, 2**63 + 1, "a"], [-1, 2**63, "b"]] * 2
    model.set_params(constant=rows[0]).fit(X, rows)
    assert model.score(None, rows, sample_weight=[3., 2., 1.] * 2) == .5


@pytest.mark.parametrize("shape", [(2, 3), (1, 6), (6, 1, 1)])
def test_classifier_score_cannot_flatten_other_axes_into_samples(shape):
    model = rust.DummyClassifier(strategy="uniform", random_state=np.random.RandomState(42))
    model.fit(X, [0, 1] * 3)
    control = copy.deepcopy(model)
    with pytest.raises(ValueError, match="shape"):
        model.score(X, np.zeros(shape))
    assert_array_equal(model.predict(QUERY), control.predict(QUERY))


@pytest.mark.parametrize("seed", [3, np.random.RandomState(3)])
def test_sparse_stratified_targets_keep_per_column_counts_and_positions(seed):
    y = sparse.csc_matrix([[1, 0], [0, 1], [0, 1], [1, 0], [0, 1], [0, 0]])
    model = rust.DummyClassifier(strategy="stratified", random_state=copy.deepcopy(seed)).fit(X, y)
    ref = dummy.DummyClassifier(strategy="stratified", random_state=seed).fit(X, y)
    for _ in range(2):
        output = model.predict(QUERY)
        assert sparse.issparse(output)
        assert_array_equal(output.toarray(), ref.predict(QUERY).toarray())
    assert model.score(X, y, sample_weight=WEIGHTS) == ref.score(X, y, sample_weight=WEIGHTS)


@pytest.mark.parametrize("weights", [None, WEIGHTS, np.ones(6)])
@pytest.mark.parametrize("opts", [
    dict(strategy="mean"), dict(strategy="median"), dict(strategy="constant", constant=[1., -2.]),
    dict(strategy="quantile", quantile=.35), dict(strategy="quantile", quantile=0.),
    dict(strategy="quantile", quantile=1.),
])
def test_multioutput_constants_and_weighted_order_statistics(opts, weights):
    y = np.array([[0., 11.], [9., -1.], [8., -2.], [7., 4.], [5., 7.], [12., 2.]])
    model = clone(rust.DummyRegressor(**opts)).fit(X, y, sample_weight=weights)
    ref = dummy.DummyRegressor(**opts).fit(X, y, sample_weight=weights)
    assert get_tags(model) == get_tags(ref)
    assert_allclose(model.constant_, ref.constant_)
    saved = copy.deepcopy(model)
    for a, b in zip(saved.predict(QUERY, return_std=True), ref.predict(QUERY, return_std=True)):
        assert_allclose(a, b)
    assert_allclose(saved.score(None, y, sample_weight=weights),
                    ref.score(None, y, sample_weight=weights), atol=1e-14)


def test_regressor_single_column_constant_and_invalid_parameters():
    y = np.arange(6)[:, None]
    model = rust.DummyRegressor(strategy="constant", constant=-3.).fit(X, y)
    assert_array_equal(model.predict(X), np.full(6, -3.))
    for opts in [dict(strategy="quantile"), dict(strategy="quantile", quantile=1.1),
                 dict(strategy="constant", constant=[1., 2.])]:
        with pytest.raises(ValueError):
            rust.DummyRegressor(**opts).fit(X, y)
    with pytest.raises(ValueError):
        model.fit(X, y, sample_weight=[1., 2.])
    assert_array_equal(model.predict(X), np.full(6, -3.))


def test_only_feature_shape_is_read_even_with_nonfinite_or_mixed_fields():
    train = np.array([["unknown", np.inf], [None, 0.], ["red", np.nan]], dtype=object)
    query = np.full((7, 5), np.nan)
    for model, ref, y in [
        (rust.DummyClassifier(), dummy.DummyClassifier(), ["red", "blue", "red"]),
        (rust.DummyRegressor(), dummy.DummyRegressor(), [1., 5., 2.]),
    ]:
        weights = [.5, .25, 1.25]
        assert_array_equal(model.fit(train, y, weights).predict(query),
                           ref.fit(train, y, weights).predict(query))
