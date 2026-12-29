"""An isolation tree must remember its missing route, not draw again at prediction."""
import pickle
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone
from sklearn.ensemble import IsolationForest as Reference
from sklearn.exceptions import NotFittedError

from sklearn_rust import IsolationForest


def test_bootstrap_keeps_the_outlier_when_the_sample_span_overflows(restore):
    v = np.finfo(float).max
    x = np.array([[v], [-v], [-v], [-v]])
    model = IsolationForest(n_estimators=1, bootstrap=True, random_state=0).fit(sparse.csr_matrix(x))
    assert_array_equal(restore(model).predict(x), [-1, 1, 1, 1])


@pytest.mark.parametrize("bootstrap", [False, True])
def test_isolation_paths_are_independent_of_query_batch_and_storage(bootstrap):
    rng = np.random.default_rng(651)
    x = rng.choice([0., 0., 0., 1., 2., -3., np.nan], size=(533, 9))
    model = IsolationForest(n_estimators=19, bootstrap=bootstrap, max_features=.6,
                            random_state=7, contamination=.25).fit(x)
    # Short independent walks provide the ordering and the threshold,
    # including ties from repeated observations. Exercise a partial block.
    query = np.vstack((x, x[::-1], np.zeros((1024, 9)), x[0:1]))
    reference = np.concatenate([model.score_samples(part) for part in np.array_split(query, 79)])
    assert model.offset_ == np.sort(reference[:len(x)])[133]
    for rows in (query, np.asfortranarray(query), sparse.csr_matrix(query)):
        assert_array_equal(model.score_samples(rows), reference)
        assert_array_equal(model.predict(rows), np.where(reference < model.offset_, -1, 1))


@pytest.mark.parametrize("exception,expected", [(1., [1, -1, 1]), (np.nan, [1, -1, -1])])
def test_a_new_missing_value_and_a_missing_training_row_take_different_routes(exception, expected):
    # For seed 0 the sample has one exceptional row and three copies of
    # the common reading. A future NaN follows the larger child only when
    # no missing value appeared in the sample.
    x = [[exception], [0.], [0.], [0.]]
    q = [[0.], [1.], [np.nan]]
    model = IsolationForest(n_estimators=1, random_state=0).fit(x)
    assert_array_equal(model.predict(q), expected)
    assert model.predict(q).dtype == np.intp
    c4 = 2 * (np.log(3) + np.euler_gamma) - 1.5
    c3 = 2 * (np.log(2) + np.euler_gamma) - 4 / 3
    paths = np.where(np.array(expected) < 0, 1., 1. + c3)
    assert_allclose(model.score_samples(q), -2. ** (-paths / c4), rtol=1e-14)


def test_unsplittable_missing_values_and_singletons_match_reference():
    q = [[np.nan], [4.]]
    for x in ([[np.nan]] * 4, [[np.nan]], [[0.]]):
        settings = dict(n_estimators=1, random_state=2)
        model = IsolationForest(**settings).fit(x)
        ref = Reference(**settings).fit(x)
        assert model.max_samples_ == ref.max_samples_ == len(x)
        assert model.offset_ == ref.offset_ == -.5
        assert_array_equal(model.score_samples(q), ref.score_samples(q))
        assert_array_equal(model.predict(q), [1, 1])


def test_full_sample_size_with_and_without_replacement(restore):
    x = np.array([[1., 0.], [0., 0.], [0., 0.], [0., 0.]])
    options = dict(n_estimators=1, contamination=.25)
    reference = Reference(**options, max_samples=4, bootstrap=False, random_state=0).fit(x)
    scores = reference.score_samples(x)
    for seed in range(12):
        model = IsolationForest(**options, max_samples=9, random_state=seed, bootstrap=False)
        assert clone(model).get_params() == model.get_params()
        model.fit(x)
        assert model.max_samples_ == reference.max_samples_ == 4
        assert_allclose(model.offset_, reference.offset_, rtol=1e-14)
        assert_allclose(model.score_samples(x), scores, rtol=1e-14)
        assert_allclose(model.decision_function(x), reference.decision_function(x), atol=1e-14)
        assert_array_equal(model.predict(x), reference.predict(x))
    # Bootstrap can omit the exceptional row even when drawing four rows.
    boot = clone(model).set_params(bootstrap=np.bool_(True))
    boot_scores = [boot.set_params(random_state=seed).fit(x).score_samples(x) for seed in range(12)]
    assert any(np.ptp(s) == 0. for s in boot_scores)
    assert any(np.ptp(s) > 0. for s in boot_scores)
    np.testing.assert_allclose(restore(boot).score_samples(x), boot_scores[-1], rtol=0, atol=0)
    assert any(np.ptp(Reference(**options, max_samples=4, random_state=seed, bootstrap=True)
                      .fit(x).score_samples(x)) == 0. for seed in range(12))


@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("fraction", [np.float64(.25), .7, 1.])
def test_fractional_samples_use_the_reference_count_and_preserve_seeded_rows(bootstrap, fraction):
    x = np.arange(69.).reshape(23, 3)
    options = dict(bootstrap=bootstrap, random_state=11, n_estimators=7)
    count = Reference(max_samples=fraction, **options).fit(x).max_samples_
    model = IsolationForest(max_samples=fraction, **options).fit(x)
    assert model.max_samples_ == count
    integer = clone(model).set_params(max_samples=count).fit(x)
    assert_array_equal(model.score_samples(x), integer.score_samples(x))
    for bad in (0., .01, 1.1, np.inf, np.nan):
        with pytest.raises(ValueError, match="max_samples"):
            model.set_params(max_samples=bad).fit(x)
    assert_array_equal(model.score_samples(x), integer.score_samples(x))


@pytest.mark.parametrize("bootstrap", [True, False])
@pytest.mark.parametrize("columns", [1, 3, .4, 1e-5, .99, 1., 100])
def test_feature_draws_match_reference_and_survive_reload(bootstrap, columns):
    x = np.random.default_rng(644).normal(size=(127, 100))
    options = dict(max_features=columns, bootstrap=bootstrap, max_samples=.8,
                   n_estimators=9, random_state=42)
    ref = Reference(**options).fit(x)
    model = IsolationForest(**options).fit(x)
    assert_array_equal(model.estimators_features_, ref.estimators_features_)
    score = model.score_samples(x)
    restored = pickle.loads(pickle.dumps(model))
    restored.set_params(n_estimators=1, max_features=2)
    restored.estimators_features_[0][0] = -1
    assert_array_equal(restored.estimators_features_, ref.estimators_features_)
    assert_array_equal(restored.score_samples(x), score)
    assert_array_equal(clone(model).fit(sparse.csr_array(x)).score_samples(x), score)
    if len(ref.estimators_features_[0]) == x.shape[1]:
        assert_array_equal(model.set_params(max_features=1.).fit(x).score_samples(x), score)


@pytest.mark.parametrize("bootstrap", [True, False])
def test_an_isolation_tree_ignores_excluded_features_at_fit_and_prediction(bootstrap):
    rng = np.random.default_rng(644)
    x = rng.choice([0., 0., -1., 2., np.nan], (101, 17))
    model = IsolationForest(bootstrap=bootstrap, max_features=5, random_state=7,
                            n_estimators=1, contamination=.2).fit(x)
    columns, = model.estimators_features_
    changed = rng.normal(size=x.shape)
    changed[:, columns] = x[:, columns]
    refit = clone(model).fit(sparse.csr_matrix(changed))
    assert model.offset_ == refit.offset_
    assert_array_equal(model.decision_function(x), refit.decision_function(changed))
    assert_array_equal(model.predict(changed), model.predict(x))
    for bad in (0, 18, 0., 1.1, np.nan, np.inf, None, "sqrt"):
        with pytest.raises(ValueError, match="max_features"):
            refit.set_params(max_features=bad).fit(x)
    assert_array_equal(model.score_samples(x), refit.score_samples(x))


def test_bootstrap_default_when_loading_a_model_without_the_parameter():
    x = [[np.nan], [0.], [0.], [0.]]
    model = IsolationForest(n_estimators=1, random_state=0).fit(x)
    scores = model.score_samples(x)
    del model.bootstrap  # The Python state of a pickle saved before this parameter.
    del model.max_features
    old = pickle.loads(pickle.dumps(model))
    assert old.get_params()["bootstrap"] is True
    assert old.get_params()["max_features"] == 1.
    assert clone(old).bootstrap is True
    assert_array_equal(old.score_samples(x), scores)
    with pytest.raises(ValueError, match="bootstrap must be a boolean"):
        old.set_params(bootstrap="false").fit(x)
    assert_array_equal(old.score_samples(x), scores)
    assert_array_equal(old.set_params(bootstrap=True).fit(x).score_samples(x), scores)


def test_isolation_reloads_missing_routes_and_contamination_threshold(restore):
    rng = np.random.default_rng(162)
    x = rng.normal(size=(123, 6))[:, ::-1]
    x[::4, :3] = np.nan
    x[:, -1] = np.nan
    q = rng.normal(size=(43, 6))
    q[::5] = np.nan
    q[-1] = 10.
    model = IsolationForest(n_estimators=23, max_samples=53, contamination=.2, random_state=17)
    labels = model.fit_predict(x)
    assert_array_equal(labels, model.predict(x))
    assert_allclose(model.offset_, np.percentile(model.score_samples(x), 20), rtol=1e-14)
    before = model.score_samples(q)
    model.set_params(max_samples=1, contamination="auto")
    saved = restore(model)
    assert saved._model is not model._model
    assert saved.offset_ == model.offset_
    assert saved.max_samples_ == 53
    assert_array_equal(saved.score_samples(q), before)
    assert_array_equal(saved.decision_function(q), before - model.offset_)
    assert_array_equal(saved.predict(q), np.where(before < model.offset_, -1, 1))
    saved.fit(x)
    assert_array_equal(saved.score_samples(q), -.5)
    assert_array_equal(model.score_samples(q), before)
    assert np.ptp(before) > 0.


def test_sparse_missing_stored_and_implicit_zero_survive_reload(restore):
    # A duplicate coordinate sums to zero. Leave the caller's original
    # compressed buffers intact while fitting and predicting.
    x = sparse.csr_matrix(([np.nan, 4., -4., 0.], [0, 0, 0, 0], [0, 1, 3, 4, 4]), shape=(4, 1))
    q = sparse.csc_array([[0.], [1.], [np.nan]])
    model = IsolationForest(n_estimators=1, random_state=0)
    assert_array_equal(model.fit_predict(x), [-1, 1, 1, 1])
    saved = restore(model)
    assert_array_equal(saved.predict(q), [1, -1, -1])
    assert_array_equal(saved.score_samples(q), model.score_samples(q.toarray()))
    assert_array_equal(saved.decision_function(x.toarray()), model.decision_function(x))
    assert not x.has_canonical_format
    assert_array_equal(x.data, [np.nan, 4., -4., 0.])


@pytest.mark.parametrize("exception,splits", [(1., [32, 32, 32]), (np.nan, [12, 0, 0])])
def test_storage_alone_changes_the_pinned_reference_with_a_missing_reading(exception, splits):
    # No bootstrap in the reference, so all four rows are always present.
    # The sparse partitioner in scikit-learn 1.10.0 does not count missing
    # observations when deciding if the feature is constant.
    x = np.array([[exception], [0.], [0.], [0.]])
    q = np.array([[0.], [1.], [np.nan]])
    counts = np.zeros(3, dtype=int)
    for seed in range(32):
        opts = dict(n_estimators=1, random_state=seed)
        expected = IsolationForest(**opts).fit(x).score_samples(q)
        for i, train in enumerate((x, sparse.csr_array(x), sparse.csc_matrix(x))):
            ref = Reference(**opts).fit(train)
            counts[i] += ref.estimators_[0].tree_.node_count > 1
            assert_array_equal(ref.score_samples(q), ref.score_samples(sparse.csr_matrix(q)))
            # Keep our own draws fixed across storage, including the NaN.
            assert_array_equal(IsolationForest(**opts).fit(train).score_samples(q), expected)
    assert_array_equal(counts, splits)


@pytest.mark.parametrize("container", [sparse.csr_array, sparse.csc_matrix, sparse.coo_array])
@pytest.mark.parametrize("bootstrap", [True, False])
def test_changing_storage_does_not_change_the_random_draws(container, bootstrap, restore):
    rng = np.random.default_rng(2026)
    x = rng.choice([0., 0., 0., 1., -2., np.nan], size=(203, 15))
    x[:, 0] = np.nan
    x[:, 1] = 0.
    options = dict(n_estimators=13, max_samples=64, contamination=.1, random_state=5,
                   bootstrap=bootstrap)
    dense = IsolationForest(**options).fit(x)
    compressed = IsolationForest(**options).fit(container(x))
    q = rng.choice([0., -1., np.nan, 4.], size=(31, 15))
    assert dense.offset_ == compressed.offset_
    for method in ("score_samples", "decision_function", "predict"):
        expected = getattr(dense, method)(q)
        assert_array_equal(getattr(dense, method)(container(q)), expected)
        assert_array_equal(getattr(compressed, method)(q), expected)
    assert_array_equal(restore(compressed).score_samples(q), dense.score_samples(q))
    for bad in (sparse.csr_array([[np.inf]]), sparse.csc_matrix([[1j]])):
        with pytest.raises(ValueError):
            compressed.fit(bad)
    with pytest.raises(ValueError, match="features"):
        compressed.predict(container(q[:, :-1]))


def test_invalid_data_do_not_replace_a_fitted_isolation_forest():
    model = IsolationForest(n_estimators=1, random_state=0)
    with pytest.raises(NotFittedError):
        model.predict([[0.]])
    model.fit([[np.nan], [0.], [0.], [0.]])
    for bad in ([[np.inf]], [[-np.inf]], [[1j]], np.ones((0, 1)), np.ones((1, 0)), [1.]):
        for operation in (model.fit, model.predict, model.decision_function, model.score_samples):
            with pytest.raises(ValueError):
                operation(bad)
    with pytest.raises(ValueError, match="features"):
        model.score_samples([[0., 1.]])
    for c in (np.nan, 0., .51):
        with pytest.raises(ValueError, match="contamination"):
            model.set_params(contamination=c).fit([[0., 1.]])
    assert_array_equal(model.predict([[np.nan], [0.]]), [-1, 1])


def test_isolation_rejects_invalid_version_and_nonfinite_split_before_scoring():
    model = IsolationForest(n_estimators=1, random_state=0).fit([[np.nan], [0.], [0.], [0.]])
    restore, (version, cls, data) = model._model.__reduce__()
    assert version == 1
    with pytest.raises(ValueError, match="version"):
        restore(2, cls, data)
    # CBOR encodes this zero threshold as a half. Substitute +infinity
    # without changing the length or the rest of the valid tree.
    field = b"threshold\xf9\x00\x00"
    assert data.count(field) == 1
    with pytest.raises(ValueError, match="invalid fitted model"):
        restore(1, cls, data.replace(field, b"threshold\xf9\x7c\x00"))


def test_isolation_fresh_process_and_upstream_checks(tmp_path):
    # Keep estimator_checks' experimental imports out of the catalog tests.
    model = IsolationForest(n_estimators=1, random_state=0).fit([[np.nan], [0.], [0.], [0.]])
    path = tmp_path / "isolation.pkl"
    path.write_bytes(pickle.dumps(model))
    subprocess.run([sys.executable, __file__, str(path)], check=True, timeout=60)


if __name__ == "__main__":
    from sklearn.utils.estimator_checks import (
        check_estimator_sparse_array, check_estimator_sparse_matrix, check_estimator_sparse_tag,
        check_estimators_pickle, check_outliers_fit_predict, check_outliers_train,
    )

    with open(sys.argv[1], "rb") as stream:
        loaded = pickle.load(stream)
    assert_array_equal(loaded.predict(sparse.csr_array([[np.nan], [0.]])), [-1, 1])
    for check in (check_estimators_pickle, check_outliers_fit_predict, check_outliers_train,
                  check_estimator_sparse_matrix, check_estimator_sparse_array, check_estimator_sparse_tag):
        check("IsolationForest", IsolationForest(n_estimators=17))
