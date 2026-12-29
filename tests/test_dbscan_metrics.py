"""Check neighborhoods through core rows as well as the cluster labels."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse
from sklearn.base import clone, get_tags
from sklearn.cluster import DBSCAN as Reference

from sklearn_rust import DBSCAN


@pytest.mark.parametrize("options", [
    dict(metric="l1", eps=7.), dict(metric="manhattan", eps=5.),
    dict(metric="cityblock", eps=7.), dict(metric="l2", eps=5.),
    dict(metric="sqeuclidean", eps=25.), dict(metric="minkowski", p=np.int64(1), eps=5.),
    dict(metric="minkowski", metric_params={"p": 3.}, eps=4.6),
    dict(metric="cosine", eps=.1),
])
def test_metrics_keep_signed_core_decisions_and_sparse_components(options, restore):
    x = np.array([[0., 0.], [3., 4.], [6., 8.], [30., 40.], [0., 0.], [-1., -1.]])
    weights = [3, 1, -2, 4, 0, 2]
    expected = Reference(min_samples=3, algorithm="brute", **options).fit(x, sample_weight=weights)
    model = DBSCAN(min_samples=3, **options)
    for rows in (x, sparse.coo_array(x), sparse.csc_matrix(x)):
        assert_array_equal(clone(model).fit_predict(rows, sample_weight=weights), expected.labels_)
        model.fit(rows, sample_weight=weights)
        saved = restore(model)
        assert clone(saved).get_params() == model.get_params()
        assert_array_equal(saved.labels_, expected.labels_)
        assert_array_equal(saved.core_sample_indices_, expected.core_sample_indices_)
        values = saved.components_
        if sparse.issparse(rows) and len(expected.core_sample_indices_):
            assert values.format == "csr"
            values = values.toarray()
        assert_array_equal(values, expected.components_)


def test_precomputed_uses_distances_and_validates_before_replacing_state(restore):
    d = np.array([[0, 1, 1], [1, 0, 8], [1, 8, 0]], dtype=np.int32)
    model = DBSCAN(1., min_samples=3, metric="precomputed")
    weights = [5., -2., -2.]
    ref = Reference(**model.get_params()).fit(d, sample_weight=weights)
    saved = restore(model.fit(d, sample_weight=weights))
    assert get_tags(saved).input_tags.pairwise
    assert not get_tags(saved).input_tags.sparse
    assert_array_equal(saved.labels_, [0, 0, 1])
    assert_array_equal(saved.core_sample_indices_, ref.core_sample_indices_)
    assert_array_equal(saved.components_, d[[1, 2]])
    assert saved.components_.dtype == d.dtype
    assert not np.shares_memory(saved.components_, d)
    for bad in (d[:, :2], np.eye(2), [[0, 1], [2, 0]], -d, sparse.csr_matrix(d)):
        with pytest.raises(ValueError):
            saved.fit(bad)
        assert_array_equal(saved.labels_, ref.labels_)
    saved.set_params(metric="manhattan")
    assert not get_tags(saved).input_tags.pairwise
    assert get_tags(saved).input_tags.sparse
    assert_array_equal(saved.fit_predict(sparse.csr_matrix(d)), [-1, -1, -1])


def test_metric_params_override_p_without_changing_constructor_values():
    x = [[0., 0.], [3., 4.]]
    params = {"p": 1}
    model = DBSCAN(5., min_samples=2, metric="minkowski", p=2, metric_params=params)
    with pytest.warns(SyntaxWarning, match="metric_params"):
        assert_array_equal(model.fit_predict(x), [-1, -1])
    assert model.p == 2 and model.metric_params is params
    assert_array_equal(model.set_params(metric_params=None).fit_predict(x), [0, 0])


@pytest.mark.parametrize("options", [
    dict(metric="other"), dict(metric=None), dict(metric_params={"p": 2}),
    dict(metric_params=[]), dict(metric="minkowski", metric_params={"w": [1.]}),
    *[dict(metric="minkowski", p=v) for v in (None, 0, .75, True, "2", np.nan, np.inf)],
])
def test_invalid_metrics_leave_the_last_partition_intact(options):
    x = [[0.], [1.], [2.]]
    model = DBSCAN(1., min_samples=3).fit(x)
    with pytest.raises(ValueError):
        model.set_params(**options).fit(x)
    assert_array_equal(model.labels_, [0, 0, 0])
    assert_array_equal(model.core_sample_indices_, [1])


def test_legacy_euclidean_fit_can_be_cloned_and_refitted(restore):
    x = [[0., 0.], [3., 4.]]
    model = DBSCAN(5., min_samples=2).fit(x)
    del model.metric, model.p, model.metric_params
    saved = restore(model)
    assert_array_equal(saved.labels_, [0, 0])
    assert clone(saved).get_params() == DBSCAN(5., min_samples=2).get_params()
    assert_array_equal(saved.set_params(metric="manhattan").fit_predict(x), [-1, -1])
