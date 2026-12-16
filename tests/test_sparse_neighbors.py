"""Sparse feature rows and sparse distance graphs have different zeros."""
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import neighbors
from sklearn.neighbors import NearestNeighbors as Reference

from sklearn_rust import CountVectorizer, KNeighborsTransformer, NearestNeighbors, RadiusNeighborsTransformer


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
@pytest.mark.parametrize("train,query", [
    (sparse.csr_array, np.asarray), (np.asarray, sparse.csc_matrix),
    (sparse.csc_array, sparse.csr_matrix), (sparse.coo_matrix, sparse.csr_array),
])
def test_mixed_rows_match_brute_force_before_and_after_reload(metric, train, query):
    rng = np.random.default_rng(162)
    x = rng.normal(size=(135, 9))
    q = rng.normal(size=(19, 9))
    # Keep a few continuous features to avoid accidental ties at the cutoff.
    for a in (x, q):
        a[:, 3:] *= rng.integers(2, size=a[:, 3:].shape)
    args = dict(n_neighbors=5, radius=2.5, metric=metric)
    model = NearestNeighbors(**args).fit(train(x))
    loaded = pickle.loads(pickle.dumps(model))
    expected = Reference(algorithm="brute", **args).fit(train(x))
    assert loaded.n_features_in_ == 9 and loaded.n_samples_fit_ == len(x)
    for z in (None, query(q)):
        d, ids = expected.kneighbors(z)
        for search in (model, loaded):
            actual, rows = search.kneighbors(z)
            assert_array_equal(rows, ids)
            assert_allclose(actual, d, atol=1e-12)
        for method, options in (("kneighbors_graph", {}), ("radius_neighbors_graph", {"sort_results": True})):
            a = getattr(loaded, method)(z, mode="distance", **options)
            b = getattr(expected, method)(z, mode="distance", **options)
            assert_array_equal(a.indptr, b.indptr)
            assert_array_equal(a.indices, b.indices)
            assert_allclose(a.data, b.data, atol=1e-12)


@pytest.mark.parametrize("transformer,options", [
    (KNeighborsTransformer, {"n_neighbors": 1}),
    (RadiusNeighborsTransformer, {"radius": 1.1}),
])
@pytest.mark.parametrize("mode", ["distance", "connectivity"])
def test_sparse_transformers_keep_zero_edges_and_training_columns(transformer, options, mode, restore):
    x = np.array([[1., 0.], [0., 0.], [0., 3.]])
    q = np.array([[0., 0.], [0., 2.], [7., 0.]])
    ref = getattr(neighbors, transformer.__name__)(algorithm="brute", mode=mode, **options).fit(x)
    model = transformer(mode=mode, **options)
    fitted = model.fit_transform(sparse.coo_array(x))
    loaded = restore(model)
    with pytest.raises(ValueError):
        loaded.fit(sparse.csr_matrix([[np.nan]]))
    with pytest.raises(ValueError):
        loaded.transform(sparse.csc_array((1, 3)))
    assert_array_equal(loaded.get_feature_names_out(), ref.get_feature_names_out())
    for graph, samples in [(fitted, x), (loaded.transform(q), q),
                           (loaded.transform(sparse.csc_matrix(q)), q),
                           (model.fit(x).transform(sparse.csr_array(q)), q)]:
        expected = ref.transform(samples)
        # A dense comparison would miss a dropped diagonal or any other zero edge.
        assert sparse.isspmatrix_csr(graph) and graph.shape == expected.shape
        assert_array_equal(graph.indptr, expected.indptr)
        assert_array_equal(graph.indices, expected.indices)
        assert_array_equal(graph.data, expected.data)


def test_duplicate_coordinates_and_empty_documents_keep_original_row_ids(restore):
    # Training rows 0, 1 and 2 all represent the zero vector. Row 0 stores
    # a cancelling pair, row 1 stores a zero, and row 2 stores nothing.
    x = sparse.csr_matrix(([4., -4., 0., 1.], [0, 0, 0, 1], [0, 2, 3, 3, 4]), shape=(4, 2))
    search = NearestNeighbors(n_neighbors=1, radius=0., p=1).fit(x)
    saved = restore(search)
    assert saved._model is not search._model
    x.data[:] = 7.
    for m in (saved, search):
        assert_array_equal(m.kneighbors(return_distance=False), [[1], [0], [0], [0]])
        zeros = m.radius_neighbors_graph(mode="distance")
        assert_array_equal(zeros.indptr, [0, 2, 4, 6, 6])
        assert_array_equal(zeros.indices, [1, 2, 0, 2, 0, 1])
        assert_array_equal(zeros.data, np.zeros(6))
    saved.set_params(p=2).fit([[3., 0.], [2., 2.]])
    assert_array_equal(saved.kneighbors(sparse.csc_array((1, 2)), return_distance=False), [[1]])
    assert_array_equal(search.kneighbors([[0., 0.]], return_distance=False), [[0]])
    assert not x.has_canonical_format and x.nnz == 4


def test_fitted_vocabulary_can_send_a_new_document_to_an_empty_training_row(restore):
    counts = CountVectorizer(sparse_output=True)
    x = counts.fit_transform(["red red red", "red red blue blue", ""])
    for p, order in [(1, [2, 0, 1]), (2, [2, 1, 0])]:
        encoder, model = restore((counts, NearestNeighbors(n_neighbors=3, p=p).fit(x)))
        q = encoder.transform(["green"])
        assert sparse.issparse(x) and sparse.issparse(q) and q.nnz == 0
        graph = model.kneighbors_graph(q, mode="distance")
        assert_array_equal(graph.indices, order)
        assert graph.nnz == 3 and graph.data[0] == 0.
        assert_array_equal(model.kneighbors(encoder.transform(["red red red"]))[1][0, 0], 0)


def test_sparse_storage_cost_does_not_depend_on_the_width():
    width = 2**32 + 1
    x = sparse.csr_array(([1., 2.], [width - 1, 0], [0, 1, 2, 2]), shape=(3, width))
    q = sparse.csr_array(([1.], [width - 1], [0, 1]), shape=(1, width))
    model = NearestNeighbors(n_neighbors=2).fit(x)
    data = pickle.dumps(model)
    assert len(data) < 2048
    assert_array_equal(pickle.loads(data).kneighbors(q, return_distance=False), [[0, 2]])
    for bad in (sparse.csr_array((1, 2)), sparse.csr_array([[np.inf]])):
        with pytest.raises(ValueError):
            model.radius_neighbors(bad)


@pytest.mark.parametrize("make", [np.asarray, sparse.csr_array])
def test_shared_coordinate_can_hide_nonzero_distances_in_the_pinned_brute_force(make):
    # The geometry does not change. As the common squared coordinate
    # grows, the spacing above it is 1, 4, then 16. The norm identity can
    # lose first 1² and then 2² before the common term is subtracted.
    for power, rounded, inside in [(26, [0., 1., 2.], [2]),
                                   (27, [0., 0., 2.], [1, 2]),
                                   (28, [0., 0., 0.], [0, 1, 2])]:
        a = 2. ** power
        x, q = make([[a, 2.], [a, 1.], [a, 0.]]), make([[a, 0.]])
        args = dict(n_neighbors=3, radius=0.)
        ours = NearestNeighbors(**args).fit(x)
        reference = Reference(algorithm="brute", **args).fit(x)
        assert_array_equal(ours.kneighbors(q)[0][0], [0., 1., 2.])
        assert_array_equal(ours.radius_neighbors_graph(q).indices, [2])
        assert_array_equal(reference.kneighbors(q)[0][0], rounded)
        assert_array_equal(np.sort(reference.radius_neighbors_graph(q).indices), inside)
        control = Reference(algorithm="brute", metric="manhattan", **args).fit(x)
        assert_array_equal(control.kneighbors(q)[0][0], [0., 1., 2.])
