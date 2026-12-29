"""Sparse feature rows and sparse distance graphs have different zeros."""
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import neighbors as reference
from sklearn.neighbors import NearestNeighbors as Reference

import sklearn_rust as rust
from sklearn_rust import CountVectorizer, NearestNeighbors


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


@pytest.mark.parametrize("name", [
    "KNeighborsClassifier", "KNeighborsRegressor",
    "RadiusNeighborsClassifier", "RadiusNeighborsRegressor",
])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_supervised_mixed_storage_matches_reference_and_reloads(name, weights, restore):
    rng = np.random.default_rng(731)
    x = rng.normal(size=(137, 7))
    q = rng.normal(size=(17, 7))
    for rows in (x, q):
        rows[:, 2:] *= rng.random(size=rows[:, 2:].shape) > .6
    classifier = name.endswith("Classifier")
    y = np.where(np.arange(len(x)) % 2, "measured", "missing") if classifier else x[:, 0]
    options = {"n_neighbors": 4} if name.startswith("K") else {"radius": 4.5}
    expected = getattr(reference, name)(weights=weights, algorithm="brute", **options).fit(x, y)
    for train in (np.asarray, sparse.csr_array, sparse.coo_matrix):
        model = getattr(rust, name)(weights=weights, **options).fit(train(x), y)
        saved = restore(model)
        for query in (q, sparse.csc_matrix(q)):
            pred = expected.predict(query)
            for fitted in (model, saved):
                if classifier:
                    assert_array_equal(fitted.predict(query), pred)
                    assert_allclose(fitted.predict_proba(query), expected.predict_proba(query), atol=1e-13)
                else:
                    assert_allclose(fitted.predict(query), pred, atol=1e-13)
            query_method = "kneighbors_graph" if name.startswith("K") else "radius_neighbors_graph"
            kwargs = {} if name.startswith("K") else {"sort_results": True}
            graph = getattr(saved, query_method)(query, mode="distance", **kwargs)
            control = getattr(expected, query_method)(query, mode="distance", **kwargs)
            assert_array_equal(graph.indptr, control.indptr)
            assert_array_equal(graph.indices, control.indices)
            assert_allclose(graph.data, control.data, atol=1e-13)


@pytest.mark.parametrize("copies", [1, 2])
def test_repeating_all_inverse_distance_votes_preserves_the_tie(copies, restore):
    x = np.tile([[1.], [2.], [3.], [6.]], (copies, 1))
    y = [90, 7, 7, 7] * copies
    for scheme in (rust.KNeighborsClassifier(len(y), weights="distance"),
                   rust.RadiusNeighborsClassifier(radius=6., weights="distance")):
        for rows in (x, sparse.csr_matrix(x)):
            fit = restore(scheme.fit(rows, y))
            for q in (np.zeros((1, 1)), sparse.csr_array((1, 1))):
                assert_array_equal(fit.predict(q), [7])
                assert_array_equal(fit.predict_proba(q), [[.5, .5]])


def test_sparse_wide_models_keep_exact_matches_and_empty_balls(restore):
    width = 2**32 + 1
    x = sparse.csr_array(([0., 4., 9.], [0, width - 1, width - 1], [0, 0, 1, 2, 3]),
                         shape=(4, width))
    zeros = sparse.csr_array((1, width))
    unseen = sparse.csr_array(([2.], [width - 1], [0, 1]), shape=(1, width))
    y = [41, 7, 50, 50]
    model = rust.KNeighborsClassifier(3, weights="distance").fit(x, y)
    saved = restore(model)
    x.data[:] = 123.
    for fitted in (model, saved):
        assert_array_equal(fitted.kneighbors(zeros, return_distance=False), [[0, 1, 2]])
        assert_array_equal(fitted.predict(zeros), [7])
        assert_array_equal(fitted.predict_proba(zeros), [[.5, .5, 0.]])
        with pytest.raises(ValueError, match="feature"):
            fitted.predict(sparse.csr_array((1, 2)))
    ball = restore(rust.RadiusNeighborsClassifier(radius=0., outlier_label=7).fit(x, y))
    assert_array_equal(ball.predict(unseen), [7])
    assert_array_equal(ball.predict_proba(unseen), [[1., 0., 0.]])
    mean = restore(rust.RadiusNeighborsRegressor(radius=0.).fit(x, y))
    with pytest.warns(UserWarning, match="No neighbors"):
        assert np.isnan(mean.predict(unseen)).all()


@pytest.mark.parametrize("contamination", ["auto", .08])
def test_sparse_outlier_self_exclusion_and_novelty(contamination, restore):
    rng = np.random.default_rng(162)
    x = rng.normal(size=(101, 8))
    q = rng.normal(size=(17, 8))
    x[:, 4:] *= rng.integers(2, size=x[:, 4:].shape)
    x[1] = x[0]  # Duplicate coordinates still represent separate rows.
    args = dict(n_neighbors=6, contamination=contamination)
    for novelty in (False, True):
        control = reference.LocalOutlierFactor(**args, novelty=novelty, algorithm="brute")
        model = rust.LocalOutlierFactor(**args, novelty=novelty)
        rows = sparse.csr_array(x)
        if novelty:
            control.fit(x)
            model.fit(rows)
            saved = restore(model)
            for query in (q, sparse.coo_matrix(q)):
                assert_allclose(saved.score_samples(query), control.score_samples(query), atol=1e-12)
                assert_allclose(saved.decision_function(query), control.decision_function(query), atol=1e-12)
                assert_array_equal(saved.predict(query), control.predict(query))
        else:
            assert_array_equal(model.fit_predict(rows), control.fit_predict(x))
        assert_allclose(model.negative_outlier_factor_, control.negative_outlier_factor_, atol=1e-12)
        assert_allclose(model.offset_, control.offset_, atol=1e-12)
        ids = model.kneighbors(return_distance=False)
        assert ids[0, 0] == 1 and ids[1, 0] == 0
        assert not np.any(ids == np.arange(len(x))[:, None])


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
