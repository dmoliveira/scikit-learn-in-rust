"""Sparse class means and medians count empty rows, including after a restart."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse
from sklearn.base import clone
from sklearn.neighbors import NearestCentroid as Reference

import sklearn_rust as rust


@pytest.mark.parametrize("factory", [np.asarray, sparse.coo_matrix, sparse.csc_array])
def test_manhattan_median_ties_and_refits(factory, restore):
    rows = factory([[0.], [0.], [9.], [5.], [6.], [7.]])
    labels = ["a", "a", "a", "b", "b", "b"]
    query = np.array([[2.], [3.], [4.], [5.]])
    model = rust.NearestCentroid("manhattan").fit(rows, labels)
    ref = Reference(metric="manhattan").fit(rows, labels)
    assert_array_equal(model.centroids_, [[0.], [6.]])
    assert_array_equal(model.centroids_, ref.centroids_)
    saved = restore(model)
    assert clone(saved).metric == "manhattan"
    for q in (query, sparse.csr_matrix(query)):
        assert_array_equal(saved.predict(q), ["a", "a", "b", "b"])
        assert_array_equal(saved.predict(q), ref.predict(q))
    for bad in ("cityblock", "sqeuclidean", None, True):
        with pytest.raises(ValueError, match="metric"):
            saved.set_params(metric=bad).fit(rows, labels)
        assert_array_equal(saved.predict(query), model.predict(query))
    saved.set_params(metric="euclidean")
    assert_array_equal(saved.predict(query), model.predict(query))
    saved.fit(rows, labels)
    assert_array_equal(saved.centroids_, [[3.], [6.]])
    assert_array_equal(saved.predict(query), ["a", "a", "a", "b"])
    del saved.metric
    assert clone(restore(saved)).metric == "euclidean"


def test_manhattan_csr_medians_and_predictions_never_expand_the_feature_rows(monkeypatch):
    x = sparse.csr_matrix([[0., 1.], [0., 3.], [0., -2.], [8., 0.], [-6., 0.], [12., 2.]])
    q = sparse.csr_matrix([[0., 0.], [0., 1.], [0., -1.]])
    monkeypatch.setattr(sparse.csr_matrix, "toarray", lambda *_: pytest.fail("densified CSR"))
    model = rust.NearestCentroid(metric="manhattan").fit(x, [1, 1, 2, 1, 1, 2])
    assert_array_equal(model.centroids_, [[0., .5], [6., 0.]])
    assert_array_equal(model.predict(q), [1, 1, 1])


@pytest.mark.parametrize("train,query", [
    (np.asarray, sparse.csc_array),
    (sparse.csr_array, np.asarray),
    (sparse.csc_array, sparse.csr_matrix),
    (sparse.csr_matrix, sparse.csc_matrix),
    (sparse.csc_matrix, sparse.csr_array),
])
def test_centroid_exact_tie_and_unbalanced_columns(train, query):
    x = train([[4, 1], [0, 0], [6, 3], [2, 0]])
    y = ["green", "amber", "green", "amber"]
    q = query([[0, 0], [3, 1], [4, 2]])
    ref = Reference().fit(x, y)
    model = rust.NearestCentroid().fit(x, y)
    assert_array_equal(model.classes_, ["amber", "green"])
    assert_array_equal(model.centroids_, [[1., 0.], [5., 2.]])
    assert_array_equal(model.centroids_, ref.centroids_)
    assert_array_equal(model.predict(q), ["amber", "amber", "green"])
    assert_array_equal(model.predict(q), ref.predict(q))


def test_empty_training_document_changes_the_label_for_an_unknown_word(restore):
    docs = ["red red", "", "blue", "blue blue"]
    labels = [99, 99, 7, 7]
    model = rust.Pipeline([("words", rust.CountVectorizer(sparse_output=True)),
                           ("means", rust.NearestCentroid())]).fit(docs, labels)
    saved = restore(model)
    query = ["green", "red", "blue"]
    words, means = saved.named_steps.values()
    assert_array_equal(words.get_feature_names_out(), ["blue", "red"])
    assert words.transform(query).nnz == 2
    assert_array_equal(means.centroids_, [[1.5, 0.], [0., 1.]])
    assert_array_equal(saved.predict(query), [99, 99, 7])
    model.fit(["red red", "blue", "blue blue"], [99, 7, 7])
    assert_array_equal(model.predict(query), [7, 99, 7])
    assert_array_equal(saved.predict(query), [99, 99, 7])


@pytest.mark.parametrize("layout", ["coo", "csr", "csc"])
def test_repeated_integer_readings_are_widened_before_summing(layout):
    # The first row contains 200, not int8(-56). Test fit and query separately.
    data = np.array([100, 100, 0, 2, 2], dtype=np.int8)
    rows = [0, 0, 1, 2, 3]
    if layout == "coo":
        x = sparse.coo_matrix((data, (rows, [0] * 5)), shape=(4, 1))
    elif layout == "csr":
        x = sparse.csr_array((data, [0] * 5, [0, 2, 3, 4, 5]), shape=(4, 1))
    else:
        x = sparse.csc_matrix((data, rows, [0, 5]), shape=(4, 1))
    lo, hi = 2**63, 2**63 + 1
    model = rust.NearestCentroid().fit(x, [hi, hi, lo, lo])
    assert_array_equal(model.centroids_, [[2.], [100.]])
    assert model.predict(x).tolist() == [hi, lo, lo, lo]
    assert x.nnz == 5
    assert_array_equal(x.data, [100, 100, 0, 2, 2])


def test_compensation_keeps_the_same_decision_on_both_sides_of_a_storage_change():
    x = [[1e15], [1.], [-1e15], [0.], [0.]]
    y = [99, 99, 99, 7, 7]
    q = [[0.16]]
    # The exact boundary is 1/6. In the pinned CSR reference each input
    # is divided by three before summation; its boundary becomes 0.15625.
    assert_array_equal(Reference().fit(x, y).predict(q), [7])
    reference = Reference().fit(sparse.csr_matrix(x), y)
    assert_array_equal(reference.centroids_, [[0.], [0.3125]])
    assert_array_equal(reference.predict(q), [99])
    for build in (np.asarray, sparse.csr_matrix, sparse.csc_array):
        model = rust.NearestCentroid().fit(build(x), y)
        assert_array_equal(model.centroids_, [[0.], [1 / 3]])
        assert_array_equal(model.predict(build(q)), [7])


def test_bad_sparse_refit_does_not_replace_the_fitted_labels_or_width():
    model = rust.NearestCentroid().fit([[1.], [-1.]], ["right", "left"])
    bad = sparse.csr_array([[np.nan, 1.], [2., 0.]])
    with pytest.raises(ValueError, match="finite"):
        model.fit(bad, [1, 2])
    with pytest.raises(ValueError, match="expecting 1 features"):
        model.predict(sparse.csr_array((3, 2)))
    assert_array_equal(model.predict(sparse.csr_matrix([[0.]])), ["left"])
