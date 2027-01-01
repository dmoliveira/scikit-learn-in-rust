"""Invariants and independent scikit-learn checks for local and global maps."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix
from sklearn import manifold
from sklearn.base import clone
from sklearn.metrics import pairwise_distances

import sklearn_rust as rust
from sklearn_rust.manifold import smacof


def gram(x):
    return x @ x.T


@pytest.mark.parametrize("method", ["auto", "D", "FW"])
@pytest.mark.parametrize("neighbors", [4, 18])
def test_isomap_path_solver_and_failed_refit(method, neighbors):
    x = np.random.default_rng(167).normal(size=(36, 4))
    x[1] = x[0]
    opts = dict(n_neighbors=neighbors, path_method=method)
    fit = clone(rust.Isomap(**opts)).fit(csr_matrix(x))
    ref = manifold.Isomap(**opts, eigen_solver="dense").fit(x)
    assert fit.get_params()["path_method"] == method
    assert_allclose(fit.dist_matrix_, ref.dist_matrix_, atol=1e-12)
    before = fit.transform(x[:4])
    with pytest.raises(ValueError, match="path_method"):
        fit.set_params(path_method="unknown").fit(x)
    assert_allclose(fit.transform(x[:4]), before, rtol=0, atol=0)


@pytest.mark.parametrize("storage", ["dense", "sparse", "precomputed"])
def test_isomap_rounded_paths_and_mixed_queries(storage):
    rng = np.random.default_rng(162)
    x = rng.normal(size=(37, 5)).astype(np.float32)
    q = rng.normal(size=(6, 5)).astype(np.float32)
    d = pairwise_distances(q.astype(float), x.astype(float))
    metric = "euclidean"
    if storage == "precomputed":
        metric = storage
        x, q = pairwise_distances(x), d.astype(np.float32)
        d = q.astype(float)
    elif storage == "sparse":
        x, q = csr_matrix(x), csr_matrix(q)
    model = rust.Isomap(n_neighbors=5, metric=metric)
    z = model.fit_transform(x)
    assert z.dtype == model.dist_matrix_.dtype == model.eigenvalues_.dtype == np.float32
    near = np.argsort(d, axis=1)[:, :5]
    paths = (np.take_along_axis(d, near, axis=1)[:, :, None] + model.dist_matrix_[near]).min(axis=1)
    block = -.5 * (paths**2 - (model.dist_matrix_.astype(float)**2).mean(axis=0))
    expected = (block - block.mean(axis=1, keepdims=True)) @ z.astype(float) / model.eigenvalues_
    for dtype in (np.float32, np.float64):
        actual = model.transform(q.astype(dtype))
        assert actual.dtype == dtype
        assert_allclose(actual, expected, atol=1e-12)
    model.fit(x.astype(float))
    assert model.transform(q).dtype == np.float64


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "manhattan", "precomputed"])
def test_principal_coordinates(metric):
    x = np.random.default_rng(617).normal(size=(31, 5))
    data = pairwise_distances(x) if metric == "precomputed" else x
    ref = manifold.ClassicalMDS(3, metric=metric).fit(data)
    for a in ([data] if metric == "precomputed" else [x, csr_matrix(x)]):
        fit = rust.ClassicalMDS(3, metric=metric).fit(a)
        assert_allclose(fit.dissimilarity_matrix_, ref.dissimilarity_matrix_, atol=1e-13)
        assert_allclose(fit.eigenvalues_, ref.eigenvalues_, atol=1e-11)
        assert_allclose(fit.embedding_, ref.embedding_, atol=1e-11)
        assert clone(fit).get_params() == fit.get_params()


@pytest.mark.parametrize("metric_mds", [True, False])
@pytest.mark.parametrize("normalized", ["auto", True, False])
@pytest.mark.parametrize("start", ["classical_mds", "random"])
def test_stress_majorization(metric_mds, normalized, start):
    x = np.random.default_rng(36).normal(size=(28, 5))
    options = dict(metric_mds=metric_mds, normalized_stress=normalized, init=start,
                   n_init=3 if start == "random" else 1, random_state=18, max_iter=75)
    ours, ref = rust.MDS(**options), manifold.MDS(**options)
    z, w = ours.fit_transform(x), ref.fit_transform(x)
    assert_allclose(gram(z), gram(w), atol=1e-8)
    assert_allclose(ours.stress_, ref.stress_, atol=1e-10)
    assert ours.n_iter_ == ref.n_iter_
    assert clone(ours).get_params() == ours.get_params()


def test_ordinal_ties_missing_pairs_and_supplied_start():
    rng = np.random.default_rng(71)
    d = np.round(pairwise_distances(rng.normal(size=(25, 4))) * 2)
    d[2, 8] = d[8, 2] = 0.
    options = dict(init=rng.normal(size=(25, 3)), metric=False, max_iter=28, return_n_iter=True)
    z, loss, steps = smacof(d, **options)
    w, stress, it = manifold.smacof(d, **options)
    assert_allclose(z, w, atol=2e-10)
    assert_allclose(loss, stress, atol=1e-12)
    assert steps == it


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "manhattan", "precomputed"])
@pytest.mark.parametrize("radius", [False, True])
def test_isomap_distances_and_held_out_projection(metric, radius):
    rng = np.random.default_rng(322)
    x = rng.normal(size=(67, 4))
    query = x[:7] + rng.normal(scale=.045, size=(7, 4))
    settings = dict(n_neighbors=7, metric=metric)
    if radius:
        settings.update(n_neighbors=None, radius=.26 if metric == "cosine" else 1.8)
    data, test = x, query
    if metric == "precomputed":
        data, test = pairwise_distances(x), pairwise_distances(query, x)
    ref = manifold.Isomap(eigen_solver="dense", **settings).fit(data)
    ours = rust.Isomap(**settings).fit(data if metric == "precomputed" else csr_matrix(data))
    assert_allclose(ours.dist_matrix_, ref.dist_matrix_, atol=1e-11)
    assert_allclose(gram(ours.embedding_), gram(ref.embedding_), atol=1e-10)
    assert_allclose(ours.transform(test) @ ours.embedding_.T,
                    ref.transform(test) @ ref.embedding_.T, atol=1e-10)
    assert_allclose(ours.reconstruction_error(), ref.reconstruction_error(), atol=1e-11)
    assert clone(ours).get_params() == ours.get_params()


@pytest.mark.parametrize("method", ["standard", "ltsa", "modified", "hessian"])
@pytest.mark.parametrize("p", [4, 15])
def test_lle_alignment_and_new_coordinates(method, p):
    rng = np.random.default_rng(82)
    x = rng.normal(size=(70, p))
    query = rng.normal(size=(9, p))
    # Keep every row in a tangent patch. On wide Gaussian data outlying
    # rows may have no incoming edges, adding unconstrained zero modes.
    if p > 12:
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        query /= np.linalg.norm(query, axis=1, keepdims=True)
    settings = dict(n_neighbors=12, n_components=2, method=method)
    ref = manifold.LocallyLinearEmbedding(eigen_solver="dense", **settings).fit(x)
    ours = rust.LocallyLinearEmbedding(**settings).fit(x)
    assert_allclose(gram(ours.embedding_), gram(ref.embedding_), atol=1e-8)
    assert_allclose(ours.transform(query) @ ours.embedding_.T,
                    ref.transform(query) @ ref.embedding_.T, atol=1e-8)
    assert_allclose(ours.reconstruction_error_, ref.reconstruction_error_, atol=1e-10)
    assert clone(ours).get_params() == ours.get_params()


@pytest.mark.parametrize("method", ["ltsa", "hessian"])
def test_uncovered_tangent_point_has_a_free_mode(method):
    x = np.random.default_rng(32).normal(size=(50, 3))
    x[-1] += 500
    fit = rust.LocallyLinearEmbedding(n_neighbors=15, n_components=1, method=method).fit(x)
    # A row in no neighborhood is unconstrained. The constant direction
    # is excluded explicitly so the free mode contrasts it with all others.
    z = fit.embedding_[:, 0]
    assert_allclose(z.sum(), 0, atol=1e-11)
    assert_allclose(z[:-1], -z[-1] / 49, atol=1e-10)
    assert_allclose(fit.reconstruction_error_, 0, atol=1e-11)


def test_invalid_manifold_options_and_queries():
    with pytest.raises(ValueError):
        rust.MDS(metric="precomputed").fit([[0, 1], [-1, 0]])
    with pytest.raises(ValueError):
        rust.Isomap(n_neighbors=2, radius=1.).fit(np.eye(5))
    with pytest.raises(ValueError):
        rust.LocallyLinearEmbedding().transform([[0, 1]])
    with pytest.raises(ValueError):
        rust.ClassicalMDS(metric="minkowski", metric_params={"p": .7}).fit(np.eye(4))
