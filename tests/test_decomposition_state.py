"""A saved basis should still score new rows and learn from the next batch."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix

import sklearn_rust as rust


@pytest.mark.parametrize("model", [
    rust.PCA(3, whiten=True, random_state=8),
    rust.TruncatedSVD(3, random_state=8),
    rust.NMF(3, shuffle=True, random_state=8),
    rust.MiniBatchNMF(3, batch_size=5, random_state=8),
], ids=["centered", "uncentered", "shuffled", "mini-batch"])
def test_sparse_fits_keep_held_out_coordinates_and_inverse(restore, model):
    rng = np.random.default_rng(20)
    x = rng.uniform(.1, 2., (39, 17))
    x[rng.random(x.shape) < .4] = 0.
    x[:, 0] += 100.
    model.fit(csr_matrix(x[:31]))
    query = csr_matrix(x[31:])
    expected = model.transform(query)  # Populate PCA's lazy centering plan.
    saved = restore(model)
    assert_array_equal(saved.transform(query), expected)
    assert_array_equal(saved.inverse_transform(expected), model.inverse_transform(expected))
    assert_array_equal(saved.transform(x[31:]), model.transform(x[31:]))


@pytest.mark.parametrize("model", [
    rust.FastICA(2, random_state=2),
    rust.FastICA(whiten=False, w_init=np.eye(4), random_state=2),
    rust.FactorAnalysis(0),
    rust.FactorAnalysis(2, rotation="varimax"),
], ids=["ica", "prewhitened", "diagonal", "rotated"])
def test_latent_maps_and_gaussian_posterior(restore, model):
    x = np.random.default_rng(141).laplace(size=(203, 4))
    train, query = x[:190], x[190:]
    if getattr(model, "whiten", None) is False:
        basis = rust.PCA(whiten=True).fit(train)
        train, query = basis.transform(train), basis.transform(query)
    model.fit(train)
    saved = restore(model)
    z = model.transform(query)
    assert_array_equal(saved.transform(query), z)
    assert_array_equal(saved.transform(csr_matrix(query)), model.transform(csr_matrix(query)))
    assert_array_equal(saved.inverse_transform(z), model.inverse_transform(z))
    if isinstance(model, rust.FactorAnalysis):
        assert_array_equal(saved.score_samples(query), model.score_samples(query))
        assert_array_equal(saved.get_precision(), model.get_precision())
    else:
        assert hasattr(saved, "whitening_") == (model.whiten is not False)
        assert_array_equal(saved.mixing_, model.mixing_)


def test_streaming_pca_keeps_the_scatter_after_a_change_of_units(restore):
    x = np.random.default_rng(4).normal(size=(62, 8))
    x[40:56] += np.arange(8)
    model = rust.IncrementalPCA(3, whiten=True).partial_fit(x[:23]).partial_fit(x[23:40])
    query = csr_matrix(x[56:])
    before = model.transform(query)
    saved = restore(model)
    assert_array_equal(saved.transform(query), before)
    saved.set_params(whiten=False).partial_fit(x[40:56])
    assert model.n_samples_seen_ == 40
    assert_array_equal(model.transform(query), before)
    model.set_params(whiten=False).partial_fit(x[40:56])
    assert saved.n_samples_seen_ == 56
    assert_array_equal(saved.var_, model.var_)
    assert_array_equal(saved.explained_variance_ratio_, model.explained_variance_ratio_)
    assert_array_equal(saved.transform(query), model.transform(query))


def test_equal_dictionaries_can_learn_differently(restore):
    # The first row leaves H=[1,1], but each denominator becomes 1+s².
    for s, answer in [(1., [4/3, 2/3]), (2., [7/6, 5/6])]:
        model = rust.MiniBatchNMF(1, init="custom", forget_factor=1.)
        model.partial_fit([[s, s]], W=[[1.]], H=[[1., 1.]])
        saved = restore(model)
        saved.partial_fit([[2., 0.]])
        assert_allclose(model.components_, [[1., 1.]], atol=1e-14, rtol=0.)
        assert_allclose(saved.components_, [answer], atol=1e-14, rtol=0.)


def test_mini_batch_nmf_keeps_discount_and_initial_loss(restore):
    x = np.random.default_rng(7).uniform(.1, 1., (43, 13))
    model = rust.MiniBatchNMF(5, batch_size=3, random_state=20, beta_loss="kullback-leibler",
                              forget_factor=.4)
    model.partial_fit(x[:10]).partial_fit(x[10:20])
    query = x[36:]
    before = model.transform(query)
    saved = restore(model)
    for branch in (saved, model):
        assert_array_equal(model.transform(query), before)
        branch.set_params(beta_loss="frobenius", forget_factor=.9, alpha_W=.1)
        branch.partial_fit(csr_matrix(x[20:36]))
    assert saved.n_steps_ == model.n_steps_ == 3
    assert_array_equal(saved.components_, model.components_)
    assert_array_equal(saved.transform(query), model.transform(query))


@pytest.mark.parametrize("start,epochs", [("fit", 0), ("fit", 3), ("partial_fit", 3)])
def test_topics_resume_sampler_and_batch_schedule(restore, start, epochs):
    x = csr_matrix(np.random.default_rng(19).poisson(.7, (46, 15)))
    model = rust.LatentDirichletAllocation(3, random_state=4, batch_size=5, max_iter=epochs,
                                          max_doc_update_iter=3, total_samples=93.)
    getattr(model, start)(x[:18])
    query = x[39:]
    before = model.transform(query, normalize=False)
    saved = restore(model)
    assert_array_equal(saved.transform(query, normalize=False), before)
    assert saved.perplexity(query) == model.perplexity(query)
    batches = model.n_batch_iter_
    for branch in (saved, model):
        assert_array_equal(model.transform(query, normalize=False), before)
        branch.set_params(batch_size=4, learning_decay=.6, random_state=37)
        branch.partial_fit(x[18:39])
    assert saved.n_batch_iter_ == model.n_batch_iter_ == batches + 6
    assert saved.n_iter_ == model.n_iter_
    assert not hasattr(saved, "bound_")
    assert_array_equal(saved.components_, model.components_)
    assert_array_equal(saved.exp_dirichlet_component_, model.exp_dirichlet_component_)
    assert_array_equal(saved.transform(query), model.transform(query))
