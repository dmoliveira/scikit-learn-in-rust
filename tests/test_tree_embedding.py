"""Column labels describe fitted tree nodes, including gaps left by splits."""
from copy import deepcopy
import pickle

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse as sp
from sklearn.base import clone, get_tags
from sklearn.ensemble import RandomTreesEmbedding as Reference
from sklearn.exceptions import NotFittedError

from sklearn_rust import RandomTreesEmbedding


TRAIN = [[0.], [1.], [2.], [3.]]
HELD = [[-.5], [1.25], [4.]]


@pytest.mark.parametrize("rows", [np.asarray, sp.csr_matrix])
def test_replacement_draws_keep_the_same_interior_cuts_after_scaling(rows, restore):
    v = np.finfo(float).max
    x = np.array([[-1.], [1.]])
    q = np.linspace(-1., 1., 33)[:, None]
    opts = dict(n_estimators=17, random_state=4, max_depth=1)
    ordinary = RandomTreesEmbedding(**opts).fit(x)
    extreme = RandomTreesEmbedding(**opts).fit(rows(v * x))
    assert ordinary.n_features_out_ == extreme.n_features_out_ == 34
    assert_array_equal(restore(extreme).apply(rows(v * q)), ordinary.apply(q))


def test_unsupervised_sparse_fit_ignores_multiple_targets():
    x = sp.csr_matrix(TRAIN)
    y = np.array([[0, 1], [1, 1], [2, 0], [1, 0]])
    for cls in (RandomTreesEmbedding, Reference):
        model = cls(n_estimators=3, random_state=4)
        assert get_tags(model).target_tags.multi_output
        expected = model.fit_transform(x)
        assert_array_equal(model.fit_transform(x, y).toarray(), expected.toarray())
        assert model.n_outputs_ == 1


@pytest.mark.parametrize("seed,leaves,train,held", [
    (4, [[2, 3, 5, 6], [1, 3, 4]], [[0, 4], [1, 5], [2, 6], [3, 6]], [[0, 4], [1, 5], [3, 6]]),
    (5, [[1, 3, 4], [2, 3, 5, 6]], [[0, 3], [1, 4], [1, 5], [2, 6]], [[0, 3], [1, 5], [2, 6]]),
])
def test_same_width_can_put_column_three_in_a_different_tree(seed, leaves, train, held):
    # The active columns are from the previous full build (ferrolearn-tree 0.5.0).
    model = RandomTreesEmbedding(n_estimators=2, max_depth=2, random_state=seed).fit(TRAIN)
    expected = [f"randomtreesembedding_{i}_{node}" for i, ids in enumerate(leaves) for node in ids]
    names = model.get_feature_names_out(["reading"])
    assert names.dtype == object and len(names) == model.n_features_out_ == 7
    assert_array_equal(names, expected)
    for x, columns in [(TRAIN, train), (HELD, held)]:
        z = model.transform(x)
        assert z.format == "csr" and z.has_canonical_format
        assert_array_equal(z.data, 1.)
        assert_array_equal(z.indptr, np.arange(len(x) + 1) * 2)
        assert_array_equal(z.indices.reshape(-1, 2), columns)
        nodes = model.apply(x)
        assert nodes.dtype == np.intp
        for active, row in zip(columns, nodes):
            assert_array_equal(names[active], [f"randomtreesembedding_{i}_{v}" for i, v in enumerate(row)])
    # Constructor knobs only affect a future fit.
    model.set_params(n_estimators=7, max_depth=1)
    names[:] = "changed"
    assert_array_equal(model.get_feature_names_out(), expected)
    assert_array_equal(model.apply(HELD)[1], [3, 3] if seed == 4 else [3, 5])


@pytest.mark.parametrize("x", [[[0.], [1.]], [[1.], [1.]]])
def test_unambiguous_leaf_ids_match_reference_for_splits_and_stumps(x):
    opts = dict(n_estimators=3, max_depth=None, sparse_output=False, random_state=42)
    ours = RandomTreesEmbedding(**opts)
    ref = Reference(**opts)
    assert_array_equal(ours.fit_transform(x), ref.fit_transform(x))
    assert_array_equal(ours.get_feature_names_out(), ref.get_feature_names_out())
    assert_array_equal(ours.apply([[-1.], [2.]]), ref.apply([[-1.], [2.]]))
    assert_array_equal(ours.transform([[-1.], [2.]]), ref.transform([[-1.], [2.]]))


def test_names_need_a_fit_and_input_width_not_output_width():
    model = RandomTreesEmbedding(n_estimators=2, min_samples_split=5, random_state=5)
    with pytest.raises(NotFittedError):
        model.get_feature_names_out()
    model.fit(TRAIN)
    assert_array_equal(model.get_feature_names_out(), ["randomtreesembedding_0_0", "randomtreesembedding_1_0"])
    for names in [[], ["first", "second"], [["nested"]]]:
        with pytest.raises(ValueError):
            model.get_feature_names_out(names)
    for operation in [model.apply, model.transform]:
        with pytest.raises(ValueError):
            operation([[1., 2.]])
    with pytest.raises(ValueError):
        model.fit([[np.inf, 1.]])
    assert_array_equal(model.apply([[np.nan]]), [[0, 0]])
    assert model.n_features_in_ == 1


@pytest.mark.parametrize("sparse", [True, False])
def test_output_format_belongs_to_the_last_successful_fit(sparse):
    from scipy.sparse import issparse

    x = [[0.], [1.]]
    opts = dict(n_estimators=3, sparse_output=np.bool_(sparse), random_state=0)
    ours, ref = (cls(**opts).fit(x) for cls in (RandomTreesEmbedding, Reference))
    for model in (ours, ref):
        model.set_params(sparse_output=not sparse)
    assert issparse(ours.transform(x)) == issparse(ref.transform(x)) == sparse
    assert ours.n_outputs_ == ref.n_outputs_ == 1
    assert ours.n_features_out_ == ref.transform(x).shape[1] == 6
    with pytest.raises(ValueError):
        ours.fit([[np.inf]])
    assert issparse(ours.transform(x)) == sparse
    assert issparse(ours.fit_transform(x)) == issparse(ref.fit_transform(x)) == (not sparse)


@pytest.mark.parametrize("invalid", ["False", 1, None])
def test_output_flag_must_be_boolean_before_fitting(invalid):
    for cls in (Reference, RandomTreesEmbedding):
        with pytest.raises(ValueError, match="sparse_output"):
            cls(sparse_output=invalid, random_state=4).fit(TRAIN)


def test_fractional_split_counts_round_up_on_the_training_rows():
    # With seed 4 the root has two pairs. At exactly half, both can split.
    model = RandomTreesEmbedding(n_estimators=1, random_state=4, min_samples_split=.5)
    assert model.fit_transform(TRAIN).shape == (4, 4)
    model.set_params(min_samples_split=np.nextafter(.5, 1.))
    assert model.fit_transform(TRAIN).shape == (4, 2)
    assert_array_equal(model.apply(HELD), [[1], [1], [2]])


@pytest.mark.parametrize("rows", [np.asarray, sp.csr_array])
@pytest.mark.parametrize("minimum,fraction,leaves", [
    (1, .25, 2), (1, np.nextafter(.25, 1.), 1),
    (.2, .25, 2), (np.nextafter(.2, 1.), .25, 1), (2, 0., 1),
])
def test_weighted_leaf_limits_match_the_only_possible_split(rows, minimum, fraction, leaves):
    # One of the two ones has weight zero. Only one row counts on the right,
    # but fractional min_samples_leaf still rounds up on all five input rows.
    x = rows([[0.], [0.], [0.], [1.], [1.]])
    w = np.array([1., 3., 2., 2., 0.])
    opts = dict(n_estimators=3, random_state=4, min_samples_leaf=minimum,
                min_weight_fraction_leaf=fraction)
    model = RandomTreesEmbedding(**opts)
    ref = Reference(**opts)
    got = model.fit_transform(x, sample_weight=w)
    expected = ref.fit_transform(x, sample_weight=w)
    assert got.shape == (5, leaves * 3)
    assert_array_equal(got.toarray(), expected.toarray())
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    for fitted in [clone(model).fit(x, None, w * 4), deepcopy(model), pickle.loads(pickle.dumps(model))]:
        assert_array_equal(fitted.apply(x), ref.apply(x))
        assert_array_equal(fitted.transform(x).indices, got.indices)


def test_zero_weight_rows_do_not_set_bounds_and_dense_nans_still_go_right():
    x = np.array([[np.nan], [0.], [0.], [1.], [1.], [np.nan]])
    weight = np.array([0., 1., 1., 1., 1., 2.])
    model = RandomTreesEmbedding(2, min_samples_leaf=2, min_weight_fraction_leaf=1/3, random_state=4)
    model.fit(x, sample_weight=weight)
    assert_array_equal(model.apply(x)[:, 0], [2, 1, 1, 2, 2, 2])
    assert_array_equal(model.apply(x), clone(model).fit(x[1:], sample_weight=weight[1:]).apply(x))
    model.fit(TRAIN, sample_weight=2.)
    assert_array_equal(model.apply(TRAIN), clone(model).fit(TRAIN, sample_weight=[2.] * 4).apply(TRAIN))


def test_invalid_leaf_settings_or_weights_leave_the_fitted_encoding_intact():
    model = RandomTreesEmbedding(2, random_state=4).fit(TRAIN)
    expected = model.apply(TRAIN)
    for bad in (0, -.5, np.nan, 1.1, "2", True):
        with pytest.raises(ValueError, match="min_samples_leaf"):
            model.set_params(min_samples_leaf=bad).fit(TRAIN)
    model.set_params(min_samples_leaf=1)
    for bad in (-.1, .51, np.inf, np.nan, "0.2", None):
        with pytest.raises(ValueError, match="min_weight_fraction_leaf"):
            model.set_params(min_weight_fraction_leaf=bad).fit(TRAIN)
    model.set_params(min_weight_fraction_leaf=0.)
    for bad in (0., -1., np.inf, np.nan, 1j, [1.], [0., 0., 0., 0.], np.ones((4, 1))):
        with pytest.raises(ValueError):
            model.fit(TRAIN, sample_weight=bad)
    assert_array_equal(model.apply(TRAIN), expected)
    del model.min_weight_fraction_leaf, model.min_samples_leaf
    legacy = pickle.loads(pickle.dumps(model))
    assert clone(legacy).get_params() == RandomTreesEmbedding(2, random_state=4).get_params()
    assert_array_equal(legacy.fit(TRAIN).apply(TRAIN), expected)


@pytest.mark.parametrize("layout", [sp.csr_array, sp.csc_matrix, sp.coo_array])
@pytest.mark.parametrize("sparse_output", [False, True])
def test_sparse_and_dense_rows_share_nodes_and_column_names(layout, sparse_output):
    rng = np.random.default_rng(162)
    data = rng.integers(-3, 4, (113, 21)).astype(float)
    data[rng.random(data.shape) < .9] = 0.
    data[:, [1, 5, 9]] = 0.
    data[::9] = 0.
    query = data[82:]
    rows = layout(data[:82])
    model = RandomTreesEmbedding(13, random_state=5, min_samples_split=.09,
                                 max_depth=None, sparse_output=sparse_output)
    assert get_tags(model).input_tags.sparse
    with pytest.raises(NotFittedError):
        model.transform(rows)
    dense = clone(model).fit(data[:82])
    model.fit(rows)
    rows.data[:] = 0.
    for fitted in [model, deepcopy(model), pickle.loads(pickle.dumps(model))]:
        assert_array_equal(fitted.get_feature_names_out(), dense.get_feature_names_out())
        assert_array_equal(fitted.apply(query), dense.apply(layout(query)))
        assert_array_equal(fitted.apply(layout(query)), dense.apply(query))
        actual = fitted.transform(layout(query))
        expected = dense.transform(query)
        assert sp.issparse(actual) == sparse_output
        if sparse_output:
            assert actual.has_canonical_format and actual.nnz == len(query) * 13
            assert_array_equal(actual.data, 1.)
            assert_array_equal(actual.indptr, expected.indptr)
            assert_array_equal(actual.indices, expected.indices)
        else:
            assert_array_equal(actual, expected)
    for bad in [np.inf, np.nan, 1j]:
        broken = layout(([bad], ([2], [0])), shape=rows.shape)
        for method in (model.fit, model.transform, model.apply):
            with pytest.raises(ValueError):
                method(broken)
    with pytest.raises(ValueError):
        model.transform(layout(data[:, 1:]))
    assert_array_equal(model.apply(query), dense.apply(query))


def test_repeated_sparse_entries_are_summed_before_fitting_and_querying():
    # A byte sum wraps 300 to 44, reversing the feature order.
    rows = sp.coo_matrix((np.array([150, 150, 100], dtype=np.uint8),
                          ([1, 1, 0], [0, 0, 0])), shape=(2, 1))
    ref = Reference(n_estimators=3, random_state=0).fit(sp.csr_matrix([[100.], [300.]]))
    model = RandomTreesEmbedding(3, random_state=0)
    assert_array_equal(model.fit_transform(rows).toarray(), ref.transform([[100.], [300.]]).toarray())
    assert_array_equal(model.apply(rows), [[1, 1, 1], [2, 2, 2]])
    assert_array_equal(model.apply([[100.], [300.]]), model.apply(rows))
    assert_array_equal(rows.data, [150, 150, 100])


def test_wide_empty_rows_stay_sparse(monkeypatch):
    x = sp.csr_matrix((4096, 65536))

    def fail(*args, **kwargs):
        raise AssertionError("expanded the input")

    monkeypatch.setattr(sp.csr_matrix, "toarray", fail)
    monkeypatch.setattr(sp.csr_matrix, "todense", fail)
    model = RandomTreesEmbedding(2, random_state=9)
    z = model.fit_transform(x)
    assert z.shape == (4096, 2)
    assert z.nnz == 8192 and z.has_canonical_format
    assert_array_equal(model.apply(x), 0)
