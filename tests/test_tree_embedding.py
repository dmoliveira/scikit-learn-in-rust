"""Column labels describe fitted tree nodes, including gaps left by splits."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.ensemble import RandomTreesEmbedding as Reference
from sklearn.exceptions import NotFittedError

from sklearn_rust import RandomTreesEmbedding


TRAIN = [[0.], [1.], [2.], [3.]]
HELD = [[-.5], [1.25], [4.]]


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


@pytest.mark.parametrize("sparse", [False, True])
def test_training_indicators_belong_to_the_rows_that_selected_the_cuts(sparse):
    class Batch:
        reads = 0

        def __array__(self, dtype=None, copy=None):
            self.reads += 1
            return np.asarray(TRAIN if self.reads == 1 else TRAIN[::-1], dtype)

    batch = Batch()
    model = RandomTreesEmbedding(n_estimators=2, max_depth=2, random_state=4, sparse_output=sparse)
    z = model.fit_transform(batch)
    expected = model.transform(TRAIN)
    assert_array_equal(z.toarray() if sparse else z, expected.toarray() if sparse else expected)
    assert batch.reads == 1


def test_unpacking_failure_preserves_the_previous_indicator_columns(monkeypatch):
    def fail(_):
        raise MemoryError("cannot allocate indices")

    model = RandomTreesEmbedding(n_estimators=2, random_state=4).fit(TRAIN)
    before = model.get_feature_names_out()
    monkeypatch.setattr("sklearn_rust.ensemble._unpack", fail)
    with pytest.raises(MemoryError):
        model.fit_transform([[0., 0.], [0., 0.]])
    assert_array_equal(model.get_feature_names_out(), before)
    assert model.n_features_in_ == 1
    assert model.n_features_out_ == len(before)


def test_complex_readings_cannot_lose_the_imaginary_part_before_routing():
    model = RandomTreesEmbedding(n_estimators=1, random_state=4).fit(TRAIN)
    for op in (model.fit, model.fit_transform, model.apply, model.transform):
        with pytest.raises(ValueError, match="Complex"):
            op(np.array([[1j], [0.]]))
    assert_array_equal(model.apply(TRAIN), [[2], [3], [5], [6]])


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
