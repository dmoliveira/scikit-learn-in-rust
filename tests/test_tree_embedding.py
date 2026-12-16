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
    assert names.dtype == object and len(names) == model.n_outputs_ == 7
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
