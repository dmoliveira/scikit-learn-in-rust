"""Compare the Rust masked-distance search with an independent pairwise implementation."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import impute
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.metrics.pairwise import nan_euclidean_distances

import sklearn_rust as rust


def masked_rows():
    rng = np.random.RandomState(672)
    x = rng.normal(size=(84, 9))
    x[rng.uniform(size=x.shape) < .26] = np.nan
    x[:60, -1] = np.nan
    x[-1] = np.nan
    return x[:60, ::-1], x[60:, ::-1]


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("k", [1, 5, 200])
@pytest.mark.parametrize("keep", [False, True])
def test_donors_per_feature_and_empty_columns(weights, k, keep):
    train, query = masked_rows()
    opts = dict(weights=weights, n_neighbors=k, keep_empty_features=keep, add_indicator=True)
    ours = rust.KNNImputer(**opts).fit(train)
    ref = impute.KNNImputer(**opts).fit(train)
    assert_array_equal(ours.indicator_.features_, ref.indicator_.features_)
    assert_allclose(ours.transform(query), ref.transform(query), atol=1e-11, rtol=1e-10)
    assert_allclose(ours.transform(query[:1]), ours.transform(query)[:1])


def test_nan_distances_and_zero_distance_matches():
    train, query = masked_rows()
    assert_allclose(rust.metrics.nan_euclidean_distances(train, query),
                    nan_euclidean_distances(train, query), atol=1e-11)
    x = [[1, 2], [1, 4], [2, 400], [np.nan, 30]]
    q = [[1, np.nan], [np.nan, np.nan]]
    model = rust.KNNImputer(weights="distance")
    assert_allclose(model.fit(x).transform(q), impute.KNNImputer(weights="distance").fit(x).transform(q))
    with pytest.raises(ValueError):
        model.transform([[1, np.inf]])


@pytest.mark.parametrize("features", ["missing-only", "all"])
@pytest.mark.parametrize("strict", [False, True])
def test_indicator_schema(features, strict):
    opts = dict(features=features, error_on_new=strict)
    x = [[1, np.nan, 2], [2, 3, 4]]
    q = [[np.nan, 7, 3]]
    ours = rust.MissingIndicator(**opts).fit(x)
    ref = impute.MissingIndicator(**opts).fit(x)
    assert_array_equal(ours.features_, ref.features_)
    assert_array_equal(ours.transform(x), ref.transform(x), strict=True)
    if features == "missing-only" and strict:
        with pytest.raises(ValueError):
            ours.transform(q)
    else:
        assert_array_equal(ours.transform(q), ref.transform(q), strict=True)


@pytest.mark.parametrize("order", ["ascending", "descending", "roman", "arabic", "random"])
@pytest.mark.parametrize("subset", [None, 3])
def test_iterative_training_predictor_sequence_and_held_out_rows(order, subset):
    train, query = masked_rows()
    train, query = train[:, 1:], query[:, 1:]
    opts = dict(max_iter=4, imputation_order=order, n_nearest_features=subset,
                random_state=68, initial_strategy="median", min_value=-.65, max_value=.75)
    ours = rust.IterativeImputer(**opts)
    ref = impute.IterativeImputer(**opts)
    filled = ours.fit_transform(train)
    expected = ref.fit_transform(train)
    assert ours.n_iter_ == ref.n_iter_
    for step, target in zip(ours.imputation_sequence_, ref.imputation_sequence_, strict=True):
        assert step.feat_idx == target.feat_idx
        assert_array_equal(step.neighbor_feat_idx, target.neighbor_feat_idx)
        assert_allclose(step.estimator.coef_, target.estimator.coef_, atol=2e-8)
    assert_allclose(filled, expected, atol=1e-8)
    assert_allclose(ours.transform(train), filled, atol=1e-10)
    assert_allclose(ours.transform(query), ref.transform(query), atol=1e-8)


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("rounds", [0, 8])
def test_iterative_newly_missing_features_and_fixed_indicators(skip, keep, rounds):
    x = np.array([[1., 3., np.nan], [2., 5., np.nan], [3., np.nan, np.nan], [4., 9., np.nan]])
    q = [[np.nan, 17., 40.], [5., np.nan, np.nan]]
    opts = dict(keep_empty_features=keep, skip_complete=skip, add_indicator=True, max_iter=rounds)
    ours = rust.IterativeImputer(**opts).fit(x)
    ref = impute.IterativeImputer(**opts).fit(x)
    assert ours.n_iter_ == ref.n_iter_
    assert_array_equal(ours.indicator_.features_, ref.indicator_.features_)
    assert_allclose(ours.transform(q), ref.transform(q), atol=1e-8)


def test_iterative_imputer_accepts_none_random_state():
    x = np.array([[1., np.nan], [2., 3.], [3., 5.]])
    z = rust.IterativeImputer(random_state=None).fit_transform(x)
    assert z.shape == x.shape and np.isfinite(z).all()
    with pytest.raises(ValueError):
        rust.IterativeImputer(random_state=-1).fit(x)
