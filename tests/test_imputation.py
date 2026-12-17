"""Compare the Rust masked-distance search with an independent pairwise implementation."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import impute
from sklearn.base import clone
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.exceptions import NotFittedError
from sklearn.metrics.pairwise import nan_euclidean_distances

import sklearn_rust as rust


def masked_rows():
    rng = np.random.RandomState(672)
    x = rng.normal(size=(84, 9))
    x[rng.uniform(size=x.shape) < .26] = np.nan
    x[:60, -1] = np.nan
    x[-1] = np.nan
    return x[:60, ::-1], x[60:, ::-1]


@pytest.mark.parametrize("name,options", [
    ("MissingIndicator", {"error_on_new": False}),
    ("MissingIndicator", {"features": "all"}),
    ("SimpleImputer", {"strategy": "median"}),
    ("SimpleImputer", {"add_indicator": True}),
    ("KNNImputer", {"add_indicator": True}),
    ("IterativeImputer", {"max_iter": 0, "add_indicator": True}),
])
def test_names_follow_retained_columns_and_training_indicators(name, options):
    x = np.array([[1., np.nan, 3.], [2., np.nan, np.nan], [4., np.nan, 6.]])
    query = [[np.nan, 7., 4.]]
    model = getattr(rust, name)(**options)
    with pytest.raises(NotFittedError):
        model.get_feature_names_out()
    model.fit(x)
    reference = getattr(impute, name)(**options).fit(x)
    for supplied in (None, ["age", "empty", "height"]):
        names = model.get_feature_names_out(supplied)
        assert_array_equal(names, reference.get_feature_names_out(supplied), strict=True)
        assert names.shape == (model.transform(query).shape[1],)
    for invalid in (["a", "b"], [["a"], ["b"], ["c"]]):
        with pytest.raises(ValueError):
            model.get_feature_names_out(invalid)
    with pytest.raises(ValueError):
        model.fit([[np.inf]])
    assert_array_equal(model.get_feature_names_out(), reference.get_feature_names_out())


@pytest.mark.parametrize("name", ["SimpleImputer", "KNNImputer", "IterativeImputer"])
def test_kept_empty_features_have_names_before_indicator_columns(name):
    x = [[1., np.nan, np.nan], [2., np.nan, 3.], [3., np.nan, 4.]]
    options = {"add_indicator": True}
    if name == "IterativeImputer":
        options["max_iter"] = 0
    model = getattr(rust, name)(keep_empty_features=True, **options)
    filled = model.fit_transform(x)
    # sklearn 1.10 KNNImputer omits the retained zero column from its names.
    expected = ["x0", "x1", "x2", "missingindicator_x1", "missingindicator_x2"]
    assert_array_equal(filled[:, 1], 0.)
    assert filled.shape[1] == len(expected)
    model.set_params(keep_empty_features=False)
    assert_array_equal(model.get_feature_names_out(), expected)
    model.fit(x)
    assert_array_equal(model.get_feature_names_out(), expected[:1] + expected[2:])


@pytest.mark.parametrize("strategy", ["mean", "median"])
@pytest.mark.parametrize("keep", [False, True])
def test_simple_imputer_flags_only_training_gaps_even_if_values_are_dropped(strategy, keep):
    x = [[1., np.nan, 1.], [2., np.nan, np.nan], [9., np.nan, 7.]]
    query = [[np.nan, 12., np.nan], [5., np.nan, 3.]]
    opts = dict(strategy=strategy, keep_empty_features=keep, add_indicator=True)
    model = clone(rust.SimpleImputer(**opts)).fit(x)
    ref = impute.SimpleImputer(**opts).fit(x)
    assert_array_equal(model.indicator_.features_, ref.indicator_.features_, strict=True)
    mask = np.isnan(query)
    assert_array_equal(model.indicator_.transform(mask), ref.indicator_.transform(mask), strict=True)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    expected = ref.transform(query)
    assert_allclose(model.transform(query), expected)
    model.set_params(add_indicator=False)
    with pytest.raises(ValueError):
        model.fit([[np.inf]])
    assert_allclose(model.transform(query), expected)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    model.fit(x)
    assert model.indicator_ is None
    assert_allclose(model.transform(query), expected[:, :-2])


def test_simple_imputer_handles_zero_values_or_zero_flags():
    model = rust.SimpleImputer(add_indicator=True)
    x = [[np.nan, 1.], [4., np.nan]]
    model.fit(np.full((2, 2), np.nan))
    assert_array_equal(model.transform(x), [[1., 0.], [0., 1.]])
    assert_array_equal(model.get_feature_names_out(), ["missingindicator_x0", "missingindicator_x1"])
    model.fit([[2., 4.]])
    assert_array_equal(model.transform(x), [[2., 1.], [4., 4.]])
    assert model.indicator_.transform(np.isnan(x)).shape == (2, 0)
    assert_array_equal(model.get_feature_names_out(), ["x0", "x1"])


@pytest.mark.parametrize("fitted", [False, True])
@pytest.mark.parametrize("name", ["KNNImputer", "SimpleImputer"])
def test_failed_training_output_does_not_publish_a_new_indicator(name, fitted):
    # Training statistics fit in both cases. Overflow only happens during
    # the donor search or when converting sparse output back to float32.
    if name == "KNNImputer":
        bad = [[np.nan, 1e308], [2, -1e308]]
    else:
        from scipy.sparse import csr_matrix
        big = np.finfo(np.float32).max
        bad = csr_matrix((np.array([big, big, np.nan], np.float32), [1, 1, 0], [0, 2, 3]),
                         shape=(2, 2))
    model = getattr(rust, name)(add_indicator=True)
    train = [[2, np.nan, 1], [4, 6, 5]]
    if fitted:
        expected = model.fit_transform(train)
        indicator = model.indicator_
    with pytest.raises(ValueError, match="overflow"):
        model.fit_transform(bad)
    if fitted:
        assert model.indicator_ is indicator
        assert_array_equal(model.get_feature_names_out(), ["x0", "x1", "x2", "missingindicator_x1"])
        assert_array_equal(model.transform(train), expected)
    else:
        with pytest.raises(NotFittedError):
            model.transform(train)
        assert not hasattr(model, "indicator_")
        assert not hasattr(model, "statistics_")
    model.fit_transform([[np.nan, 8], [1, 9]])
    assert_array_equal(model.indicator_.features_, [0])


@pytest.mark.parametrize("name", ["SimpleImputer", "KNNImputer", "IterativeImputer"])
def test_attached_indicator_selects_training_columns_from_a_precomputed_mask(name):
    train = [[1., np.nan, 3.], [np.nan, np.nan, 5.], [4., np.nan, 7.]]
    query = np.array([[np.nan, 4., np.nan], [7., np.nan, 3.]])
    options = {"max_iter": 0} if name == "IterativeImputer" else {}
    model = getattr(rust, name)(add_indicator=True, **options).fit(train)
    ref = getattr(impute, name)(add_indicator=True, **options).fit(train)
    indicator = model.indicator_
    mask = np.isnan(query)
    expected = ref.indicator_.transform(mask)
    assert_array_equal(indicator.transform(mask), expected, strict=True)
    assert_array_equal(model.transform(query)[:, -2:], expected)
    for invalid in (query, mask[:, :2], mask[0]):
        with pytest.raises(ValueError):
            indicator.transform(invalid)
    # Refitting the exposed transformer should switch it back to raw data
    # without changing the owning imputer's schema.
    indicator.fit([[1., 3., np.nan]])
    assert_array_equal(indicator.transform(query), [[True], [False]], strict=True)
    assert_array_equal(model.transform(query)[:, -2:], expected)


@pytest.mark.parametrize("name", ["SimpleImputer", "KNNImputer", "IterativeImputer"])
def test_indicator_report_cannot_redirect_the_fitted_mask(name, restore):
    from scipy.sparse import csr_array

    train = [[1., np.nan, 3., np.nan], [3., 2., 4., np.nan]]
    query = np.array([[np.nan, np.nan, 3., 5.], [7., 3., np.nan, np.nan]])
    model = getattr(rust, name)(add_indicator=True).fit(train)
    mask = np.isnan(query)
    expected = mask[:, [1, 3]]
    model.indicator_.features_[:] = [3, 1]
    fitted = restore(model)
    flags = fitted.indicator_
    assert_array_equal(flags.get_feature_names_out(), ["missingindicator_x1", "missingindicator_x3"])
    assert_array_equal(flags.transform(mask), expected, strict=True)
    assert_array_equal(flags.transform(csr_array(mask)).toarray(), expected, strict=True)
    assert_array_equal(fitted.transform(query)[:, -2:], expected)


def test_indicator_detects_object_gaps_before_numeric_conversion():
    train = np.array([["nan", None, 2**1100, np.nan], [1, 3, b"nan", "blue"]], object)
    query = np.array([[None, b"nan", 3, "nan"], ["nan", "green", 7, np.nan]], object)
    model = rust.MissingIndicator()
    assert_array_equal(model.fit_transform(train), [[True], [False]], strict=True)
    assert_array_equal(model.features_, [3])
    assert_array_equal(model.transform(query), [[False], [True]], strict=True)
    query[0, 1] = np.nan
    with pytest.raises(ValueError, match="new missing"):
        model.transform(query)
    with pytest.raises(ValueError):
        model.transform(np.array([[1, 2, np.inf, 3]], object))


@pytest.mark.parametrize("dtype", ["datetime64[D]", "timedelta64[D]", "U3", "S3"])
def test_indicator_rejects_nonnumeric_storage_instead_of_parsing_its_sentinels(dtype):
    data = np.array([[1, 2]], dtype=dtype)
    data[0, 1] = "NaT" if data.dtype.kind in "mM" else "nan"
    model = rust.MissingIndicator().fit([[np.nan, 2]])
    for operation in (model.fit, model.fit_transform, model.transform):
        with pytest.raises(ValueError, match="numeric"):
            operation(data)
    assert_array_equal(model.features_, [0])


@pytest.mark.parametrize("factory", [
    rust.MissingIndicator, rust.SimpleImputer, rust.KNNImputer, rust.IterativeImputer,
])
def test_imputer_can_name_zero_output_columns(factory):
    x = np.full((3, 2), 1. if factory is rust.MissingIndicator else np.nan)
    model = factory().fit(x)
    assert model.transform(x).shape == (3, 0)
    assert_array_equal(model.get_feature_names_out(), np.empty(0, dtype=object), strict=True)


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
