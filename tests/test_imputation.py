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


def test_median_fills_keep_the_middle_readings_at_both_float_limits(restore):
    from scipy.sparse import csr_matrix

    t = np.nextafter(0., 1.)
    normal = np.nextafter(np.finfo(float).tiny, 1.)
    m = np.finfo(float).max
    x = np.array([[t, -t, normal, -normal, t, m, -m], [t, -t, normal, -normal, 5*t, m, m]])
    expected = [t, -t, normal, -normal, 3*t, m, 0.]
    query = np.full((1, len(expected)), np.nan)
    for train in (x, np.asfortranarray(x), csr_matrix(x)):
        simple = restore(rust.SimpleImputer(strategy="median").fit(train))
        assert_array_equal(simple.statistics_, expected)
        assert_array_equal(simple.transform(query), [expected])
    initial = restore(rust.IterativeImputer(initial_strategy="median", max_iter=0).fit(x))
    assert_array_equal(initial.initial_statistics_, expected)
    assert_array_equal(initial.transform(query), [expected])


@pytest.mark.parametrize("rounds", [0, 1])
@pytest.mark.parametrize("marker", [np.nan, -9., 1e300])
def test_empty_query_replays_the_fitted_chain_even_on_its_own(rounds, marker, restore):
    x = [[0., -1.], [0., 0.], [0., 1.], [4., 0.]]
    model = restore(rust.IterativeImputer(
        missing_values=marker, initial_strategy="median", max_iter=rounds
    ).fit(x))
    empty = [marker, marker]
    observed = [4., 0.]
    filled = [float(rounds), 0.]
    for query, expected in [
        ([empty], [filled]),
        ([empty, empty], [filled, filled]),
        ([observed, empty], [observed, filled]),
        ([empty, observed], [filled, observed]),
    ]:
        assert_allclose(model.transform(query), expected, rtol=0, atol=1e-12)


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


@pytest.mark.parametrize("strategy", ["mean", "median", "most_frequent", "constant"])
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


@pytest.mark.parametrize("strategy,fill", [("constant", None), ("constant", -2.5),
                                           ("most_frequent", None)])
@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("rounds", [0, 2])
def test_chained_numeric_initial_fills_survive_reload(strategy, fill, keep, rounds, restore):
    x = np.array([[1, -9, 4], [1, -9, 3], [3, -9, -9], [4, -9, 6]])
    query = [[-9, 8, 3], [4, -9, -9], [-9, -9, -9]]
    options = dict(missing_values=-9, initial_strategy=strategy, fill_value=fill,
                   keep_empty_features=keep, max_iter=rounds, add_indicator=True)
    model = clone(rust.IterativeImputer(**options))
    ref = impute.IterativeImputer(**options)
    assert_allclose(model.fit_transform(x), ref.fit_transform(x), atol=1e-9)
    # The reference can store constant fills and dropped-column NaNs as objects.
    assert_array_equal(model.initial_statistics_, ref.initial_imputer_.statistics_.astype(float))
    expected = ref.transform(query)
    saved = restore(model)
    assert_allclose(saved.transform(query), expected, atol=1e-9)
    assert_allclose(saved.transform(query[-1:]), expected[-1:], atol=1e-9)
    assert_array_equal(saved.get_feature_names_out(), ref.get_feature_names_out())
    assert saved.get_params()["fill_value"] == fill


@pytest.mark.parametrize("factory,options", [
    (rust.SimpleImputer, {"strategy": "constant"}),
    (rust.IterativeImputer, {"initial_strategy": "constant", "max_iter": 0}),
])
def test_constant_fill_validates_before_replacing_fitted_values(factory, options, restore):
    x = [[1., np.nan], [2., 3.]]
    model = factory(**options, fill_value=4).fit(x)
    for bad in ["?", np.inf, -np.inf, np.nan, 2**60 + 1, 10**400]:
        with pytest.raises(ValueError, match="fill_value"):
            model.set_params(fill_value=bad).fit(x)
        assert_array_equal(model.transform(x), [[1., 4.], [2., 3.]])
    prior = factory().fit(x)
    del prior.fill_value
    loaded = restore(prior)
    assert loaded.get_params()["fill_value"] is None
    assert_array_equal(loaded.transform(x), prior.transform(x))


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


@pytest.mark.parametrize("name,options", [
    ("KNNImputer", {"weights": "distance", "n_neighbors": 4}),
    ("IterativeImputer", {"max_iter": 4, "n_nearest_features": 3, "random_state": 8,
                          "imputation_order": "random", "initial_strategy": "median"}),
])
@pytest.mark.parametrize("gap", [-9, 0., 1e6])
def test_dense_markers_follow_original_observations_and_reload(name, options, gap, restore):
    raw_train, raw_query = masked_rows()
    train, query = (np.nan_to_num(a, nan=gap) for a in (raw_train, raw_query))
    opts = dict(missing_values=gap, add_indicator=True, **options)
    ref = getattr(impute, name)(**opts)
    model = clone(getattr(rust, name)(**opts))
    assert not model.__sklearn_tags__().input_tags.allow_nan
    assert_allclose(model.fit_transform(train), ref.fit_transform(train), atol=1e-8)
    expected = ref.transform(query)
    if name == "IterativeImputer":
        assert model.n_iter_ == ref.n_iter_
        assert [s.feat_idx for s in model.imputation_sequence_] == [
            s.feat_idx for s in ref.imputation_sequence_
        ]
    saved = restore(model)
    assert_array_equal(saved.get_feature_names_out(), ref.get_feature_names_out())
    assert saved.indicator_.missing_values == gap
    mask = query == gap
    assert_array_equal(saved.indicator_.transform(mask), mask[:, ref.indicator_.features_])
    assert_allclose(saved.transform(query), expected, atol=1e-8)
    for op in (saved.fit, saved.transform):
        with pytest.raises(ValueError):
            op(np.full_like(query, np.nan))
    for bad in (None, "?", np.inf):
        with pytest.raises(ValueError):
            saved.set_params(missing_values=bad).fit(train)
    # A changed parameter applies at the next successful fit.
    saved.set_params(missing_values=np.nan)
    assert saved.__sklearn_tags__().input_tags.allow_nan
    assert_allclose(saved.transform(query), expected, atol=1e-8)
    assert_allclose(saved.fit(raw_train).transform(raw_query), expected, atol=1e-8)


@pytest.mark.parametrize("cls,options", [(rust.KNNImputer, {}), (rust.IterativeImputer, {"max_iter": 0})])
def test_dense_marker_equality_precedes_conversion_and_old_snapshots_use_nan(cls, options, restore):
    from scipy.sparse import csr_matrix

    key = 2**63 + 1
    x = np.array([[key - 1, key], [key + 1, 3]], dtype=np.uint64)
    fit = cls(missing_values=key, add_indicator=True, **options).fit(x)
    assert_array_equal(fit.indicator_.features_, [1])
    assert_array_equal(restore(fit).transform(x), [[float(key), 3., 1.], [float(key), 3., 0.]])
    with pytest.raises(ValueError):
        fit.transform([[np.nan, 3.]])
    with pytest.raises(ValueError, match="dense input"):
        fit.fit(csr_matrix(x))
    x = np.array([[.1, 1.], [2., .1]], dtype=np.float32)
    original = x.copy()
    fit = cls(missing_values=.1, **options).fit(x)
    assert_array_equal(restore(fit).transform(x), [[2., 1.], [2., 1.]])
    assert_array_equal(x, original)
    legacy = cls(**options).fit([[2., 5.], [2., np.nan]])
    del legacy.missing_values, legacy._fit_marker
    saved = restore(legacy)
    assert np.isnan(saved.get_params()["missing_values"])
    assert_array_equal(saved.transform([[np.nan, np.nan]]), [[2., 5.]])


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


@pytest.mark.parametrize("marker,values", [
    ("?", np.array([[1, "?", 0], [None, "x", "?"], ["a", "b", "c"]], dtype=object)),
    (None, np.array([[1, None, 3], ["a", "b", None]], dtype=object)),
    (np.nan, np.array([["a", np.nan], [None, np.float32("nan")]], dtype=object)),
    (0, np.array([[1, 0], [0, 2]])),
    (-1, np.array([["missing", -1], [None, 2]], dtype=object)),
    (2**63 + 1, np.array([[2**63, 2**63 + 1], [2**63 + 2, 1]], dtype=np.uint64)),
    (.1, np.array([[.1, 1.], [0., .1]], dtype=np.float32)),
])
def test_indicator_preserves_marker_equality_before_float_conversion(marker, values, restore):
    model = rust.MissingIndicator(missing_values=marker)
    ref = impute.MissingIndicator(missing_values=marker)
    assert_array_equal(model.fit_transform(values), ref.fit_transform(values), strict=True)
    assert_array_equal(model.features_, ref.features_, strict=True)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    assert_array_equal(restore(model).transform(values[::-1]), ref.transform(values[::-1]), strict=True)
    assert_array_equal(clone(model).fit_transform(values), ref.transform(values), strict=True)
    assert model.__sklearn_tags__().input_tags.string


def test_indicator_rejected_refits_preserve_object_marker_and_layout(restore):
    x = np.array([["?", 0], ["x", None]], dtype=object)
    model = rust.MissingIndicator(missing_values="?", sparse=True).fit(x)
    model.set_params(missing_values=None, sparse=False)
    for bad in [np.array([[np.nan, 1]], object), np.array([["x", "y"]]), [[1., 2.]]]:
        with pytest.raises(ValueError):
            model.fit(bad)
    for bad_option in [dict(sparse="yes"), dict(error_on_new="no"), dict(features="empty"),
                       dict(missing_values=[]), dict(missing_values=np.inf)]:
        with pytest.raises(ValueError):
            rust.MissingIndicator(**bad_option).fit(x)
    loaded = restore(model)
    flags = loaded.transform(x)
    assert flags.format == "csc"
    assert_array_equal(flags.toarray(), [[True], [False]])
    with pytest.raises(ValueError):
        loaded.transform(np.array([["x", "?"]], dtype=object))
    assert_array_equal(loaded.fit_transform(x), [[False], [True]])
    assert_array_equal(loaded.features_, [1])


def test_indicator_legacy_snapshot_defaults_to_nan_and_automatic_output(restore):
    x = np.array([[1., np.nan], [2., 3.]])
    model = rust.MissingIndicator().fit(x)
    for key in ("missing_values", "sparse", "_fit_marker", "_fit_sparse"):
        delattr(model, key)
    loaded = restore(model)
    assert np.isnan(loaded.get_params()["missing_values"])
    assert loaded.get_params()["sparse"] == "auto"
    assert_array_equal(loaded.transform(x), [[True], [False]])


def test_dense_zero_marker_and_legacy_imputer_reload(restore):
    x = np.array([[0., 1.], [5., 0.], [3., 7.]])
    fit = rust.SimpleImputer(missing_values=-0.).fit(x)
    assert_allclose(restore(fit).transform(x), [[4., 1.], [5., 4.], [3., 7.]])
    for bad in (None, "?", np.inf):
        with pytest.raises(ValueError):
            fit.set_params(missing_values=bad).fit(x)
    assert_allclose(fit.transform([[0., 0.]]), [[4., 4.]])
    old = rust.SimpleImputer().fit([[np.nan, 1.], [3., 7.]])
    del old.missing_values, old._fit_marker
    saved = restore(old)
    assert np.isnan(saved.get_params()["missing_values"])
    assert_allclose(saved.transform([[np.nan, np.nan]]), [[3., 4.]])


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
