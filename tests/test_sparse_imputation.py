"""Blank coordinates count as observed zeros for imputers and indicators."""
import pickle
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import impute, linear_model, pipeline, preprocessing
from sklearn.base import clone
from sklearn.utils import get_tags

import sklearn_rust as rust


pytestmark = pytest.mark.filterwarnings("ignore:Skipping features without any observed values:UserWarning")
TRAIN = np.array([[0., 1., np.nan, -1.], [1., np.nan, np.nan, 0.],
                  [0., 3., np.nan, 0.], [-2., -3., np.nan, 1.],
                  [4., 0., np.nan, np.nan], [2., np.nan, np.nan, 6.],
                  [0., -5., np.nan, 7.], [1., 2., np.nan, 0.]])
QUERY = np.array([[np.nan, 5., 2., np.nan], [0., np.nan, np.nan, -1.],
                  [9., 3., 0., 6.], [0., 0., 0., 0.]])


def check_csc(actual, expected):
    assert type(actual) is type(expected)
    assert actual.format == "csc" and actual.has_canonical_format
    assert actual.dtype == expected.dtype
    assert_array_equal(actual.indptr, expected.indptr)
    assert_array_equal(actual.indices, expected.indices)
    assert_allclose(actual.data, expected.data, atol=1e-14, rtol=1e-14)


def test_nested_cancellation_preserves_column_means_and_predictions(restore):
    a, b = 2.**200, 2.**60
    gaps = [[np.nan]]
    for rows in [[a, b, 5., -b, -a], [a, -a, b, -b, 5.]]:
        train = np.asarray(rows)[:, None]
        knn = restore(rust.KNNImputer().fit(train))
        assert_array_equal(knn.transform(gaps), [[1.]])
        for layout in (np.asarray, sparse.csr_matrix):
            simple = restore(rust.SimpleImputer().fit(layout(train)))
            assert_array_equal(simple.statistics_, [1.])
            assert_array_equal(simple.transform(gaps), [[1.]])
            x = layout(np.vstack((train, [[.5]])))
            nearest = restore(rust.NearestCentroid().fit(x, [0, 0, 0, 0, 0, 1]))
            assert_array_equal(nearest.centroids_, [[1.], [.5]])
            assert_array_equal(nearest.predict(layout([[1.], [.5]])), [0, 1])


@pytest.mark.parametrize("container", [sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array, sparse.csc_array])
@pytest.mark.parametrize("strategy", ["mean", "median", "most_frequent", "constant"])
@pytest.mark.parametrize("add,keep", [(True, False), (True, True), (False, False), (False, True)])
def test_storage_follows_the_query_but_the_schema_follows_training(container, strategy, add, keep):
    options = dict(strategy=strategy, add_indicator=add, keep_empty_features=keep)
    model = rust.SimpleImputer(**options)
    ref = impute.SimpleImputer(**options)
    train = container(TRAIN)
    query = container(QUERY.astype(np.float32))
    check_csc(model.fit_transform(train), ref.fit_transform(train))
    assert_allclose(model.statistics_, ref.statistics_, atol=1e-14)
    names = ["never missing", "partial", "empty", "last"]
    assert_array_equal(model.get_feature_names_out(names), ref.get_feature_names_out(names))
    assert_allclose(model.transform(QUERY), ref.transform(QUERY), atol=1e-14)
    expected = ref.transform(query)
    check_csc(model.transform(query), expected)
    check_csc(clone(model).fit(TRAIN).transform(query), expected)
    if add:
        flags = model.indicator_
        assert_array_equal(flags.features_, [1, 2, 3])
        mask = query.copy()
        mask.data = np.isnan(mask.data)  # retain stored False entries
        check_csc(flags.transform(mask), ref.indicator_.transform(mask.copy()))
        assert mask.nnz == query.nnz
        for bad in (query, mask[:, :2]):
            with pytest.raises(ValueError):
                flags.transform(bad)
    model.set_params(add_indicator=not add, keep_empty_features=not keep)
    check_csc(model.transform(query), expected)


@pytest.mark.parametrize("features", ["all", "missing-only"])
@pytest.mark.parametrize("strict", [True, False])
def test_standalone_flags_take_observations_and_remember_new_gap_policy(features, strict, restore):
    opts = dict(features=features, error_on_new=strict)
    ref = impute.MissingIndicator(**opts)
    model = rust.MissingIndicator(**opts)
    train = sparse.csr_array(TRAIN)
    check_csc(model.fit_transform(train), ref.fit_transform(train))
    model = restore(model)
    assert_array_equal(model.transform(TRAIN), ref.transform(TRAIN), strict=True)
    for bad in (sparse.csr_matrix(np.isnan(QUERY)), np.isnan(QUERY)):
        with pytest.raises(ValueError):
            model.transform(bad)
    query = sparse.csc_matrix(QUERY)
    if features == "missing-only" and strict:
        for fitted in (model, ref):
            with pytest.raises(ValueError):
                fitted.transform(query)
    else:
        check_csc(model.transform(query), ref.transform(query))


@pytest.mark.parametrize("mode", [True, False, "auto"])
@pytest.mark.parametrize("features", ["all", "missing-only"])
@pytest.mark.parametrize("marker", [-1, -99])
def test_indicator_forces_csc_or_dense_and_keeps_empty_columns(mode, features, marker, restore):
    train = np.array([[0, -1, 2], [0, 0, 3]], dtype=np.int16)
    query = np.array([[-1, 0, 2], [1, -1, -1]], dtype=np.int16)
    options = dict(sparse=mode, features=features, missing_values=marker, error_on_new=False)
    for rows in (train, sparse.csr_array(train)):
        model = rust.MissingIndicator(**options)
        ref = impute.MissingIndicator(**options)

        def compare(actual, expected):
            if sparse.issparse(expected):
                check_csc(actual, expected)
            else:
                assert_array_equal(actual, expected, strict=True)

        compare(model.fit_transform(rows), ref.fit_transform(rows))
        saved = restore(model)
        for make in (np.asarray, sparse.csr_matrix, sparse.csc_array):
            compare(saved.transform(make(query)), ref.transform(make(query)))


def test_indicator_sparse_zero_and_other_missing_values_are_rejected():
    x = sparse.csr_matrix([[1., 0.], [0., -1.]])
    model = rust.MissingIndicator(missing_values=0).fit(x.toarray())
    for op in (model.fit, model.transform):
        with pytest.raises(ValueError, match="zero"):
            op(x)
    model = rust.MissingIndicator(missing_values=-1.).fit(x)
    for op in (model.fit, model.transform):
        for make in (np.asarray, sparse.csr_matrix):
            with pytest.raises(ValueError):
                op(make([[1., np.nan]]))
    check_csc(model.transform(x), sparse.csc_matrix([[False], [True]]))


def test_indicator_sparse_equality_and_duplicate_reduction_leave_input_intact():
    for dtype, marker, values in [(np.uint64, 2**63 + 1, [2**63, 2**63 + 1]),
                                  (np.float32, .1, [1., .1])]:
        x = sparse.csc_array(np.array([values], dtype=dtype))
        flags = rust.MissingIndicator(missing_values=marker, features="all").fit_transform(x)
        assert_array_equal(flags.toarray(), [[False, True]])
    x = sparse.csr_matrix((np.array([100, 100, 2], dtype=np.int8), [1, 1, 0], [0, 2, 3]),
                          shape=(2, 2))
    flags = rust.MissingIndicator(missing_values=200).fit_transform(x)
    check_csc(flags, sparse.csc_matrix([[True], [False]]))
    assert x.nnz == 3
    assert_array_equal(x.data, [100, 100, 2])
    key = 2**63 + 1
    data = np.array([2**63, 1, 2**63, 2], dtype=np.uint64)
    for x in (sparse.coo_array((data, ([0, 0, 1, 1], [1, 1, 1, 1])), shape=(2, 2)),
              sparse.csr_matrix((data, [1] * 4, [0, 2, 4]), shape=(2, 2))):
        flags = rust.MissingIndicator(missing_values=key).fit_transform(x)
        check_csc(flags, sparse.csc_matrix([[True], [False]]))
        assert x.nnz == 4


@pytest.mark.parametrize("make", [np.asarray, sparse.csr_array, sparse.csc_matrix])
def test_modes_and_constant_fills_include_blank_coordinates(make, restore):
    x = np.array([[-2, 2, -9], [0, 0, -9], [0, 0, -9], [-2, 2, -9]], dtype=np.int16)
    q = np.array([[-9, -9, -9], [0, 0, 12]], dtype=np.int16)
    for strategy, value, stats in [("most_frequent", None, [-2, 0, 0]),
                                   ("constant", -5, [-5, -5, -5])]:
        options = dict(missing_values=-9, strategy=strategy, fill_value=value,
                       keep_empty_features=True, add_indicator=True)
        model = clone(rust.SimpleImputer(**options)).fit(make(x))
        ref = impute.SimpleImputer(**options).fit(x)
        assert_array_equal(model.statistics_, stats)
        saved = restore(model).set_params(fill_value=99)
        expected = ref.transform(q)
        assert_array_equal(saved.transform(q), expected)
        assert_array_equal(saved.transform(sparse.csr_array(q)).toarray(), expected)
        assert_array_equal(saved.indicator_.features_, [2])
    for bad in (2.5, 2., 40000):
        with pytest.raises(ValueError, match="fill_value"):
            rust.SimpleImputer(strategy="constant", fill_value=bad, missing_values=-9).fit(make(x))


@pytest.mark.parametrize("strategy", ["mean", "median"])
@pytest.mark.parametrize("keep", [True, False])
def test_simple_marker_and_mask_follow_fit_across_layout_changes(strategy, keep, restore):
    options = dict(strategy=strategy, missing_values=-9, add_indicator=True, keep_empty_features=keep)
    train = np.array([[0, -9, -9, 1], [0, 2, -9, -9], [3, 0, -9, 4], [0, 7, -9, -9]])
    query = np.array([[-9, -9, 33, -9], [0, 0, -9, 0]])
    for make in (np.asarray, sparse.csr_array):
        model = rust.SimpleImputer(**options)
        ref = impute.SimpleImputer(**options)
        assert not get_tags(model).input_tags.allow_nan
        assert get_tags(clone(model).set_params(missing_values=np.nan)).input_tags.allow_nan
        actual, expected = model.fit_transform(make(train)), ref.fit_transform(make(train))
        if sparse.issparse(expected):
            check_csc(actual, expected)
        else:
            assert_allclose(actual, expected)
        assert_allclose(model.statistics_, ref.statistics_)
        assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
        assert_array_equal(model.indicator_.features_, [1, 2, 3])
        assert model.indicator_.missing_values == -9
        assert_array_equal(model.indicator_.transform(query == -9), (query == -9)[:, 1:])
        saved = restore(model).set_params(missing_values=0)
        with pytest.raises(ValueError, match="zero"):
            saved.fit(sparse.csr_matrix(train))
        assert_allclose(saved.transform(query), ref.transform(query))
        check_csc(saved.transform(sparse.csc_array(query)), ref.transform(sparse.csc_array(query)))
        assert_array_equal(clone(saved).fit(train).indicator_.features_, [0, 1])


@pytest.mark.parametrize("make", [np.asarray, sparse.csr_matrix])
def test_simple_marker_uses_the_input_dtype_for_equality_and_validates_finite_data(make):
    x = np.array([[.1, .2], [.2, .3]], dtype=np.float32)
    for marker in (.1, np.float64(.1)):
        model = rust.SimpleImputer(missing_values=marker, add_indicator=True)
        ref = impute.SimpleImputer(missing_values=marker, add_indicator=True)
        model.fit(make(x))
        ref.fit(make(x))
        assert_array_equal(model.indicator_.features_, ref.indicator_.features_)
        assert_allclose(model.statistics_, ref.statistics_, rtol=1e-6)
        assert_allclose(model.transform(x), ref.transform(x), rtol=1e-6)
        for op in (model.fit, model.transform):
            with pytest.raises(ValueError):
                op(make([[.5, np.nan]]))
    # Only the exact marker is a gap, even if all three integers round
    # to the same double when the observed values cross the binding.
    key = 2**63 + 1
    wide = np.array([[key - 1, key], [key + 1, 3]], dtype=np.uint64)
    fit = rust.SimpleImputer(missing_values=key, add_indicator=True).fit(make(wide))
    assert_array_equal(fit.indicator_.features_, [1])
    assert_array_equal(fit.transform(wide), [[float(key), 3., 1.], [float(key), 3., 0.]])
    with pytest.raises(ValueError):
        fit.transform(make([[1., np.nan]]))


@pytest.mark.parametrize("make", [np.asarray, sparse.csr_array, sparse.coo_matrix])
def test_modes_do_not_merge_distinct_integers_when_converting_to_double(make):
    base = 2**63
    rows = make(np.array([[base], [base + 1]] * 2 + [[4]] * 3 + [[7]], np.uint64))
    # 4 wins, but converting base + 1 to double first would give base four votes.
    with pytest.raises(ValueError, match="representable"):
        rust.SimpleImputer(strategy="most_frequent", missing_values=7).fit(rows)
    # A marker need not be exactly representable; it never enters the vote.
    fit = rust.SimpleImputer(strategy="most_frequent", missing_values=base + 1).fit(rows)
    assert_array_equal(fit.statistics_, [4.])
    assert_array_equal(fit.transform(np.array([[base + 1]], np.uint64)), [[4.]])


def test_simple_marker_combines_duplicate_entries_before_selection():
    data = np.array([2**63, 1, 2**63, 2], dtype=np.uint64)
    x = sparse.coo_array((data, ([0, 0, 1, 1], [1, 1, 1, 1])), shape=(2, 2))
    model = rust.SimpleImputer(missing_values=2**63 + 1, add_indicator=True)
    out = model.fit_transform(x)
    assert_array_equal(out.toarray(), [[0., float(2**63), 1.], [0., float(2**63), 0.]])
    assert x.nnz == 4
    assert_array_equal(x.data, data)


def test_duplicate_coordinates_are_merged_before_missingness_is_decided():
    # One explicit zero, two entries summing to -2 and a NaN sharing its
    # coordinate with 8. Missing counts refer to rows, not stored entries.
    x = sparse.csr_matrix(([0., 5., -7., np.nan, 8., 6., 1.],
                           [2, 0, 0, 1, 1, 0, 1], [0, 5, 7, 7]), shape=(3, 3))
    for strategy in ("mean", "median", "most_frequent", "constant"):
        model = rust.SimpleImputer(strategy=strategy, add_indicator=True)
        expected = impute.SimpleImputer(strategy=strategy, add_indicator=True).fit_transform(x.toarray())
        filled = model.fit_transform(x)
        assert filled.nnz == 6 and filled.has_canonical_format
        assert_allclose(filled.toarray(), expected)
        assert_array_equal(model.indicator_.features_, [1])
    assert not x.has_canonical_format
    assert_array_equal(x.data, [0., 5., -7., np.nan, 8., 6., 1.])


@pytest.mark.parametrize("factory", [rust.SimpleImputer, rust.MissingIndicator])
def test_empty_projection_still_validates_inputs_and_failed_refits_preserve_state(factory):
    model = factory()
    train = sparse.csr_matrix(np.full((3, 2), np.nan if factory is rust.SimpleImputer else 0.))
    empty = model.fit_transform(train)
    assert empty.format == "csc" and empty.shape == (3, 0) and empty.nnz == 0
    conflict = sparse.csr_array(([np.inf, -np.inf], [0, 0], [0, 2]), shape=(1, 2))
    for bad in (conflict, sparse.csc_matrix([[0., np.inf]]), sparse.csr_matrix([[1j, 0.]]),
                sparse.csr_matrix((0, 2)), sparse.csr_array((2, 0))):
        for operation in (model.fit, model.transform):
            with pytest.raises(ValueError):
                operation(bad)
    with pytest.raises(ValueError, match="features"):
        model.transform(sparse.csr_array((2, 1)))
    assert_array_equal(model.get_feature_names_out(), [])
    assert model.transform(train).shape == (3, 0)


def test_sparse_pipeline_reloads_in_another_process_and_keeps_the_trained_flag_columns(tmp_path):
    pipe = rust.Pipeline([("fill", rust.SimpleImputer(add_indicator=True)),
                          ("scale", rust.StandardScaler(with_mean=False)),
                          ("ridge", rust.RidgeClassifier())])
    tags = get_tags(pipe).input_tags
    assert tags.sparse and tags.allow_nan
    labels = [7] * 4 + [99] * 4
    x, q = sparse.csc_array(TRAIN), sparse.csr_matrix(QUERY)
    model = clone(pipe).set_params(fill__strategy="median").fit(x, labels)
    ref = pipeline.Pipeline([("fill", impute.SimpleImputer(strategy="median", add_indicator=True)),
                             ("scale", preprocessing.StandardScaler(with_mean=False)),
                             ("ridge", linear_model.RidgeClassifier(tol=1e-12))]).fit(x, labels)
    assert_array_equal(model.predict(q), ref.predict(q))
    assert_allclose(model.decision_function(q), ref.decision_function(q), atol=1e-12, rtol=1e-12)
    assert_allclose(model.decision_function(QUERY), model.decision_function(q), atol=1e-13)
    path = tmp_path / "pipeline.pkl"
    path.write_bytes(pickle.dumps((model, q, model.decision_function(q))))
    subprocess.run([sys.executable, "-c", """
import pickle, sys
from numpy.testing import assert_array_equal
with open(sys.argv[1], "rb") as stream:
    model, q, expected = pickle.load(stream)
fill = model.named_steps["fill"]
assert_array_equal(fill.indicator_.features_, [1, 2, 3])
assert fill.transform(q).format == "csc"
assert_array_equal(model.predict(q), [7, 7, 99, 7])
assert_array_equal(model.decision_function(q), expected)
""", str(path)], check=True, timeout=45)


def test_sparse_imputation_does_not_make_a_dense_category_encoder_sparse_capable():
    line = rust.Pipeline([("fill", rust.SimpleImputer()), ("hot", rust.OneHotEncoder()),
                          ("logit", rust.LogisticRegression())])
    assert not get_tags(line).input_tags.sparse
    with pytest.raises(TypeError, match="Sparse input"):
        line.fit(sparse.csr_array(TRAIN), [7] * 4 + [99] * 4)
