"""Only a stored NaN marks a missing observation. A zero may be absent."""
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


@pytest.mark.parametrize("container", [sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array, sparse.csc_array])
@pytest.mark.parametrize("strategy", ["mean", "median"])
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


def test_duplicate_coordinates_are_merged_before_missingness_is_decided():
    # One explicit zero, two entries summing to -2 and a NaN sharing its
    # coordinate with 8. Missing counts refer to rows, not stored entries.
    x = sparse.csr_matrix(([0., 5., -7., np.nan, 8., 6., 1.],
                           [2, 0, 0, 1, 1, 0, 1], [0, 5, 7, 7]), shape=(3, 3))
    for strategy in ("mean", "median"):
        model = rust.SimpleImputer(strategy=strategy, add_indicator=True)
        expected = impute.SimpleImputer(strategy=strategy, add_indicator=True).fit_transform(x.toarray())
        filled = model.fit_transform(x)
        assert filled.nnz == 6 and filled.has_canonical_format
        assert_allclose(filled.toarray(), expected)
        assert_array_equal(model.indicator_.features_, [1])
    assert not x.has_canonical_format
    assert_array_equal(x.data, [0., 5., -7., np.nan, 8., 6., 1.])


def test_repeated_readings_can_overflow_before_they_cancel():
    big = np.finfo(float).max
    x = sparse.csr_array(([big, 3., big, -3., -big, -big, 1., 5., np.nan, 4.],
                          [1, 0, 1, 0, 1, 1, 1, 2, 2, 2], [0, 9, 10]), shape=(2, 3))
    before = x.copy()
    model = rust.SimpleImputer(add_indicator=True)
    result = model.fit_transform(x)
    assert_array_equal(model.statistics_, [0., .5, 4.])
    assert_array_equal(result.toarray(), [[0., 1., 4., 1.], [0., 0., 4., 0.]])
    assert result.nnz == 5  # Keep the explicit zero in column 0.
    for key in ("data", "indices", "indptr"):
        assert_array_equal(getattr(x, key), getattr(before, key))
    # A sum that remains out of range is not a missing observation.
    bad = sparse.coo_matrix(([big, big], ([0, 0], [0, 0])), shape=(1, 3))
    with pytest.raises(ValueError):
        model.fit(bad)
    assert_array_equal(model.statistics_, [0., .5, 4.])


def test_adjacent_duplicate_runs_keep_their_own_rounding_and_missingness():
    # In one column, only the row offsets separate the runs. The tiny term
    # breaks a halfway tie; the nested cancellation needs two residuals.
    big = np.finfo(float).max
    runs = [[2.**54, 1., -2.**54], [1., 2.**-53, np.nextafter(0., 1.)],
            [2.**120, 2.**60, 1., -2.**60, -2.**120], [big, big, -big, -big, 4.],
            [np.nan, 2., 3.], [2., -2.]] * 128
    values = np.concatenate(runs)
    offsets = np.cumsum([0, *map(len, runs)])
    x = sparse.csr_array((values, np.zeros(values.size, dtype=int), offsets), shape=(len(runs), 1))
    model = rust.SimpleImputer().fit([[7.]])
    with np.errstate(over="raise", invalid="raise"):
        result = model.transform(x)
    assert_array_equal(result.data, [1., np.nextafter(1., 2.), 1., 4., 7., 0.] * 128)
    assert_array_equal(result.indices, np.arange(len(runs)))
    assert_array_equal(x.data, np.concatenate(runs))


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
