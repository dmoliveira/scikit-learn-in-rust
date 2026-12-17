"""Propagate names through the same fitted steps and branches as the values."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import impute, preprocessing
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import FeatureUnion, Pipeline

import sklearn_rust as rust


X = np.array([[1., 3., 2., 8.], [0., 1., 4., 7.], [1., 2., 3., 6.]])
NAMES = ["group", "height", "size", "温度"]


@pytest.mark.parametrize("verbose", [
    True, False, "{feature_name}@{transformer_name}", lambda branch, field: f"{branch}/{field}",
])
def test_column_names_follow_fitted_selectors_and_remainder(verbose):
    def build(cls, lib):
        branches = [("code", lib.OrdinalEncoder(), lambda x: [-1, 0]),
                    ("unused", lib.FunctionTransformer(), []),
                    ("omit", "drop", [1])]
        return cls(branches, remainder=lib.OrdinalEncoder(), verbose_feature_names_out=verbose)

    model = clone(build(rust.ColumnTransformer, rust))
    ref = build(ColumnTransformer, preprocessing)
    with pytest.raises(NotFittedError):
        model.get_feature_names_out()
    assert_array_equal(model.fit_transform(X), ref.fit_transform(X))
    model.set_params(remainder="drop", transformers=[])
    for supplied in (None, NAMES):
        actual = model.get_feature_names_out(supplied)
        assert_array_equal(actual, ref.get_feature_names_out(supplied), strict=True)
        assert len(actual) == model.transform(X[:1]).shape[1]
    with pytest.raises(ValueError):
        model.get_feature_names_out(NAMES[:-1])


@pytest.mark.parametrize("kind", ["union", "columns"])
@pytest.mark.parametrize("callback", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_join_rejects_a_lossy_integer_branch(kind, callback, compressed):
    from scipy import sparse

    def keys(low):
        if compressed:
            parts = np.array([2**63, low, 5], dtype=np.uint64)
            return sparse.csr_array((parts, [0, 0, 0], [0, 2, 3]), shape=(2, 1))
        return np.array([[2**63 + low], [5]], dtype=np.uint64)

    ones = rust.FunctionTransformer(lambda x: np.ones((x.shape[0], 1)))
    key = rust.FunctionTransformer() if callback else "passthrough"

    def build(branches):
        if kind == "columns":
            return rust.ColumnTransformer([(name, step, [0]) for name, step in branches])
        return rust.FeatureUnion(branches)

    model = build([("flag", ones), ("key", key)])
    good = model.fit_transform(keys(0))
    assert int(good[0, 1]) == 2**63
    for method in (model.transform, model.fit_transform):
        with pytest.raises(ValueError, match="key.*lose integer precision"):
            method(keys(1))
    raw = build([("key", key)]).fit_transform(keys(1))
    assert int(raw[0, 0]) == 2**63 + 1


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_pipeline_names_feed_a_weighted_union_and_sparse_expansion(method):
    def build(pipe, columns, union, lib):
        select = columns([("keep", "passthrough", [2, 1]), ("other", "drop", [0])],
                         remainder="passthrough", verbose_feature_names_out=False)
        expand = lib.KBinsDiscretizer(n_bins=2, encode="onehot", strategy="uniform")
        branches = union([("bins", expand), ("unused", "drop"), ("raw", "passthrough")],
                         transformer_weights={"raw": 2.})
        return pipe([("columns", select), ("skip", None), ("both", branches), ("end", "passthrough")])

    model = build(rust.Pipeline, rust.ColumnTransformer, rust.FeatureUnion, rust)
    ref = build(Pipeline, ColumnTransformer, FeatureUnion, preprocessing)
    with pytest.raises(NotFittedError):
        model.get_feature_names_out()
    getattr(model, method)(X)
    getattr(ref, method)(X)
    actual = model.transform(X[::-1])
    assert actual.format == "csr"
    assert_array_equal(actual.toarray(), ref.transform(X[::-1]).toarray())
    for supplied in (None, NAMES):
        names = model.get_feature_names_out(supplied)
        assert_array_equal(names, ref.get_feature_names_out(supplied), strict=True)
        assert names.shape == (actual.shape[1],)
    with pytest.raises(ValueError):
        model.get_feature_names_out(["a"])


@pytest.mark.parametrize("model", [
    rust.ColumnTransformer([("a", "passthrough", [0]), ("b", "passthrough", [0])]),
    rust.FeatureUnion([("a", "passthrough"), ("b", rust.OrdinalEncoder())]),
])
def test_unprefixed_duplicate_names_require_disambiguation(model):
    model.fit(X)
    names = model.get_feature_names_out()
    assert len(set(names)) == len(names)
    with pytest.raises(ValueError, match="verbose_feature_names_out"):
        model.set_params(verbose_feature_names_out=False).get_feature_names_out()
    assert_array_equal(model.set_params(verbose_feature_names_out=True).get_feature_names_out(), names)


@pytest.mark.parametrize("model", [
    rust.Pipeline([("bad", rust.FunctionTransformer())]),
    rust.FeatureUnion([("bad", rust.FunctionTransformer())]),
    rust.ColumnTransformer([("bad", rust.FunctionTransformer(), [2])]),
])
def test_unnamed_step_identified_in_error(model):
    model.fit(X)
    with pytest.raises(AttributeError, match="bad.*get_feature_names_out"):
        model.get_feature_names_out()


def test_dropped_branches_need_no_names_or_data():
    for model in (rust.FeatureUnion([("skip", "drop")]),
                  rust.ColumnTransformer([("skip", "drop", [0])])):
        assert model.fit_transform(X).shape == (3, 0)
        assert_array_equal(model.get_feature_names_out(), np.empty(0, dtype=object), strict=True)


def test_union_accepts_names_passed_through_a_pipeline_unchanged():
    step = rust.Pipeline([("skip", "passthrough")])
    model = rust.FeatureUnion([("all", step)], verbose_feature_names_out=False).fit(X)
    assert_array_equal(model.get_feature_names_out(NAMES), NAMES)


def test_text_branches_name_their_vocabularies_without_an_input_width():
    docs = ["rain today", "sun today"]
    model = rust.FeatureUnion([("count", rust.CountVectorizer()), ("tf", rust.TfidfVectorizer())])
    assert model.fit_transform(docs).shape == (2, 6)
    assert_array_equal(model.get_feature_names_out(),
                       ["count__rain", "count__sun", "count__today", "tf__rain", "tf__sun", "tf__today"])


@pytest.mark.parametrize("sparse", [False, True])
def test_saved_pipeline_names_follow_indicators_categories_and_fitted_remainder(restore, sparse):
    train = np.array([
        [1., np.nan, "tea", 11.], [np.nan, np.nan, "coffee", 15.], [4., np.nan, "tea", 9.],
    ], dtype=object)
    query = np.array([[np.nan, 8., "tea", 10.], [2., np.nan, "other", 19.]], dtype=object)
    names = ["age", "empty", "drink", "cost"]

    def build(pipe, columns, fill, ops):
        features = columns([
            ("value", fill(add_indicator=True), [0, 1]),
            ("omit", "drop", []),
            ("choice", ops.OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                         sparse_output=sparse, dtype=np.int32), [2]),
        ], remainder=ops.StandardScaler(), sparse_threshold=1.)
        return pipe([("features", features),
                     ("identity", ops.FunctionTransformer(feature_names_out="one-to-one"))])

    fitted = build(rust.Pipeline, rust.ColumnTransformer, rust.SimpleImputer, rust).fit(train)
    ref = build(Pipeline, ColumnTransformer, impute.SimpleImputer, preprocessing).fit(train)
    fitted.named_steps["features"].set_params(remainder="drop", transformers=[])
    saved = restore(fitted)
    actual, expected = saved.transform(query), ref.transform(query)
    if sparse:
        assert actual.format == expected.format == "csr"
        actual, expected = actual.toarray(), expected.toarray()
    assert_allclose(actual, expected, atol=1e-14)
    for supplied in (None, names):
        labels = saved.get_feature_names_out(supplied)
        assert_array_equal(labels, ref.get_feature_names_out(supplied), strict=True)
        assert len(labels) == actual.shape[1]
