"""Propagate names through the same fitted steps and branches as the values."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import impute, preprocessing
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import FeatureUnion, Pipeline

import sklearn_rust as rust


X = np.array([[1., 3., 2., 8.], [0., 1., 4., 7.], [1., 2., 3., 6.]])
NAMES = ["group", "height", "size", "温度"]


def _compose(kind, steps):
    if kind == "columns":
        return rust.ColumnTransformer([(key, trans, [0, 1]) for key, trans in steps],
                                      sparse_threshold=1.)
    return rust.FeatureUnion(steps)


@pytest.mark.parametrize("kind", ["columns", "union"])
@pytest.mark.parametrize("csr", [False, True])
def test_branch_values_and_names_are_captured_before_scratch_reuse(kind, csr):
    scratch = sparse.csr_matrix(np.ones((len(X), 1))) if csr else np.empty((len(X), 1))
    labels = np.empty(1, dtype=object)

    def select(j):
        def transform(x):
            (scratch.data if csr else scratch[:, 0])[:] = x[:, j]
            return scratch

        def names(_, supplied):
            labels[0] = supplied[j]
            return labels

        return rust.FunctionTransformer(transform, feature_names_out=names)

    # Include a genuine zero-width output between two callbacks. The
    # second transformer writes to the very same dense/CSR and name buffers.
    empty = rust.FunctionTransformer(lambda x: x[:, :0], feature_names_out=lambda t, n: [])
    model = _compose(kind, [("z", select(1)), ("empty", empty), ("a", select(0))])
    train = model.fit_transform(X)
    query = model.transform(X[::-1])
    for result, inputs in ((train, X), (query, X[::-1])):
        values = result.toarray() if sparse.issparse(result) else result
        assert_array_equal(values, inputs[:, [1, 0]])
    assert_array_equal(model.get_feature_names_out(NAMES), ["z__height", "a__group"])


@pytest.mark.parametrize("kind", ["columns", "union"])
@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_equal_total_cannot_hide_moved_features_or_names(kind, method):
    def branch(first):
        def transform(x):
            # From [0, 2] to [1, 1], changing order at fixed total width.
            cut = int(len(x) == 1)
            return x[:, :cut] if first else x[:, cut:2][:, ::-1]

        return rust.FunctionTransformer(transform, feature_names_out=lambda _, n: n[:1])

    model = _compose(kind, [("left", branch(True)), ("right", branch(False))])
    getattr(model, method)(X)
    with pytest.raises(ValueError, match="left"):
        model.transform(X[:1])
    with pytest.raises(ValueError, match="left"):
        model.get_feature_names_out(NAMES)
    assert_array_equal(model.transform(X), X[:, [1, 0]])


@pytest.mark.parametrize("kind", ["columns", "union"])
@pytest.mark.parametrize("bad", ["x", "x__arg", "verbose_feature_names_out"])
def test_ambiguous_branch_name_fails_before_fitting(kind, bad):
    called = []
    first = rust.FunctionTransformer(lambda x: called.append(1) or x)
    model = _compose(kind, [("x", first), (bad, "drop")])
    with pytest.raises(ValueError, match="name"):
        model.fit_transform(X)
    assert not called


@pytest.mark.parametrize("csr", [False, True])
@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_union_in_place_scaler_cannot_rewrite_a_sibling_or_the_input(csr, method):
    data = sparse.csr_matrix(X) if csr else X.copy()
    scaler = rust.StandardScaler(with_mean=False, copy=False)
    model = rust.FeatureUnion([("before", "passthrough"), ("scale", scaler),
                               ("after", "passthrough")], transformer_weights={"after": -2.})
    train = getattr(model, method)(data)
    expected = np.hstack((X, X / X.std(axis=0), -2. * X))
    if method == "fit_transform":
        assert_allclose(train.toarray() if csr else train, expected)
    result = model.transform(data)
    assert_allclose(result.toarray() if csr else result, expected)
    assert_array_equal(data.toarray() if csr else data, X)


def test_union_reuses_fitted_slots_and_weights_after_callbacks_and_failed_refit():
    steps, weights = [], {"last": -2.}

    def change_plan(x):
        steps.clear()
        weights["last"] = 0.
        return x[:, :1]

    steps.extend([("first", rust.FunctionTransformer(change_plan)), ("last", "passthrough")])
    model = rust.FeatureUnion(steps, transformer_weights=weights)
    expected = np.column_stack([X[:, 0], -2. * X])
    assert_array_equal(model.fit_transform(X), expected)
    assert [name for name, _ in model.transformer_list_] == ["first", "last"]
    assert_array_equal(model.transform(X), expected)
    bad = rust.FunctionTransformer(lambda x: x[:-1])
    with pytest.raises(ValueError, match="row"):
        model.set_params(transformer_list=[("last", bad)]).fit_transform(X)
    assert_array_equal(model.transform(X), expected)


def test_union_rename_cannot_relabel_raw_branches():
    def rename(_, names):
        names[0] = "sensor"
        return names

    raw = np.array(NAMES, dtype=object)
    model = rust.FeatureUnion([("before", "passthrough"),
                               ("change", rust.FunctionTransformer(feature_names_out=rename)),
                               ("after", "passthrough")]).fit(X)
    assert_array_equal(model.get_feature_names_out(raw)[::len(raw)],
                       ["before__group", "change__sensor", "after__group"])
    assert_array_equal(raw, NAMES)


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


def test_saved_union_with_fitted_templates_retains_weights_and_names(restore):
    # Earlier unions fitted the constructor's steps in place, and saved
    # n_features_in_ when the input had a column count.
    scale = rust.StandardScaler().fit(X)
    model = rust.FeatureUnion([("scale", scale), ("skip", "drop"), ("raw", "passthrough")],
                              transformer_weights={"raw": -2.})
    model.n_features_in_ = X.shape[1]
    vars(model).pop("_widths", None)
    saved = restore(model)
    q = X[:1]
    saved.transformer_weights["raw"] = 0.
    assert_allclose(saved.transform(q), np.column_stack((scale.transform(q), -2. * q)))
    assert_array_equal(saved.get_feature_names_out(NAMES),
                       [f"{step}__{name}" for step in ("scale", "raw") for name in NAMES])
    assert saved.fit(X)._widths == {"scale": 4, "raw": 4}


def test_saved_text_union_uses_its_fitted_vocabulary_without_an_input_width(restore):
    docs = ["rain today", "sun today"]
    count = rust.CountVectorizer(sparse_output=True).fit(docs)
    model = rust.FeatureUnion([("count", count)])
    # New templates can themselves be fitted; that alone does not fit a union.
    with pytest.raises(NotFittedError):
        restore(model).transform(["sun"])
    vars(model).pop("_widths", None)
    saved = restore(model)
    assert not hasattr(saved, "n_features_in_")
    assert_array_equal(saved.transform(["sun"]).toarray(), [[0., 1., 0.]])
    assert_array_equal(saved.get_feature_names_out(), ["count__rain", "count__sun", "count__today"])
    assert_array_equal(saved.fit(["cloud cloud"]).get_feature_names_out(), ["count__cloud"])


def test_saved_unfitted_vectorizer_does_not_fit_the_union(restore):
    model = rust.FeatureUnion([("count", rust.CountVectorizer())])
    vars(model).pop("_widths", None)
    saved = restore(model)
    assert not hasattr(saved, "transformer_list_")
    with pytest.raises(NotFittedError):
        saved.get_feature_names_out()


class _WordLookup:
    def fit(self, docs, y=None):
        self.words_ = set(docs)
        return self

    def transform(self, docs):
        return np.array([[doc in self.words_] for doc in docs])


@pytest.mark.parametrize("nested", [False, True])
def test_saved_custom_branch_does_not_require_sklearn_to_reload(monkeypatch, restore, nested):
    import sys

    step = rust.Pipeline([("lookup", _WordLookup())]) if nested else _WordLookup()
    step.fit(["rain", "sun"])
    model = rust.FeatureUnion([("seen", step)])
    vars(model).pop("_widths", None)
    monkeypatch.setitem(sys.modules, "sklearn.exceptions", None)
    assert_array_equal(restore(model).transform(["rain", "snow"]), [[True], [False]])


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
