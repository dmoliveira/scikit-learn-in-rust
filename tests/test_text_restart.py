"""A text pipeline starts with documents, not a numeric feature matrix."""
import os
import pickle

import joblib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

import sklearn_rust as rust


DOCS = ["green green café", "blue blue red", "red green", "blue orange",
        "yellow green", "東京 yellow", "green red"]
QUERY = ["blue 東京", "green café", "", "never-seen"]


def text_pipeline():
    return rust.Pipeline([("vector", rust.TfidfVectorizer(sparse_output=True)),
                          ("svd", rust.TruncatedSVD(random_state=42))])


@pytest.mark.parametrize("binary", [False, True])
def test_reloaded_text_projection_keeps_training_coordinates_in_a_new_process(binary):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline

    pipeline = text_pipeline().set_params(vector__binary=binary).fit(iter(DOCS))
    reference = Pipeline([("vector", TfidfVectorizer(binary=binary)),
                          ("svd", TruncatedSVD(random_state=42))]).fit(DOCS)
    query = [*QUERY, "red red red blue"]
    test = pipeline.transform(iter(query))
    expected = reference.transform(query)
    # A new fit may flip a singular vector. Reloading must not.
    assert_allclose(test @ test.T, expected @ expected.T, atol=1e-12)
    assert_array_equal(test[2:4], np.zeros((2, 2)))
    assert_array_equal(pipeline.get_feature_names_out(), reference.get_feature_names_out())

    def project(model, query):
        words = model.named_steps["vector"]
        return os.getpid(), words.get_feature_names_out(), words.idf_, model.transform(iter(query))

    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        (pid, words, idf, coordinates), = joblib.Parallel(n_jobs=2)(
            [joblib.delayed(project)(pipeline, query)])
    assert pid != os.getpid()
    assert_array_equal(words, reference.named_steps["vector"].get_feature_names_out())
    assert_allclose(idf, reference.named_steps["vector"].idf_)
    assert_array_equal(coordinates, test)


def test_sparse_text_copy_keeps_aliases_and_empty_query_rows(restore):
    model = text_pipeline()
    z = model.fit_transform(iter(DOCS))
    assert_allclose(z, model.transform(DOCS), atol=1e-12)
    original = model.named_steps["vector"]
    words, resumed = restore((original, model))
    assert words is resumed.named_steps["vector"] and words is not original
    before = model.transform(QUERY)
    original.fit(["unrelated vocabulary"])
    out = words.transform(QUERY)
    assert_array_equal(out.indptr, [0, 2, 4, 4, 4])
    assert_array_equal(out.indices, [0, 6, 1, 2])
    assert_array_equal(resumed.transform(QUERY), before)
    assert_array_equal(resumed.transform(QUERY[::-1]), before[::-1])
    assert_array_equal(resumed.transform(QUERY[1:2]), before[1:2])
    with pytest.raises(ValueError, match="single string"):
        resumed.transform(QUERY[0])
    with pytest.raises(ValueError, match="sparse"):
        resumed.transform(out)


def test_reloaded_counts_then_weighting_match_the_combined_transform(restore):
    counts = rust.CountVectorizer(sparse_output=True).fit(DOCS)
    tfidf = rust.TfidfTransformer(sparse_output=True).fit(counts.transform(DOCS))
    copied, weighting = restore((counts, tfidf))
    assert_array_equal(copied.get_feature_names_out(), counts.get_feature_names_out())
    names = copied.get_feature_names_out()
    assert_array_equal(weighting.get_feature_names_out(names), names, strict=True)
    actual = weighting.transform(copied.transform(QUERY))
    expected = rust.TfidfVectorizer().fit(DOCS).transform(QUERY)
    assert_array_equal(actual.toarray(), expected)
    assert_array_equal(weighting.idf_, tfidf.idf_)


@pytest.mark.parametrize("sort", [False, True])
def test_record_checkpoint_keeps_column_permutation_and_signed_stored_zero(restore, sort):
    model = rust.DictVectorizer(sort=sort).fit([{"z": 1., "a": 4.}, {"city": "Oslo"}])
    query = [{"z": -0., "city": "Oslo"}, {"other": 9.}, {}, {"a": 1.}]
    copied = restore(model)
    actual, expected = copied.transform(query), model.transform(query)
    assert_array_equal(copied.get_feature_names_out(), model.get_feature_names_out())
    assert_array_equal(actual.indptr, [0, 2, 2, 2, 3])
    assert_array_equal(actual.indices, expected.indices)
    assert_array_equal(actual.data.view(np.uint64), expected.data.view(np.uint64))
    assert restore(rust.DictVectorizer().fit([{}])).transform(query).shape == (4, 0)


def test_fitted_text_decoder_rejects_changed_columns_and_wrong_native_types():
    words = rust.TfidfVectorizer().fit(["rain sky", "rain"])
    restore, (version, native, payload) = words._model.__reduce__()
    assert version == 1
    assert restore(version, native, payload).terms() == ["rain", "sky"]
    with pytest.raises(ValueError):
        restore(version, native, payload.replace(b"sky", b"air"))
    with pytest.raises(ValueError):
        restore(version, rust._native.Tfidf, payload)
    with pytest.raises(ValueError):
        restore(version, native, payload + b"\x00")


@pytest.mark.parametrize("degree,distinct,bias", [
    (0, False, True), (2, False, True), ((2, 3), False, False), ((2, 5), True, False),
])
def test_saved_monomials_keep_column_order_and_ignore_pending_settings(restore, degree, distinct, bias):
    from sklearn.preprocessing import PolynomialFeatures

    train = np.array([[1., 2., -1.], [2., 3., 0.]])
    query = np.array([[0., 1., 3.], [-2., 2., 7.], [0., 0., 0.]])
    options = dict(degree=degree, interaction_only=distinct, include_bias=bias)
    ref = PolynomialFeatures(**options).fit(train)
    model = rust.PolynomialFeatures(**options).fit(sparse.csc_matrix(train))
    model.set_params(degree=1, interaction_only=not distinct, include_bias=not bias)
    saved = restore(model)
    assert saved.n_output_features_ == ref.n_output_features_
    assert_array_equal(saved.get_feature_names_out(), ref.get_feature_names_out(), strict=True)
    assert_array_equal(saved.powers_, ref.powers_, strict=True)
    assert_array_equal(saved.transform(query), ref.transform(query))
    assert_array_equal(saved.transform(sparse.csr_matrix(query)).toarray(), ref.transform(query))
    with pytest.raises(ValueError):
        saved.transform(query[:, :2])


@pytest.mark.skipif(np.intp(0).itemsize < 8, reason="more than 2**32 output columns")
def test_saved_plan_does_not_materialize_the_exponents():
    width = 10_000_000
    x = sparse.csr_matrix(([2., -3.], [0, width - 1], [0, 2]), shape=(1, width))
    payload = pickle.dumps(rust.PolynomialFeatures().fit(x))
    assert len(payload) < 1024
    model = pickle.loads(payload)
    assert model.n_output_features_ == 50_000_015_000_001
    z = model.transform(x)
    assert_array_equal(z.indices, [0, 1, width, width + 1, 2 * width, z.shape[1] - 1])
    assert_array_equal(z.data, [1., 2., -3., 4., -6., 9.])


def test_worker_predicts_with_the_fitted_interaction_columns():
    def predict(model, x):
        return os.getpid(), model.predict(x)

    x = np.random.default_rng(328).normal(size=(71, 4))
    y = x[:, 1] * x[:, 2] - x[:, 3]
    model = rust.Pipeline([("terms", rust.PolynomialFeatures(interaction_only=True, include_bias=False)),
                           ("regression", rust.Ridge(alpha=.1))]).fit(x[:53], y[:53])
    query = sparse.csr_matrix(x[53:])
    expected = model.predict(query)
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        (pid, result), = joblib.Parallel(n_jobs=2)([joblib.delayed(predict)(model, query)])
    assert pid != os.getpid()
    assert_array_equal(result, expected)
