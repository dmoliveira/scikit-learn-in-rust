"""A text pipeline starts with documents, not a numeric feature matrix."""
import json
import pickle
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import sklearn_rust as rust


DOCS = ["green green café", "blue blue red", "red green", "blue orange",
        "yellow green", "東京 yellow", "green red"]
QUERY = ["blue 東京", "green café", "", "never-seen"]


def text_pipeline():
    return rust.Pipeline([("vector", rust.TfidfVectorizer(sparse_output=True)),
                          ("svd", rust.TruncatedSVD(random_state=42))])


def test_reloaded_text_projection_keeps_training_coordinates_in_a_new_process():
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline

    pipeline = text_pipeline().fit(iter(DOCS))
    reference = Pipeline([("vector", TfidfVectorizer()),
                          ("svd", TruncatedSVD(random_state=42))]).fit(DOCS)
    test = pipeline.transform(iter(QUERY))
    expected = reference.transform(QUERY)
    # A new fit may flip a singular vector. Reloading must not.
    assert_allclose(test @ test.T, expected @ expected.T, atol=1e-12)
    assert_array_equal(test[2:], np.zeros((2, 2)))
    assert_array_equal(pipeline.get_feature_names_out(), reference.get_feature_names_out())
    code = """
import json, pickle, sys
model, query = pickle.loads(sys.stdin.buffer.read())
words = model.named_steps["vector"]
print(json.dumps([words.get_feature_names_out().tolist(), words.idf_.tolist(),
                  model.transform(iter(query)).tolist()]))
"""
    result = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True,
                            input=pickle.dumps((pipeline, QUERY)), timeout=30)
    words, idf, coordinates = json.loads(result.stdout)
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
