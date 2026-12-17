"""Binary term frequency is a choice of inputs, not a threshold on TF-IDF."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone
from sklearn.feature_extraction import text

import sklearn_rust as rust


@pytest.mark.parametrize("name,options", [
    ("CountVectorizer", {}),
    ("TfidfVectorizer", {"norm": None, "sublinear_tf": True}),
    ("TfidfVectorizer", {"norm": "l1", "smooth_idf": False}),
    ("TfidfVectorizer", {"norm": "l2", "use_idf": False}),
])
@pytest.mark.parametrize("compressed", [False, True])
def test_presence_before_weighting_survives_reload(name, options, compressed, restore):
    docs = ["rose rose GOAL", "goal", "", "goal 東京"]
    query = ["rose rose rose goal", "new", "", "東京 東京"]
    ref = getattr(text, name)(binary=True, **options)
    model = getattr(rust, name)(binary=np.bool_(True), sparse_output=compressed, **options)

    def compare(actual, expected):
        assert sparse.isspmatrix_csr(actual) == compressed
        if compressed:
            assert actual.has_canonical_format and actual.nnz == expected.nnz
            actual = actual.toarray()
        assert_allclose(actual, expected.toarray(), atol=0, rtol=1e-14)

    compare(model.fit_transform(iter(docs)), ref.fit_transform(docs))
    saved = restore(model)
    assert_array_equal(saved.get_feature_names_out(), ["goal", "rose", "東京"])
    assert saved.vocabulary_ == ref.vocabulary_
    compare(saved.transform(iter(query)), ref.transform(query))
    # Binary counts can change immediately, independently of the fitted weights.
    saved.set_params(binary=False)
    ref.set_params(binary=False)
    compare(saved.transform(query), ref.transform(query))
    if hasattr(ref, "idf_"):
        assert_allclose(saved.idf_, ref.idf_, rtol=1e-14)
    assert model.binary and not clone(saved).binary


@pytest.mark.parametrize("estimator", [rust.CountVectorizer, rust.TfidfVectorizer])
def test_legacy_vocabulary_defaults_to_occurrences_and_rejects_invalid_flags(estimator, restore):
    words = estimator().fit(["goal goal rose"])
    before = words.transform(["goal goal rose"])
    del words.binary  # Earlier Python records have no binary parameter.
    saved = restore(words)
    assert clone(saved).binary is False
    for bad in [1, "false", None, np.array(True)]:
        saved.set_params(binary=bad)
        for op in (saved.fit, saved.fit_transform, saved.transform):
            with pytest.raises(ValueError, match="binary"):
                op(["other"])
    assert_array_equal(saved.set_params(binary=False).transform(["goal goal rose"]), before)


def test_changing_only_the_query_is_different_from_refitting_the_pipeline(restore):
    docs, y, weights = ["goal", "rose rose"], [7, 41], [2, 1]
    query = ["goal rose rose"]
    pipe = rust.Pipeline([("words", rust.CountVectorizer(sparse_output=True)),
                          ("nb", rust.MultinomialNB())])
    fitted = pipe.fit(docs, y, nb__sample_weight=weights)
    assert_allclose(fitted.predict_proba(query)[0, 0], 2/5)
    saved = restore(fitted).set_params(words__binary=True)
    assert_allclose(saved.predict_proba(query)[0, 0], 2/3)
    retrained = clone(saved).fit(docs, y, nb__sample_weight=weights)
    assert_array_equal(retrained.named_steps["nb"].feature_count_, [[2, 0], [0, 1]])
    assert_allclose(retrained.predict_proba(query)[0, 0], 27/43)
    assert_array_equal(fitted.predict(query), [41])
    assert_array_equal(retrained.predict(query), [7])
