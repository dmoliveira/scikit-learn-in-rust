"""Independent reference cases for text features and sparse matrices."""
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import naive_bayes
from sklearn.base import clone
from sklearn.datasets import load_digits
from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction import DictVectorizer, text

import sklearn_rust as rust


@pytest.mark.parametrize("rows", [np.asarray, sparse.csr_matrix, sparse.csc_array])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("norm", [None, "l1", "l2"])
@pytest.mark.parametrize("use_idf", [True, False])
def test_tfidf_precision_follows_training_weights_and_query_counts(rows, compressed, norm, use_idf):
    data = np.array([[0, 0, 2], [0, 1, 1], [3, 2, 1], [1, 1, 1], [0, 0, 0]])
    opts = dict(norm=norm, use_idf=use_idf, sublinear_tf=True)
    model = rust.TfidfTransformer(sparse_output=compressed, **opts)
    for training in (np.float32, np.float64):
        train = rows(data.astype(training))
        reference = text.TfidfTransformer(**opts).fit(train)
        index = model.fit_index(train)
        if use_idf:
            assert_array_equal(model.idf_, reference.idf_, strict=True)
        else:
            assert not hasattr(model, "idf_")
        saved = pickle.loads(pickle.dumps(model))
        for dtype in (np.float32, np.float64, np.int32):
            query = rows(data[::-1].astype(dtype))
            target = reference.transform(query)
            actual = saved.transform(query)
            assert sparse.issparse(actual) == compressed
            assert actual.dtype == target.dtype
            assert_allclose(actual.toarray() if compressed else actual, target.toarray(),
                            rtol=2e-6, atol=1e-7)
        scores, ids = index.top_k(train, 2)
        expected = reference.transform(train).toarray().astype(np.float64)
        assert_allclose(scores, np.take_along_axis(expected @ expected.T, ids, axis=1),
                        rtol=2e-6, atol=1e-7)
        assert model.fit_transform(train).dtype == training
        with pytest.raises(ValueError):
            model.fit(np.array([[-1., 0., 0.]], dtype=np.float32))
        assert_array_equal(model.transform(train).toarray() if compressed else model.transform(train),
                           saved.transform(train).toarray() if compressed else saved.transform(train))


def test_dictionary_preserves_stored_zeros_and_unseen_rows():
    train = [{"right": 1.}, {"left": 2.}]
    rows = [{"right": -0., "left": 3.}, {"typo": 100.}, {}, {"left": 0.}]
    actual = rust.DictVectorizer(sparse=True).fit(train).transform(rows)
    expected = DictVectorizer().fit(train).transform(rows)
    assert_array_equal(actual.indptr, expected.indptr)
    assert_array_equal(actual.indices, expected.indices)
    assert_array_equal(actual.data.view(np.uint64), expected.data.view(np.uint64))


def test_dictionary_fit_transform_reads_a_generator_once():
    rows = [{"b": 4.}, {}, {"a": 1., "c": 3.}]
    ref = DictVectorizer(sparse=False).fit_transform(iter(rows))
    model = rust.DictVectorizer(sparse=False)
    assert_array_equal(model.fit_transform(iter(rows)), ref)
    assert_array_equal(model.transform({"c": 1., "d": 2.}), [[0., 0., 1.]])

    def records():
        row = {}
        for i in range(4):
            row["a"] = i
            yield row

    assert_array_equal(model.fit_transform(records())[:, 0], np.arange(4))


@pytest.mark.parametrize("sort", [True, False])
@pytest.mark.parametrize("compressed", [True, False])
def test_dictionary_mixed_records_and_categorical_counts(sort, compressed):
    opts = dict(dtype=np.float32, separator=":", sparse=compressed, sort=sort)
    rows = [{"sky": "clear", "tags": ["wind", "rain", "wind"], "height": 5.},
            {"height": None, "sky": "fog"}, {"sky": "fog", "tags": []}, {}]
    query = [{"sky": "new", "tags": ["wind", "snow"]}, {"height": 3.}, {"tags": ["rain"]}]
    ref = DictVectorizer(**opts)
    model = rust.DictVectorizer(**opts)
    for actual, expected in [(model.fit_transform(iter(rows)), ref.fit_transform(iter(rows))),
                             (model.transform(query), ref.transform(query)),
                             (clone(model).fit(rows).transform(query), ref.transform(query))]:
        assert actual.dtype == expected.dtype
        if compressed:
            assert actual.has_canonical_format
            actual, expected = actual.toarray(), expected.toarray()
        assert_allclose(actual, expected)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    assert model.vocabulary_ == ref.vocabulary_
    with pytest.raises(TypeError):
        model.fit_transform([{"tags": ["first", 2]}])
    assert model.vocabulary_ == ref.vocabulary_


def test_dictionary_empty_features_and_wide_output():
    assert rust.DictVectorizer().fit_transform([{}, {}]).shape == (2, 0)
    with pytest.raises(ValueError, match="empty"):
        rust.DictVectorizer().fit_transform(iter([]))
    n = 32_769
    x = rust.DictVectorizer().fit_transform({f"sensor{i}": i} for i in range(n))
    assert x.shape == (n, n) and sparse.issparse(x)
    assert x.nnz == n
    assert_array_equal(x.data, np.arange(n))


@pytest.mark.parametrize("name", ["CountVectorizer", "TfidfVectorizer"])
@pytest.mark.parametrize("compressed", [False, True])
def test_vocabulary_and_held_out_documents(name, compressed):
    docs = ["Red, red blue", "a blue café", "a_b BOOK_2", "", "café · 東京"]
    test = ["BLUE red red", "green", "book_2", "", "東京"]
    model = getattr(rust, name)(sparse_output=compressed)
    ref = getattr(text, name)()
    actual = model.fit_transform(iter(docs))
    expected = ref.fit_transform(docs)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    assert model.vocabulary_ == ref.vocabulary_
    assert sparse.issparse(actual) == compressed
    if compressed:
        assert actual.has_canonical_format and actual.nnz == expected.nnz
    assert_allclose(actual.toarray() if compressed else actual, expected.toarray())
    out = model.transform(test)
    assert_allclose(out.toarray() if compressed else out, ref.transform(test).toarray())
    if name == "TfidfVectorizer":
        assert_allclose(model.idf_, ref.idf_)
    with pytest.raises(ValueError):
        model.fit(["x", "!"])
    with pytest.raises(ValueError):
        model.transform("one document")


@pytest.mark.parametrize("docs, terms, pinned", [
    (["किताब है", "किताब red", "blue"], ["blue", "red", "किताब", "है"], ["blue", "red"]),
    (["हिन्दी english"], ["english", "दी", "हिन"], ["english"]),
    (["A RED_blue x _ ab"], ["ab", "red_blue"], ["ab", "red_blue"]),
])
def test_word_boundaries_against_sklearn_pin(docs, terms, pinned):
    assert_array_equal(rust.CountVectorizer().fit(docs).get_feature_names_out(), terms)
    assert_array_equal(text.CountVectorizer().fit(docs).get_feature_names_out(), pinned)


@pytest.mark.parametrize("compressed", [False, True])
def test_indic_held_out_counts_and_tfidf(compressed):
    docs = ["किताब है", "किताब red", "blue"]
    held_out = ["किताब किताब है BLUE", "red किताब", "unseen"]
    terms = ["blue", "red", "किताब", "है"]
    counts = np.array([[1, 0, 2, 1], [0, 1, 1, 0], [0, 0, 0, 0]])
    counter = rust.CountVectorizer(sparse_output=compressed).fit(docs)
    tfidf = rust.TfidfVectorizer(sparse_output=compressed).fit(docs)
    assert_array_equal(counter.get_feature_names_out(), terms)
    assert_array_equal(tfidf.get_feature_names_out(), terms)
    actual = counter.transform(held_out)
    weighted = tfidf.transform(held_out)
    if compressed:
        assert sparse.isspmatrix_csr(actual) and sparse.isspmatrix_csr(weighted)
        actual, weighted = actual.toarray(), weighted.toarray()
    else:
        assert isinstance(actual, np.ndarray) and isinstance(weighted, np.ndarray)
    assert_array_equal(actual, counts)

    # Three documents; only किताब occurs in two. Leave the unseen row at zero.
    idf = 1 + np.log(4 / np.array([2, 2, 3, 2]))
    expected = counts * idf
    expected[:2] /= np.linalg.norm(expected[:2], axis=1, keepdims=True)
    # Allow float64 rounding in log and L2 scaling, but require exact zeros.
    assert_allclose(tfidf.idf_, idf, rtol=1e-14, atol=0)
    assert_allclose(weighted, expected, rtol=1e-14, atol=0)


def test_hashing_uses_the_same_indic_word_boundaries():
    docs = ["किताब है", "हिन्दी english"]
    records = [{"किताब": 1, "है": 1}, {"हिन": 1, "दी": 1, "english": 1}]
    expected = rust.FeatureHasher(n_features=256, sparse_output=False).transform(records)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    actual = rust.HashingVectorizer(n_features=256).transform(docs)
    assert_allclose(actual.toarray(), expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("sparse_output", [False, True])
def test_tfidf_names_keep_vocabulary_order_across_queries_and_refits(sparse_output):
    docs = ["red green red", "blue green", "blue"]
    counts = rust.CountVectorizer(sparse_output=sparse_output).fit(docs)
    names = counts.get_feature_names_out()
    model = rust.TfidfTransformer(sparse_output=sparse_output)
    with pytest.raises(NotFittedError):
        model.get_feature_names_out()
    model.fit(counts.transform(docs))
    ref = text.TfidfTransformer().fit(text.CountVectorizer().fit_transform(docs))
    query = counts.transform(["green new", "unknown"])
    for supplied in (None, names):
        result = model.get_feature_names_out(supplied)
        assert_array_equal(result, ref.get_feature_names_out(supplied), strict=True)
        assert result.shape == (model.transform(query).shape[1],)
    with pytest.raises(ValueError):
        model.get_feature_names_out(names[:-1])
    with pytest.raises(ValueError):
        model.fit([[-1.]])
    assert_array_equal(model.get_feature_names_out(names), ["blue", "green", "red"])
    assert_array_equal(model.fit([[2.]]).get_feature_names_out(), ["x0"])


def test_transformer_canonicalizes_sparse_counts_without_mutating_input():
    # Unsorted columns and duplicate entries in one document.
    counts = sparse.csr_matrix(([2., 1., 4., 1.], [2, 0, 2, 1], [0, 3, 3, 4]), shape=(3, 4))
    original = counts.data.copy()
    ref = text.TfidfTransformer().fit(counts.toarray())
    model = rust.TfidfTransformer(sparse_output=True).fit(counts)
    assert_allclose(model.idf_, ref.idf_)
    assert_array_equal(counts.data, original)
    for x in [counts, counts.tocsc(), counts.toarray()]:
        z = model.transform(x)
        assert sparse.isspmatrix_csr(z)
        assert_allclose(z.toarray(), ref.transform(counts.toarray()).toarray())
    with pytest.raises(ValueError):
        model.transform([[1, -1, 0, 0]])


@pytest.mark.parametrize("norm", [None, "l1", "l2"])
@pytest.mark.parametrize("use_idf", [False, True])
@pytest.mark.parametrize("smooth_idf", [False, True])
@pytest.mark.parametrize("sublinear_tf", [False, True])
def test_term_weighting_matches_reference_for_documents_and_sparse_counts(
        norm, use_idf, smooth_idf, sublinear_tf):
    docs = ["red red blue", "red green", "red", "green green green", ""]
    query = ["green green blue red", "", "unknown", "red red red red"]
    options = dict(norm=norm, use_idf=use_idf, smooth_idf=smooth_idf, sublinear_tf=sublinear_tf)
    expected = text.TfidfVectorizer(**options).fit(docs)
    counts = text.CountVectorizer().fit(docs)
    train, test = counts.transform(docs).tocsc(), counts.transform(query)
    for model, fit, held_out in [
        (rust.TfidfVectorizer(**options), iter(docs), query),
        (rust.TfidfTransformer(**options), train, test),
    ]:
        model = clone(model).fit(fit)
        assert hasattr(model, "idf_") == use_idf
        if use_idf:
            assert_allclose(model.idf_, expected.idf_)
        assert_allclose(model.transform(held_out), expected.transform(query).toarray(), rtol=1e-14)
        # Constructor changes apply to the next fit. Output storage can
        # change immediately without changing the fitted term weights.
        model.set_params(sparse_output=True, norm=None, sublinear_tf=not sublinear_tf,
                         use_idf=not use_idf, smooth_idf=not smooth_idf)
        saved = pickle.loads(pickle.dumps(model))
        result = saved.transform(held_out)
        assert sparse.isspmatrix_csr(result) and result.has_canonical_format
        assert_allclose(result.toarray(), expected.transform(query).toarray(), rtol=1e-14)


def test_unsmoothed_unseen_column_and_refit_without_idf():
    counts = np.array([[2., 0., 0.], [1., 2., 0.]])
    query = [[1., 0., 1.]]
    for norm in [None, "l2"]:
        model = rust.TfidfTransformer(norm=norm, smooth_idf=False)
        with np.errstate(divide="ignore"):
            ref = text.TfidfTransformer(norm=norm, smooth_idf=False).fit(counts)
        model = pickle.loads(pickle.dumps(model.fit(counts)))
        assert_array_equal(model.idf_, ref.idf_)
        assert_allclose(model.transform(counts), ref.transform(counts).toarray())
        if norm is None:
            assert_array_equal(model.transform(query), ref.transform(query).toarray())
            output = model.set_params(sparse_output=True).transform(sparse.csr_matrix(query))
            assert_array_equal(output.toarray(), ref.transform(query).toarray())
        else:
            with pytest.raises(ValueError, match="infin"):
                model.transform(query)
        model.set_params(use_idf=False, sparse_output=False).fit(counts)
        assert not hasattr(model, "idf_")
        assert_allclose(model.transform(query),
                        text.TfidfTransformer(norm=norm, use_idf=False).fit(counts).transform(query).toarray())


@pytest.mark.parametrize("norm", ["l1", "l2", None])
@pytest.mark.parametrize("use_idf", [True, False])
def test_indexed_tfidf_matches_full_stable_ranking_and_owns_its_state(norm, use_idf):
    # The first two documents become identical after summing duplicate
    # columns. The last has a negative log TF, below even untouched zeros.
    docs = sparse.csr_matrix(([2., 1., 1., 1., 3., 2., .1],
                              [2, 0, 2, 0, 2, 1, 0], [0, 3, 5, 6, 6, 7]), shape=(5, 3))
    original = [a.copy() for a in (docs.data, docs.indices, docs.indptr)]
    queries = np.array([[0., 0., 0.], [1., 0., 0.], [0., 3., 2.], [.1, 0., 0.]])
    options = dict(norm=norm, use_idf=use_idf, sublinear_tf=True)
    reference = text.TfidfTransformer(**options).fit(docs.toarray())
    product = (reference.transform(queries) @ reference.transform(docs.toarray()).T).toarray()
    order = np.argsort(-product, axis=1, kind="stable")
    model = rust.TfidfTransformer(**options)
    index = model.fit_index(docs)
    assert index.n_documents == 5
    assert_allclose(model.transform(queries), reference.transform(queries).toarray())
    for a, before in zip((docs.data, docs.indices, docs.indptr), original):
        assert_array_equal(a, before)
    docs.data[:] = 0.
    model.fit([[1., 2.]])
    for candidate in (index, pickle.loads(pickle.dumps(index))):
        for k in (1, np.int64(3), 5):
            scores, ids = candidate.top_k(sparse.csc_array(queries), k)
            assert ids.dtype == np.intp and scores.dtype == np.float64
            assert_array_equal(ids, order[:, :k])
            assert_allclose(scores, np.take_along_axis(product, ids, axis=1), atol=1e-15)
            ids[:] = 0
            scores[:] = np.nan


def test_index_uses_fitted_weights_for_a_separate_corpus_and_validates_queries():
    model = rust.TfidfTransformer(norm=None)
    with pytest.raises(NotFittedError):
        model.index([[1., 1.]])
    model.fit([[1., 0.], [1., 0.], [1., 1.]])
    docs = np.eye(2)
    handle = model.index(docs)
    scores, ids = handle.top_k([[1., 1.]], k=2)
    assert_array_equal(ids, [[1, 0]])
    assert_allclose(scores, [model.idf_[::-1] ** 2])
    for bad in (0, -1, 3, 2**100, True, 1., "2"):
        with pytest.raises(ValueError, match="k"):
            handle.top_k(docs, bad)
    for bad in ([[1.]], [[np.nan, 1.]], [[1., -1.]], np.array([[1j, 1.]])):
        with pytest.raises(ValueError):
            handle.top_k(bad, 1)
        with pytest.raises(ValueError):
            model.index(bad)
    with pytest.raises(ValueError):
        model.fit_index([[-1., 0.]])
    assert_array_equal(model.index(docs).top_k([[1., 1.]], 2)[0], scores)


def test_indexed_empty_hashed_rows_and_nonfinite_unsmoothed_terms():
    docs = sparse.csr_array((3, 100_000_000))
    cold = rust.TfidfTransformer(use_idf=False).fit_index(docs)
    queries = sparse.csr_array(([3.], ([0], [99_999_999])), shape=(1, docs.shape[1]))
    scores, ids = cold.top_k(queries, k=2)
    assert_array_equal(ids, [[0, 1]])
    assert_array_equal(scores, [[0., 0.]])
    model = rust.TfidfTransformer(norm=None, smooth_idf=False).fit([[1., 0.]])
    with pytest.raises(ValueError, match="finite"):
        model.index([[0., 1.]])
    with pytest.raises(ValueError, match="finite"):
        model.index([[1., 0.]]).top_k([[0., 1.]], k=1)


@pytest.mark.parametrize("rows", [np.asarray, sparse.csr_matrix, sparse.csc_array])
def test_bm25_index_matches_full_sort_and_preserves_query_counts(rows):
    from sklearn_rust.feature_extraction import BM25Index
    docs = np.array([[3., 1., 0.], [0., 2., 0.], [0., 2., 0.], [0., 0., 0.], [4., 3., 0.]])
    q = np.array([[1., 2., 0.], [0., 0., 1.], [0., 1., 0.], [0., 0., 0.]])
    # Independent dense formula, including the empty document in mean length.
    lengths = docs.sum(axis=1, keepdims=True)
    df = (docs > 0).sum(axis=0)
    idf = np.log1p((len(docs) - df + .5) / (df + .5))
    product = q @ (idf * 2.2 * docs / (docs + .3 + .9 * lengths / lengths.mean())).T
    corpus = rows(docs.copy())
    index = BM25Index(corpus)
    assert index.n_documents == len(docs)
    if sparse.issparse(corpus):
        corpus.data.fill(0)
    else:
        corpus.fill(0)
    for saved in (index, pickle.loads(pickle.dumps(index))):
        for k in (1, 2, len(docs)):
            scores, ids = saved.top_k(rows(q), k)
            assert_array_equal(ids, np.argsort(-product, axis=1, kind="stable")[:, :k])
            assert_allclose(scores, np.take_along_axis(product, ids, axis=1), rtol=2e-15)


def test_bm25_sparse_zeros_invalid_counts_and_empty_documents():
    from sklearn_rust.feature_extraction import BM25Index
    width = 100_000_000
    docs = sparse.csr_array(([0., 1., 1., 2.], ([0, 1, 1, 2], [4, 4, 4, 4])), shape=(3, width))
    q = sparse.csr_array(([1.], ([0], [4])), shape=(1, width))
    index = BM25Index(docs)
    assert len(pickle.dumps(index)) < 1024
    scores, ids = index.top_k(q, 3)
    assert_array_equal(ids, [[1, 2, 0]])
    assert_allclose(scores, [[np.log(4 / 2.5) * 4.4 / 3.65] * 2 + [0.]])
    empty = BM25Index(sparse.csr_array((3, width)))
    scores, ids = empty.top_k(q, 2)
    assert_array_equal(scores, [[0., 0.]])
    assert_array_equal(ids, [[0, 1]])
    for bad in ([[1., -1.]], [[1., np.nan]], [[1., np.inf]], [[1e308, 1e308]]):
        with pytest.raises(ValueError):
            BM25Index(bad)
    for bad in ([[1.]], [[1., -1.]], [[np.inf, 1.]]):
        with pytest.raises(ValueError):
            BM25Index([[1., 2.]]).top_k(bad, 1)


def test_ranker_switches_between_common_and_rare_terms_without_carrying_scores():
    docs = np.zeros((67, 4))
    docs[:, 0] = 1.
    docs[-1, 0] = 5.
    docs[::4, 1] = 3.
    docs[9, 2] = 2.
    queries = np.eye(4)[[0, 1, 2, 3, 2, 0, 3]]
    model = rust.TfidfTransformer(norm=None, use_idf=False)
    index = model.fit_index(docs)
    full = queries @ docs.T
    for k in (1, 10, 33, 34, len(docs)):
        scores, ids = index.top_k(queries, k)
        expected = np.argsort(-full, axis=1, kind="stable")[:, :k]
        assert_array_equal(ids, expected)
        assert_array_equal(scores, np.take_along_axis(full, expected, axis=1))
    # A losing block may contain a nonfinite product, even after k
    # earlier documents have filled the list. It must still be rejected.
    docs[-1, 0] = np.finfo(float).max
    with pytest.raises(ValueError, match="overflow"):
        model.index(docs).top_k([[2., 0., 0., 0.]], 1)


def test_tfidf_failed_refit_keeps_weights_and_disabled_idf_uses_only_stored_columns():
    model = rust.TfidfVectorizer(norm="l1").fit(["red green", "red blue"])
    before = model.transform(["blue red"])
    for bad in [dict(norm="max"), dict(norm="l2", use_idf="false")]:
        with pytest.raises(ValueError):
            model.set_params(**bad).fit(["other words"])
        assert_array_equal(model.transform(["blue red"]), before)
    width = 100_000_000
    x = sparse.csr_matrix(([2., 1.], [width - 2, width - 1], [0, 2]), shape=(1, width))
    model = rust.TfidfTransformer(norm="l1", use_idf=False, sparse_output=True).fit(x)
    payload = pickle.dumps(model)
    assert len(payload) < 1024
    model = pickle.loads(payload)
    assert_allclose(model.transform(x).data, [2 / 3, 1 / 3])
    with pytest.raises(ValueError):
        model.transform([[1., 2.]])


def test_sparse_text_stays_proportional_to_stored_terms():
    # Dense output would need 1.15 GB. No toarray in the sparse path.
    n = 12_000
    x = rust.CountVectorizer(sparse_output=True).fit_transform(f"token{i}" for i in range(n))
    z = rust.TfidfTransformer(sparse_output=True).fit_transform(x)
    assert z.shape == (n, n) and z.nnz == n
    assert_allclose(z.data, np.ones(n))


@pytest.mark.parametrize("name", ["BernoulliNB", "MultinomialNB", "ComplementNB", "CategoricalNB"])
def test_fixed_priors_follow_class_order_and_change_only_on_update(name, restore):
    # The middle class is declared but absent. A zero prior is different
    # from not having seen any rows for a class with a positive prior.
    x = np.array([[0, 1], [1, 0], [1, 1]])
    q = np.array([[0, 0], [1, 0], [0, 1]])
    train = x if name == "CategoricalNB" else sparse.csc_array(x)
    query = q if name == "CategoricalNB" else sparse.csr_matrix(q)
    weights = np.array([1., -1., 3., -1., 0.])[::2]
    ours = getattr(rust, name)(fit_prior=False, class_prior=weights)
    ref = getattr(naive_bayes, name)(fit_prior=False, class_prior=weights.copy())
    assert_array_equal(clone(ours).class_prior, weights)
    with np.errstate(divide="ignore"):
        for model in (ours, ref):
            model.partial_fit(train, [41, 7, 7], classes=[41, 7, 12])
        assert_allclose(ours.class_log_prior_, np.log([1., 3., 0.]))
    expected = ref.predict_log_proba(q)
    assert_allclose(ours.predict_log_proba(query), expected, atol=1e-13)
    if name == "ComplementNB":
        assert_allclose(ours.predict_proba(query)[0], [1/3, 1/3, 1/3])
    else:
        assert_array_equal(ours.predict_proba(query)[:, 2], 0.)
    weights[:] = [2., 1., 5.]
    resumed = restore(ours)
    assert_allclose(resumed.predict_log_proba(query), expected, atol=1e-13)
    for prior in (weights, None):
        for model in (resumed, ref):
            model.set_params(class_prior=prior).partial_fit(x, [7, 12, 7])
        assert_allclose(resumed.class_log_prior_, ref.class_log_prior_)
        assert_allclose(resumed.predict_proba(query), ref.predict_proba(q), atol=1e-13)
        assert_array_equal(resumed.predict(query), ref.predict(q))
    assert_array_equal(ours.class_count_, [2., 0., 1.])


def test_repeated_word_eventually_overcomes_a_fixed_prior():
    queries = sparse.csr_array([[k, 0] for k in range(16)])
    for nb in (rust.MultinomialNB, naive_bayes.MultinomialNB):
        with np.errstate(divide="ignore"):
            model = nb(class_prior=[1., 3., 0.]).partial_fit(
                [[0, 1], [1, 0], [1, 1]], [41, 7, 7], classes=[41, 7, 12])
        assert_array_equal(model.predict(queries), [12] * 7 + [7] * 9)
        assert_allclose(model.predict_proba(queries)[1], [2/7, 5/7, 0.])


@pytest.mark.parametrize("name", ["BernoulliNB", "MultinomialNB", "ComplementNB", "CategoricalNB"])
def test_invalid_priors_leave_fitted_counts_and_predictions_usable(name):
    x, y = [[0, 1], [1, 0]], [7, 41]
    fit = getattr(rust, name)(class_prior=[.8, .2]).fit(x, y)
    before = fit.predict_proba(x)
    for prior in ([1.], [[.5], [.5]], [0., 0.], [-.1, 1.1], [np.inf, 1.], [1., np.nan]):
        fit.set_params(class_prior=prior)
        for op in (fit.fit, fit.partial_fit):
            with pytest.raises(ValueError, match="prior"):
                op(x, y)
            assert_array_equal(fit.class_count_, [1., 1.])
            assert_array_equal(fit.predict_proba(x), before)
    fit.set_params(class_prior=None).partial_fit([[0, 0]], [41])
    assert_allclose(fit.class_log_prior_, np.log([1/3, 2/3]))


@pytest.mark.parametrize("name,params", [
    ("BernoulliNB", {"binarize": 3.5, "fit_prior": False}),
    ("MultinomialNB", {"fit_prior": True}),
    ("ComplementNB", {"norm": False}),
    ("ComplementNB", {"norm": True}),
])
def test_mixed_sparse_batches_on_held_out_digits(name, params):
    x, digits = load_digits(return_X_y=True)
    y = digits * 100 - 41
    train, query = x[:1400], x[1400:]
    labels = y[:1400]
    model = getattr(rust, name)(alpha=0.25, **params)
    ref = getattr(naive_bayes, name)(alpha=0.25, **params).fit(train, labels)
    assert clone(model).get_params() == model.get_params()
    model.partial_fit(sparse.csr_array(train[:5]), labels[:5], classes=np.unique(labels))
    model.partial_fit(train[5:], labels[5:])
    for attr in ["classes_", "class_count_", "feature_count_", "feature_log_prob_", "class_log_prior_"]:
        assert_allclose(getattr(model, attr), getattr(ref, attr), atol=1e-12)
    assert_array_equal(model.predict(query), ref.predict(query))
    assert_allclose(model.predict_log_proba(sparse.csc_matrix(query)), ref.predict_log_proba(query), atol=1e-10)
    assert_allclose(model.predict_proba(query), ref.predict_proba(query), atol=1e-10)


def test_train_only_text_pipeline_and_invalid_updates():
    docs = ["garden rose", "rose soil", "goal goal ball", "score goal"]
    labels = ["plant", "plant", "sport", "sport"]
    test = ["rose bloom", "goal ball", "unseen", "score " * 5000]
    words = rust.TfidfVectorizer(sparse_output=True).fit(docs)
    model = rust.MultinomialNB().fit(words.transform(docs), labels)
    ref_words = text.TfidfVectorizer().fit(docs)
    ref = naive_bayes.MultinomialNB().fit(ref_words.transform(docs), labels)
    query = words.transform(test)
    assert_allclose(model.predict_proba(query), ref.predict_proba(ref_words.transform(test)))
    assert_array_equal(model.predict(query)[:2], labels[::2])
    before = model.feature_count_
    with pytest.raises(ValueError):
        model.partial_fit(-query, labels)
    with pytest.raises(ValueError):
        model.partial_fit(query, ["new"] * 4)
    assert_array_equal(model.feature_count_, before)
    with pytest.raises(ValueError):
        rust.BernoulliNB(binarize=None).fit(query, labels)
    with pytest.raises(ValueError):
        rust.MultinomialNB(alpha=-1).fit(query, labels)


def test_log_probabilities_survive_probability_underflow():
    x = [[1., 100.], [100., 1.]]
    query = [[1e6, 0.]]
    model = rust.MultinomialNB().fit(x, ["a", "b"])
    logp = model.predict_log_proba(query)
    assert np.isfinite(logp).all() and logp[0, 0] < -1e6
    assert_array_equal(model.predict_proba(query), [[0., 1.]])


@pytest.mark.parametrize("name", ["BernoulliNB", "MultinomialNB", "ComplementNB", "CategoricalNB"])
def test_first_declaration_distinguishes_unsorted_and_duplicate_classes(name):
    x, y = [[1, 0], [0, 1]], [41, 7]
    for lib in (rust, naive_bayes):
        with pytest.raises(ValueError):
            getattr(lib, name)().partial_fit(x, y, classes=[41, 7, 12, 7])
        model = getattr(lib, name)().partial_fit(x, y, classes=[41, 7, 12])
        assert_array_equal(model.classes_, [7, 12, 41])
        assert_array_equal(model.class_count_, [1., 0., 1.])
        model.partial_fit(x, [12, 12], classes=[7, 12, 41])
        assert_array_equal(model.class_count_, [1., 2., 1.])


@pytest.mark.parametrize("name,change", [
    ("MultinomialNB", dict(alpha=.21, fit_prior=False)),
    ("BernoulliNB", dict(alpha=.43, fit_prior=False, binarize=2.)),
    ("ComplementNB", dict(alpha=.32, norm=True)),
    ("CategoricalNB", dict(alpha=.24, fit_prior=False, min_categories=[9, 7])),
])
def test_reconfigure_likelihood_keeps_counts(name, change):
    first = np.array([[0, 3], [7, 1], [2, 1], [1, 3]])
    second = np.array([[1, 1], [2, 1], [0, 4]])
    query = np.array([[7, 3], [1, 0], [0, 4], [1, 2]])
    model, ref = getattr(rust, name)(), getattr(naive_bayes, name)()
    for est in (ref, model):
        est.partial_fit(first, [1, 0, 1, 1], classes=[0, 1])
        est.set_params(**change).partial_fit(
            second if name == "CategoricalNB" else sparse.csr_array(second), [0, 0, 1])
    assert_array_equal(model.class_count_, ref.class_count_)
    assert_allclose(model.class_log_prior_, ref.class_log_prior_)
    if name == "CategoricalNB":
        assert_array_equal(model.n_categories_, ref.n_categories_)
    else:
        assert_array_equal(model.feature_count_, ref.feature_count_)
        assert_allclose(model.feature_log_prob_, ref.feature_log_prob_)
    assert_allclose(model.predict_proba(query), ref.predict_proba(query), atol=1e-12)
    with pytest.raises(ValueError):
        model.set_params(alpha=-1.).partial_fit(second, [0, 0, 1])
    assert_array_equal(model.class_count_, ref.class_count_)
    assert_allclose(model.predict_proba(query), ref.predict_proba(query), atol=1e-12)


def test_reconfigure_categories_reports_batch_width_but_keeps_old_codes():
    model, ref = rust.CategoricalNB(), naive_bayes.CategoricalNB()
    for est in (ref, model):
        est.partial_fit([[7], [2]], [0, 1], classes=[0, 1])
        est.set_params(min_categories=4).partial_fit([[0], [1]], [1, 1])
    assert_array_equal(model.n_categories_, ref.n_categories_)
    assert_allclose(model.predict_proba([[7], [3]]), ref.predict_proba([[7], [3]]))


@pytest.mark.parametrize("prior", [False, True])
def test_categorical_minimum_sizes_and_new_categories(prior):
    x = np.array([[0, 0], [0, 3], [2, 2], [1, 2], [1, 2]])
    y = np.array(["sun", "sun", "rain", "rain", "snow"])
    query = [[4, 2], [3, 0], [0, 0], [2, 3]]
    params = dict(alpha=0.7, fit_prior=prior, min_categories=[5, 2])
    ref = naive_bayes.CategoricalNB(**params).fit(x, y)
    model = rust.CategoricalNB(**params).partial_fit(x[:1], y[:1], classes=np.unique(y))
    model.partial_fit(x[1:], y[1:])
    assert_array_equal(model.n_categories_, ref.n_categories_)
    assert_allclose(model.predict_log_proba(query), ref.predict_log_proba(query))
    assert_array_equal(model.predict(query), ref.predict(query))
    with pytest.raises(ValueError):
        model.predict([[5, 0]])
    for invalid in [[[-1, 0]], [[0.5, 1]], [[0, np.nan]]]:
        with pytest.raises(ValueError):
            model.partial_fit(invalid, ["sun"])
    assert_allclose(model.predict_proba(query), ref.predict_proba(query))
