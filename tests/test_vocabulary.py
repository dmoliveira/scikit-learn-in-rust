"""Training columns are frozen before the query stream starts."""
import io
import pickle
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone
from sklearn.feature_extraction import text

import sklearn_rust as rust


def _check_matrix(actual, expected, compressed):
    assert sparse.isspmatrix_csr(actual) == compressed
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    if compressed:
        assert actual.has_canonical_format
        expected.sort_indices()
        assert_array_equal(actual.indptr, expected.indptr)
        assert_array_equal(actual.indices, expected.indices)
        actual, expected = actual.data, expected.data
    else:
        expected = expected.toarray()
    if actual.dtype == np.float64:
        assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    else:
        assert_array_equal(actual, expected)


@pytest.mark.parametrize("name", ["CountVectorizer", "TfidfVectorizer"])
@pytest.mark.parametrize("binary", [False, True])
def test_one_read_per_file_and_binary_before_budget(name, binary):
    class Once(io.BytesIO):
        def read(self):
            assert self.tell() == 0
            return super().read()

    docs = [b"red red RED", b"blue", b"blue"]
    model = getattr(rust, name)(input="file", max_features=1, binary=binary)
    out = model.fit_transform(Once(doc) for doc in docs)
    expected = getattr(text, name)(max_features=1, binary=binary).fit_transform(docs)
    _check_matrix(out, expected, False)
    assert model.vocabulary_ == {("blue" if binary else "red"): 0}
    assert not model.fixed_vocabulary_
    assert clone(model).get_params() == model.get_params()


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int32, np.int64, bool, np.float32, np.float64])
@pytest.mark.parametrize("binary", [False, True])
def test_cutoff_uses_numpy_ties_and_sums_each_stored_count_at_its_dtype(dtype, binary):
    # One long document can wrap a narrow counter. Binary document counts
    # instead sum hundreds of individual ones in a wider accumulator.
    tied = " ".join(f"t{i:03}" for i in range(90, 0, -1))
    docs = ["heavy " * 256 + "rare"] + ["usual " + tied] * 130 + ["usual"] * 130 + [""]
    opts = dict(dtype=dtype, binary=binary, min_df=1, max_features=19)
    ref = text.CountVectorizer(**opts)
    model = rust.CountVectorizer(sparse_output=True, **opts)
    expected = ref.fit_transform(docs)
    for fit_only in [True, False]:
        if fit_only:
            actual = model.fit(iter(docs)).transform(iter(docs))
        else:
            actual = model.fit_transform(iter(docs))
        assert model.vocabulary_ == ref.vocabulary_
        _check_matrix(actual, expected, True)


@pytest.mark.parametrize("norm", ["l1", "l2", None])
@pytest.mark.parametrize("compressed", [True, False])
def test_single_precision_idf_transfer_and_pending_options(norm, compressed, restore):
    train = ["ash zinc", "", "zinc " * 4097 + "ash", "new", "new ash"]
    query = ["ash ash zinc unknown new", "unknown", "", "new " * 4097 + "ash"]
    opts = dict(norm=norm, dtype=np.float32, sublinear_tf=True, min_df=.4, max_df=.6)
    reference = text.TfidfVectorizer(**opts)
    model = rust.TfidfVectorizer(**opts, sparse_output=compressed)
    _check_matrix(model.fit_transform(iter(train)), reference.fit_transform(train), compressed)
    assert_array_equal(model.idf_, reference.idf_, strict=True)
    fixed = clone(model).set_params(vocabulary=model.vocabulary_)
    fixed.idf_ = model.idf_
    saved = restore(fixed.set_params(sublinear_tf=False, use_idf=False))
    assert saved._tfidf.sublinear_tf and saved._tfidf.use_idf
    _check_matrix(saved.transform(iter(query)), reference.transform(query), compressed)


@pytest.mark.parametrize("name", ["CountVectorizer", "TfidfVectorizer"])
@pytest.mark.parametrize("compressed", [True, False])
def test_opening_a_document_stream_cannot_change_its_counts_or_layout(name, compressed):
    model = getattr(rust, name)(sparse_output=compressed)
    if name == "TfidfVectorizer":
        model.set_params(norm=None, use_idf=False)
    model.fit(["blue red"])

    class Documents:
        def __iter__(self):
            model.set_params(binary=True, sparse_output=not compressed)
            return iter(["red red"])

    out = model.transform(Documents())
    assert sparse.isspmatrix_csr(out) == compressed
    assert_array_equal(out.toarray() if compressed else out, [[0, 2]])
    later = model.transform(["red red"])
    assert sparse.isspmatrix_csr(later) != compressed
    assert_array_equal(later if compressed else later.toarray(), [[0, 1]])


@pytest.mark.parametrize("compressed", [True, False])
def test_float32_fit_transform_keeps_the_requested_layout(compressed):
    model = rust.TfidfVectorizer(dtype=np.float32, norm=None, sparse_output=compressed)

    def train():
        yield "red blue"
        model.set_params(sparse_output=not compressed)
        yield "red blue"

    out = model.fit_transform(train())
    assert sparse.isspmatrix_csr(out) == compressed
    assert_array_equal(out.toarray() if compressed else out, np.ones((2, 2), dtype=np.float32))


@pytest.mark.parametrize("refit", [True, False])
def test_float32_stream_uses_the_weights_of_its_own_columns(refit, restore):
    model = rust.TfidfVectorizer(dtype=np.float32, norm=None).fit(["red blue"])
    saved = restore(model)

    def query():
        yield "red red"
        if refit:
            saved.fit(["green"])
        else:
            saved.idf_[:] = [8, 9]
        yield "blue"

    assert_array_equal(saved.transform(query()), np.array([[0, 2], [1, 0]], np.float32), strict=True)
    if refit:
        assert_array_equal(saved.get_feature_names_out(), ["green"])
    else:
        saved.idf_ = [2, 3]
        assert_array_equal(saved.transform(["blue red"]), [[2, 3]])


def test_invalid_term_columns_do_not_partially_weight_float32_counts():
    model = rust.TfidfVectorizer(dtype=np.float32).fit(["red", "blue"])
    counts = np.array([1, 2], dtype=np.float32)
    for columns in [[0], [0, 2]]:
        with pytest.raises(ValueError, match="term columns"):
            model._model.apply_idf_float32(counts, np.asarray(columns, dtype=np.uintp))
        assert_array_equal(counts, [1, 2])


def test_finish_each_callback_iterator_before_the_next_document():
    row = []
    calls = []

    def documents():
        for value in [["", "aa", ""], [], ["zz", "aa"]]:
            row[:] = value
            yield row

    def tokens(doc):
        calls.append(list(doc))
        return iter(doc)

    model = rust.CountVectorizer(analyzer=tokens)
    assert_array_equal(model.fit_transform(documents()), [[2, 1, 0], [0, 0, 0], [0, 1, 1]])
    assert calls == [["", "aa", ""], [], ["zz", "aa"]]
    assert_array_equal(model.transform(documents()), [[2, 1, 0], [0, 0, 0], [0, 1, 1]])
    saved = pickle.loads(pickle.dumps(model._model))
    assert saved.terms() == ["", "aa", "zz"]


@pytest.mark.parametrize("compressed", [True, False])
def test_declared_positions_before_fit_zero_rows_and_sparse_inverse(restore, compressed):
    names = {"ash": 2, "zinc": 0, "missing": 1}
    opts = dict(vocabulary=names, min_df=100, max_df=.1, max_features=1)
    model = rust.CountVectorizer(**opts, sparse_output=compressed)
    expected = text.CountVectorizer(**opts)
    _check_matrix(model.transform(iter([])), expected.transform([]), compressed)
    _check_matrix(model.fit_transform(iter([])), expected.fit_transform([]), compressed)
    saved = restore(model)
    names["ash"] = 0
    assert saved.fixed_vocabulary_
    assert_array_equal(saved.get_feature_names_out(), ["zinc", "missing", "ash"])
    query = ["ash zinc zinc", "unknown"]
    assert_array_equal(saved.transform(query).toarray() if compressed else saved.transform(query),
                       [[2, 0, 1], [0, 0, 0]])
    csr = sparse.csr_matrix(([1., -1., 0., 2.], [2, 2, 1, 0], [0, 4, 4]), shape=(2, 3))
    assert [row.tolist() for row in saved.inverse_transform(csr)] == [["zinc"], []]
    assert csr.nnz == 4


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_unsmoothed_unseen_terms_and_failed_refits_keep_the_previous_weighting(restore, dtype):
    model = rust.TfidfVectorizer(vocabulary=["zz", "aa"], smooth_idf=False,
                                 norm=None, dtype=dtype, sparse_output=True)
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        out = model.fit_transform(["aa", "aa aa"])
    assert_array_equal(out.data, [1, 2])
    saved = restore(model)
    saved.set_params(norm="l2")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning):
            saved.fit(["zz"])
    assert_array_equal(saved.idf_, [np.inf, 1.])
    assert_array_equal(saved.transform(["zz aa"]).data, [np.inf, 1.])
    with pytest.raises(ValueError):
        saved.idf_ = [1., np.nan]
    with pytest.raises(ValueError):
        saved.fit_transform(iter([]))
    assert_array_equal(saved.transform(["aa aa"]).data, [2.])
    with pytest.warns(RuntimeWarning):
        saved.fit(["aa"])
    with pytest.raises(ValueError, match="infinite"):
        saved.transform(["zz"])


def test_invalid_declarations_and_corrupt_column_records_are_rejected_before_replacement():
    words = rust.TfidfVectorizer(vocabulary=["sky", "air"]).fit(["sky air"])
    restore, (version, native, payload) = words._model.__reduce__()
    with pytest.raises(ValueError):
        restore(version, native, payload.replace(b"sky", b"air"))
    for invalid in [[], ["air", "air"], {"air": 2}, {"sky": 0, "air": 0}]:
        docs = iter(["still available"])
        with pytest.raises(ValueError):
            words.set_params(vocabulary=invalid).fit(docs)
        assert next(docs) == "still available"
        assert_array_equal(words.get_feature_names_out(), ["sky", "air"])
        assert_array_equal(words.transform(["air"]), [[0., 1.]])


def test_built_analyzer_and_tokenizer_are_independent_picklable_callables():
    words = rust.CountVectorizer(ngram_range=(1, 2), stop_words=["of"])
    analyze, tokenize = pickle.loads(pickle.dumps((words.build_analyzer(), words.build_tokenizer())))
    assert analyze("Cup OF tea") == ["cup", "tea", "cup tea"]
    assert tokenize("Cup OF tea") == ["Cup", "OF", "tea"]
