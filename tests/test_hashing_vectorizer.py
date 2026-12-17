"""Count occupied columns, not just numerically nonzero values."""
import io
import pickle
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, HashingVectorizer as Reference
from sklearn.utils import get_tags

from sklearn_rust import HashingVectorizer


def compare(documents, **opts):
    model = HashingVectorizer(**opts)
    ref = Reference(**opts)
    assert get_tags(model).input_tags == get_tags(ref).input_tags
    assert not get_tags(model).requires_fit
    assert model.build_analyzer()(documents[0]) == ref.build_analyzer()(documents[0])
    expected = ref.transform(iter(documents))
    actual = clone(model).fit_transform(iter(documents))
    assert actual.shape == expected.shape
    assert actual.format == "csr" and actual.has_canonical_format
    for key in ("indptr", "indices"):
        assert_array_equal(getattr(actual, key), getattr(expected, key), strict=True)
    dense = model.set_params(sparse_output=False).transform(iter(documents))
    assert dense.dtype == actual.dtype == expected.dtype
    tol = 1e-15 if actual.dtype == np.float64 else 0
    assert_allclose(actual.data, expected.data, atol=0, rtol=tol)
    assert_allclose(dense, expected.toarray(), atol=0, rtol=tol)


@pytest.mark.parametrize("analyzer,windows", [
    ("word", (1, 3)), ("char", (1, 2)), ("char_wb", (3, 5)),
])
@pytest.mark.parametrize("norm", [None, "l1", "l2"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_unicode_boundaries_and_repeated_whitespace(analyzer, windows, norm, dtype):
    compare(["ÉCOLE café 猫 東京\t★  xyz\n blue", "", "\t\t", "猫", "Cat DOG dog"],
            n_features=17, analyzer=analyzer, ngram_range=windows, norm=norm, dtype=dtype)


@pytest.mark.parametrize("dtype", [np.int8, np.float32, np.float64])
@pytest.mark.parametrize("binary", [False, True])
def test_cancelled_and_empty_are_different_even_when_dense_counts_match(dtype, binary):
    compare(["cat dog", "a", "", "cat cat", "dog " * 130], n_features=1,
            norm=None, dtype=dtype, binary=binary)


def test_float32_counts_square_before_the_double_precision_sum():
    # 4097² = 16,785,409, between two representable float32 values.
    compare(["cat " * 4097 + "dog " * n for n in (1, 2, 3, 4, 7, 23)] + [""],
             n_features=10, dtype=np.float32, norm="l2")


@pytest.mark.parametrize("sparse", [True, False])
def test_custom_analyzer_cannot_switch_normalization_or_storage_mid_batch(sparse):
    def analyze(doc):
        model.set_params(sparse_output=not sparse, norm=None)
        return doc.split()

    docs = ["cat dog dog", "", "cat cat"]
    model = HashingVectorizer(analyzer=analyze, n_features=10, dtype=np.float32,
                              sparse_output=sparse)
    expected = Reference(n_features=10, dtype=np.float32).transform(docs)
    actual = model.transform(iter(docs))
    assert_array_equal(actual.toarray() if sparse else actual, expected.toarray(), strict=True)
    later = model.transform(docs)
    assert_array_equal(later if sparse else later.toarray(),
                       Reference(n_features=10, norm=None).transform(docs).toarray())


@pytest.mark.parametrize("analyzer", ["word", str.split])
def test_generator_cannot_change_decoding_between_rows(analyzer):
    model = HashingVectorizer(n_features=17, analyzer=analyzer)

    def docs():
        yield b"caf\xc3\xa9"
        model.set_params(encoding="ascii")
        yield b"caf\xc3\xa9"

    counts = model.transform(docs())
    assert_array_equal(counts.indptr, [0, 1, 2])
    assert counts.indices[0] == counts.indices[1]
    with pytest.raises(UnicodeDecodeError):
        model.transform([b"caf\xc3\xa9"])


def test_stop_word_callback_cannot_change_window_and_count_options():
    def prepare(text):
        model.set_params(binary=True, ngram_range=(2, 2), alternate_sign=False)
        return text

    model = HashingVectorizer(n_features=1, norm=None, preprocessor=prepare, stop_words=["and"])
    actual = model.transform(["cat and dog", "dog and dog"])
    assert_array_equal(actual.indptr, [0, 1, 2])
    assert_array_equal(actual.data, [0., -2.])
    assert_array_equal(model.transform(["cat and dog", "dog and dog"]).data, [1., 1.])


def test_overridden_decoder_still_receives_each_original_document():
    class ByKey(HashingVectorizer):
        def decode(self, row):
            return row["text"]

    actual = ByKey(n_features=1, norm=None).transform([{"text": "dog dog"}, {"text": ""}])
    assert_array_equal(actual.indptr, [0, 1, 1])
    assert_array_equal(actual.data, [-2.])


def test_overridden_analyzer_receives_the_original_document():
    class ByKey(HashingVectorizer):
        def build_analyzer(self):
            return lambda row: row["names"]

    actual = ByKey(n_features=10).transform([{"names": ["CAT", "dog"]}])
    expected = Reference(n_features=10, lowercase=False).transform(["CAT dog"])
    assert_array_equal(actual.toarray(), expected.toarray())


def test_stop_words_are_removed_before_forming_phrases():
    assert HashingVectorizer(stop_words="english").get_stop_words() == ENGLISH_STOP_WORDS
    compare(["DOG and the cat", "one and two", "red RED blue"], n_features=13,
            stop_words="english", ngram_range=(1, 2), alternate_sign=False)
    compare(["Un café à Noël", "cafe noir", "Øresund 東京"], n_features=31,
            stop_words=["cafe"], strip_accents="unicode", ngram_range=(1, 2))
    compare(["We met at Door42 and dock7", "Room42", "no digits"], n_features=9,
            token_pattern=r"\w+?(\d+)", lowercase=False)
    with pytest.raises(ValueError, match="capturing group"):
        HashingVectorizer(token_pattern=r"(\w)(\w)").transform(["cat"])


def test_file_and_callable_inputs_are_consumed_before_the_next_read(tmp_path):
    model = HashingVectorizer(n_features=13, input="file", encoding="latin-1")
    stream = io.BytesIO()

    def records():
        for word in ["café", "chat", ""]:
            stream.seek(0)
            stream.truncate()
            stream.write(word.encode("latin-1"))
            stream.seek(0)
            yield stream
            assert stream.tell() == len(word)

    x = model.fit_transform(records())
    assert not stream.closed
    expected = Reference(n_features=13).transform(["café", "chat", ""])
    assert_array_equal(x.toarray(), expected.toarray())
    file = tmp_path / "input.txt"
    file.write_bytes(b"caf\xff\xe9")
    read = model.set_params(input="filename", encoding="utf-8")
    with pytest.raises(UnicodeDecodeError):
        read.transform([file])
    assert read.set_params(decode_error="ignore").build_analyzer()(file) == ["caf"]

    def rows():
        row = {}
        for name in ("red", "blue"):
            row["name"] = name
            yield row

    model.set_params(input="content", analyzer=lambda row: iter([row["name"]]))
    assert_array_equal(model.transform(rows()).toarray(),
                       Reference(n_features=13).transform(["red", "blue"]).toarray())


def test_tokenizer_and_preprocessor_override_only_their_own_stages():
    model = HashingVectorizer(preprocessor=lambda row: row["name"].upper(),
                              tokenizer=str.split, token_pattern=None, stop_words=["AND"],
                              ngram_range=(2, 2), n_features=13, norm=None)
    assert model.build_analyzer()({"name": "cat and dog"}) == ["CAT DOG"]
    expected = Reference(n_features=13, lowercase=False, ngram_range=(2, 2), norm=None)
    assert_array_equal(model.transform([{"name": "cat and dog"}]).toarray(),
                       expected.transform(["CAT DOG"]).toarray())
    model.set_params(token_pattern=r"\w+")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="token_pattern"):
            model.fit([])


def test_pre_options_pickle_and_partial_fit_do_not_need_training_documents():
    def unread():
        raise AssertionError("consumed the training stream")
        yield

    old = HashingVectorizer(n_features=13)
    for key in set(old.get_params()) - {"n_features", "sparse_output"}:
        delattr(old, key)
    restored = pickle.loads(pickle.dumps(old))
    assert restored.get_params() == HashingVectorizer(n_features=13).get_params()
    assert restored.fit(unread()).partial_fit(unread()) is restored
    with pytest.raises(ValueError, match="empty sequence"):
        restored.transform(iter(()))
    assert_array_equal(restored.transform(["cat dog"]).toarray(),
                       Reference(n_features=13).transform(["cat dog"]).toarray())
    for key, value in [("ngram_range", (0, 2)), ("norm", "max"), ("n_features", 0),
                       ("binary", "no"), ("analyzer", "letter"), ("decode_error", "omit")]:
        with pytest.raises(ValueError):
            HashingVectorizer(**{key: value}).transform(unread())
