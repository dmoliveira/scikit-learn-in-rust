"""Python input protocols and callbacks around the native text windows."""
import re
import unicodedata
import warnings
from functools import partial

import numpy as np

from . import _native
from ._base import _integer


WORD_PATTERN = r"(?u)\b\w\w+\b"


def _decode(source, encoding, errors, doc):
    if source == "filename":
        with open(doc, "rb") as f:
            doc = f.read()
    elif source == "file":
        doc = doc.read()
    if isinstance(doc, bytes):
        return doc.decode(encoding, errors)
    if doc is np.nan:
        raise ValueError("np.nan is an invalid document, expected byte or unicode string.")
    return doc


def _prepare(lowercase, accents, text):
    if lowercase:
        text = text.lower()
    if accents is None:
        return text
    if callable(accents):
        return accents(text)
    text = unicodedata.normalize("NFKD", text)
    if accents == "ascii":
        return text.encode("ascii", "ignore").decode("ascii")
    return "".join(c for c in text if not unicodedata.combining(c))


def _compose(first, second, value):
    return second(first(value))


def _custom_words(tokenize, stop, bounds, text):
    words = [word for word in tokenize(text) if not stop or word not in stop]
    low, high = bounds
    if (low, high) == (1, 1):
        return words
    return [" ".join(words[i:i+n]) for n in range(low, min(len(words), high) + 1)
            for i in range(len(words) - n + 1)]


class _DocumentAnalysis:
    # Vocabulary streams honor changes to the input mode made by a row's
    # decoder. Stateless hashing binds one decoding policy per transform.
    _freeze_decoder = False
    # An older wrapper only had n_features and sparse_output.
    input = "content"
    encoding = "utf-8"
    decode_error = "strict"
    strip_accents = preprocessor = tokenizer = stop_words = None
    lowercase = True
    token_pattern = WORD_PATTERN
    ngram_range = (1, 1)
    analyzer = "word"

    def decode(self, doc):
        return _decode(self.input, self.encoding, self.decode_error, doc)

    def get_stop_words(self):
        if self.stop_words is None:
            return None
        if isinstance(self.stop_words, list):
            return frozenset(self.stop_words)
        if isinstance(self.stop_words, str) and self.stop_words == "english":
            from ._stop_words import ENGLISH
            return ENGLISH
        raise ValueError("stop_words must be 'english', a list or None")

    def build_preprocessor(self):
        if self.preprocessor is not None:
            return self.preprocessor
        if not callable(self.strip_accents) and self.strip_accents not in (None, "ascii", "unicode"):
            raise ValueError("strip_accents must be 'ascii', 'unicode', callable or None")
        return partial(_prepare, self.lowercase, self.strip_accents)

    def build_tokenizer(self):
        if self.tokenizer is not None:
            return self.tokenizer
        if self.token_pattern == WORD_PATTERN:
            # Same Unicode boundaries as the fitted Rust word vectorizers.
            return _native.TextWindows("word", False, (1, 1), set())
        pattern = re.compile(self.token_pattern)
        if pattern.groups > 1:
            raise ValueError("More than 1 capturing group in token pattern. Only a single "
                             "group should be captured.")
        return pattern.findall

    def _check_stop_words_consistency(self, stop, prepare, tokenize):
        if getattr(self, "_stop_words_id", None) == id(self.stop_words):
            return None
        try:
            extra = {word for entry in stop or () for word in tokenize(prepare(entry))
                     if word not in stop}
        except Exception:
            # A custom preprocessor may expect a record, not a word.
            self._stop_words_id = id(self.stop_words)
            return "error"
        if extra:
            warnings.warn("Your stop_words may be inconsistent with your preprocessing. "
                          f"Tokenizing the stop words generated tokens {sorted(extra)} not in stop_words.",
                          stacklevel=3)
        self._stop_words_id = id(self.stop_words)
        return not extra

    def _analysis(self):
        """Keep native windows visible so hashing can bypass Python token lists."""
        # Bind the built-in decoder once. A source can change the estimator
        # before yielding a later document. Keep custom decoders callable.
        decode = self.decode
        if self._freeze_decoder and getattr(decode, "__func__", None) is _DocumentAnalysis.decode:
            decode = partial(_decode, self.input, self.encoding, self.decode_error)
        analyzer, bounds = self.analyzer, self.ngram_range
        if callable(analyzer):
            return decode, analyzer
        native = (self.preprocessor is None and self.strip_accents is None and
                  type(self).build_preprocessor is _DocumentAnalysis.build_preprocessor)
        lowercase = native and bool(self.lowercase)
        prepare = self.build_preprocessor()
        stop = None
        if analyzer == "word":
            stop = self.get_stop_words()
            tokenize = self.build_tokenizer()
            if stop:
                self._check_stop_words_consistency(stop, prepare, tokenize)
            if not isinstance(tokenize, _native.TextWindows):
                return partial(_compose, decode, prepare), partial(_custom_words, tokenize, stop, bounds)
        windows = _native.TextWindows(analyzer, lowercase, bounds, stop or set())
        return (decode if native else partial(_compose, decode, prepare)), windows

    def build_analyzer(self):
        return partial(_compose, *self._analysis())

    @staticmethod
    def _check_documents(documents):
        if isinstance(documents, (str, bytes)):
            raise ValueError("Iterable over raw text documents expected, string object received. "
                             "Pass an iterable, not a single string.")
        if hasattr(documents, "tocsr"):
            raise ValueError("Expected an iterable of documents, not a sparse matrix")

    def _document_stream(self, documents):
        if type(self).build_analyzer is not _DocumentAnalysis.build_analyzer:
            return documents, self.build_analyzer()
        prepare, analyze = self._analysis()
        return map(prepare, documents), analyze

    def _validate_analysis(self):
        if self.input not in ("content", "filename", "file"):
            raise ValueError("input must be 'content', 'filename' or 'file'")
        if not isinstance(self.encoding, str) or self.decode_error not in ("strict", "ignore", "replace"):
            raise ValueError("expected an encoding and decode_error='strict', 'ignore' or 'replace'")
        if not callable(self.analyzer) and self.analyzer not in ("word", "char", "char_wb"):
            raise ValueError("analyzer must be 'word', 'char', 'char_wb' or callable")
        if not callable(self.strip_accents) and self.strip_accents not in (None, "ascii", "unicode"):
            raise ValueError("strip_accents must be 'ascii', 'unicode', callable or None")
        for name in ("tokenizer", "preprocessor"):
            value = getattr(self, name)
            if value is not None and not callable(value):
                raise ValueError(f"{name} must be callable or None")
        if self.token_pattern is not None and not isinstance(self.token_pattern, str):
            raise ValueError("token_pattern must be a string or None")
        if not isinstance(self.ngram_range, tuple) or len(self.ngram_range) != 2:
            raise ValueError("ngram_range must be a pair of positive integers")
        low, high = (_integer(n, "ngram_range", 1) for n in self.ngram_range)
        if low > high:
            raise ValueError(f"Invalid value for ngram_range={self.ngram_range} "
                             "lower boundary larger than the upper boundary.")
        self.get_stop_words()

    def _warn_unused(self):
        def unused(param, reason):
            warnings.warn(f"The parameter '{param}' will not be used since {reason}", stacklevel=4)

        if self.tokenizer is not None and self.token_pattern is not None:
            unused("token_pattern", "'tokenizer' is not None")
        if callable(self.analyzer):
            if self.preprocessor is not None:
                unused("preprocessor", "'analyzer' is callable")
            if self.ngram_range != (1, 1):
                unused("ngram_range", "'analyzer' is callable")
        if self.analyzer != "word":
            for name in ("stop_words", "tokenizer", "token_pattern"):
                value = getattr(self, name)
                if value is not None and not (name == "token_pattern" and value == WORD_PATTERN):
                    unused(name, "'analyzer' != 'word'")
