"""Column order, dtypes and Python callbacks for fitted text vectorizers."""
import warnings
from collections.abc import Mapping
from functools import partial
from numbers import Integral, Real
from types import MethodType

import numpy as np

from . import _native
from ._base import _integer, _not_fitted, _Transformer, _unpack
from ._text_analysis import WORD_PATTERN, _DocumentAnalysis


def _declared_terms(vocabulary):
    if vocabulary is None:
        return None
    if isinstance(vocabulary, Mapping):
        columns = list(vocabulary.values())
        if any(not isinstance(j, Integral) or isinstance(j, bool) for j in columns):
            raise ValueError("Vocabulary indices must be integers")
        if len(set(columns)) != len(columns):
            raise ValueError("Vocabulary contains repeated indices.")
        if set(columns) != set(range(len(columns))):
            raise ValueError("Vocabulary doesn't contain index in the required range.")
        terms = sorted(vocabulary, key=vocabulary.__getitem__)
    else:
        terms = sorted(vocabulary) if isinstance(vocabulary, (set, frozenset)) else list(vocabulary)
    if not terms:
        raise ValueError("empty vocabulary passed to fit")
    if not all(isinstance(term, str) for term in terms):
        raise TypeError("Vocabulary terms must be strings")
    if len(set(terms)) != len(terms):
        raise ValueError("Duplicate term in vocabulary")
    return terms


def _frequency(value, name):
    if isinstance(value, Integral):
        return _integer(value, name, 1)
    if isinstance(value, Real) and 0 <= value <= 1:
        return float(value)
    raise ValueError(f"{name} must be a positive integer or a fraction in [0, 1]")


def _keep(dtype, totals, entries, limit):
    # Apply the dtype to each document count before summing columns. NumPy
    # chooses which members of a tie survive, then restore lexical order.
    accumulator = np.empty(0, dtype=dtype).sum().dtype
    if entries is None:
        # Binary values are already 0 or 1. Their column sum can be much
        # larger than a single stored value, notably for bool and uint8.
        scores = totals.astype(accumulator, copy=False)
    else:
        columns, data = entries
        scores = np.zeros(len(totals), dtype=accumulator)
        np.add.at(scores, columns, data.astype(dtype))
    return np.sort((-scores).argsort()[:limit])


def _single_idf(rows, frequencies, smooth):
    # Each intermediate rounds in float32, including the logarithm.
    df = frequencies.astype(np.float32)
    df += int(smooth)
    weights = np.full_like(df, rows + int(smooth))
    weights /= df
    np.log(weights, out=weights)
    weights += 1
    return weights


def _single_output(encoded, model, sparse):
    (values, columns, offsets), shape = encoded
    norm, use_idf, _, sublinear = model.weighting()
    values = values.astype(np.float32)
    if sublinear:
        np.log(values, out=values)
        values += 1
    if use_idf:
        model.apply_idf_float32(values, columns)
    if norm is not None:
        if not np.isfinite(values).all():
            raise ValueError("cannot normalize infinite term weights")
        _native.TextWindows.normalize_float32(values, offsets, norm == "l1")
    if sparse:
        return _unpack(((values, columns, offsets), shape))
    out = np.zeros(shape, dtype=np.float32)
    out[np.repeat(np.arange(shape[0]), np.diff(offsets.view(np.intp))), columns] = values
    return out


class _Text(_DocumentAnalysis, _Transformer):
    _transformer = False
    _weighted = False
    # Pickles predating the options used floating-point occurrence counts.
    binary = False
    dtype = np.float64
    max_df = 1.0
    min_df = 1
    max_features = vocabulary = None

    def __init__(self, *, input="content", encoding="utf-8", decode_error="strict",
                 strip_accents=None, lowercase=True, preprocessor=None, tokenizer=None,
                 stop_words=None, token_pattern=WORD_PATTERN, ngram_range=(1, 1),
                 analyzer="word", max_df=1.0, min_df=1, max_features=None, vocabulary=None,
                 binary=False, dtype=np.int64, sparse_output=False):
        self.input = input
        self.encoding = encoding
        self.decode_error = decode_error
        self.strip_accents = strip_accents
        self.lowercase = lowercase
        self.preprocessor = preprocessor
        self.tokenizer = tokenizer
        self.stop_words = stop_words
        self.token_pattern = token_pattern
        self.ngram_range = ngram_range
        self.analyzer = analyzer
        self.max_df = max_df
        self.min_df = min_df
        self.max_features = max_features
        self.vocabulary = vocabulary
        self.binary = binary
        self.dtype = dtype
        self.sparse_output = sparse_output

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.string = True
        return tags

    def __sklearn_is_fitted__(self):
        return hasattr(self, "_model")

    def _settings(self, documents, fitting):
        self._check_documents(documents)
        self._validate_analysis()
        for name in ("binary", "lowercase", "sparse_output"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"Expected a boolean for {name}")
        dtype = np.dtype(self.dtype)
        if dtype.kind not in "biuf" or (dtype == np.float16 and self.sparse_output):
            raise ValueError("Expected a real numeric dtype supported by the output format")
        if self._weighted and dtype not in (np.float32, np.float64):
            if fitting:
                warnings.warn("Only float32 or float64 'dtype' should be used. "
                              "Converting to np.float64.", stacklevel=4)
            dtype = np.dtype(np.float64)
        return dtype

    def _stream(self, documents, *, direct=False):
        if direct and type(self).build_analyzer is _DocumentAnalysis.build_analyzer:
            prepare, analyze = self._analysis()
            # Only the default content decoder is an identity on plain str.
            # Rust can borrow these rows and call back for any other object.
            if (isinstance(analyze, _native.TextWindows) and self.input == "content"
                    and isinstance(prepare, MethodType) and prepare.__self__ is self
                    and prepare.__func__ is _DocumentAnalysis.decode):
                return documents, analyze, prepare
            prepared = map(prepare, documents)
        else:
            prepared, analyze = self._document_stream(documents)
        if isinstance(analyze, _native.TextWindows):
            return prepared, analyze, None
        return map(analyze, prepared), None, None

    def _publish(self, model, fixed, idf=None):
        vocabulary = {term: i for i, term in enumerate(model.terms())}
        if self._weighted:
            if idf is None:
                self.__dict__.pop("idf_", None)
            else:
                self.__dict__["idf_"] = idf
        self.vocabulary_ = vocabulary
        self.fixed_vocabulary_ = fixed
        self._model = model

    def _train(self, documents, transform):
        dtype = self._settings(documents, True)
        sparse = bool(self.sparse_output)
        settings = self._weighting() if self._weighted else None
        single = self._weighted and dtype == np.float32
        options = None if settings is None else (settings, _single_idf if single else None)
        bounds = (bool(self.binary), _frequency(self.min_df, "min_df"),
                  _frequency(self.max_df, "max_df"))
        ranking = None
        if self.max_features is not None:
            limit = _integer(self.max_features, "max_features", 1)
            narrow = dtype.itemsize < 8 and (not self.binary or dtype.kind == "f")
            ranking = limit, narrow, partial(_keep, dtype)
        self._warn_unused()
        terms = _declared_terms(self.vocabulary)
        if terms and self.lowercase and any(any(map(str.isupper, word)) for word in terms):
            warnings.warn("Upper case characters found in vocabulary while 'lowercase' "
                          "is True. These entries will not be matched with any documents", stacklevel=3)
        # Single precision needs raw CSR counts even for dense output.
        storage = (single or sparse) if transform else None
        model, encoded = _native.Vocabulary.fit(
            self._stream(documents), terms, bounds, ranking, options, storage)
        idf = None
        if settings and settings[1]:
            idf = np.asarray(model.idf(), dtype=dtype)
            if not settings[2] and not single and np.isinf(idf).any():
                warnings.warn("divide by zero encountered in divide", RuntimeWarning, stacklevel=3)
        if transform:
            result = (_single_output(encoded, model, sparse) if single
                      else _unpack(encoded).astype(dtype, copy=False))
        self._publish(model, terms is not None, idf)
        return result if transform else self

    def fit(self, raw_documents, y=None):
        return self._train(raw_documents, False)

    def fit_transform(self, raw_documents, y=None):
        return self._train(raw_documents, True)

    def _columns(self):
        if hasattr(self, "_model"):
            return self._model
        terms = _declared_terms(self.vocabulary)
        if terms is None:
            self.fixed_vocabulary_ = False
            raise _not_fitted()
        model = _native.Vocabulary.declared(terms, None)
        if not self._weighted:
            self._publish(model, True)
        else:
            self.vocabulary_ = {word: j for j, word in enumerate(terms)}
            self.fixed_vocabulary_ = True
        return model

    def transform(self, raw_documents):
        dtype = self._settings(raw_documents, False)
        # Even opening the stream can run user code or refit the vectorizer.
        binary, sparse = bool(self.binary), bool(self.sparse_output)
        model = self._fitted() if self._weighted else self._columns()
        single = self._weighted and dtype == np.float32
        # Only trust built-in container sizes as allocation hints. Iterators
        # and custom collections need neither __len__ nor a second pass.
        dense = None
        if (not sparse and dtype in (np.int64, np.float64)
                and type(raw_documents) in (list, tuple)):
            dense = len(raw_documents), dtype == np.int64
        stream = self._stream(raw_documents, direct=dense is not None)
        encoded = model.transform(stream, binary, single or sparse, single, dense)
        if single:
            return _single_output(encoded, model, sparse)
        return _unpack(encoded).astype(dtype, copy=False)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self._columns().terms(), dtype=object)

    def inverse_transform(self, X):
        """Return the terms with nonzero values in each row."""
        names = self.get_feature_names_out()
        x = self._checked_matrix(X, len(names))
        if hasattr(x, "tocsr"):
            x = x.tocsr()
            if not x.has_canonical_format:
                x = x.copy()
                x.sum_duplicates()
            if not np.isfinite(x.data).all():
                raise ValueError("Expected finite term values")
            return [names[x.indices[a:b][x.data[a:b] != 0]]
                    for a, b in zip(x.indptr, x.indptr[1:])]
        if not np.isfinite(x).all():
            raise ValueError("Expected finite term values")
        return [names[np.flatnonzero(row)] for row in x]
