"""Vocabulary models, configurable TF-IDF, feature hashing and image patches."""
from collections.abc import Callable, Hashable, Iterable, Mapping, MutableMapping
from numbers import Integral, Number
from typing import Any, SupportsIndex, TypeVar, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _check_real, _Estimator, _features, _integer, _not_fitted, _seed, _Transformer, _unpack
from ._row_types import _DenseOrCSR, _Rows
from ._text_analysis import WORD_PATTERN, _DocumentAnalysis
from ._vocabulary import _declared_terms, _single_idf, _Text
from .preprocessing import Normalizer, _OneToOne


def _output(model, x, sparse):
    return _unpack(model.transform(x, sparse))


class CountVectorizer(_Text):
    """Count text windows in learned or declared columns. Dense int64 by default."""


class _Tfidf:
    _params: tuple[str, ...] = ("norm", "use_idf", "smooth_idf", "sublinear_tf", "sparse_output")

    def __init__(self, *, norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False,
                 sparse_output=False):
        self.norm, self.use_idf = norm, use_idf
        self.smooth_idf, self.sublinear_tf = smooth_idf, sublinear_tf
        self.sparse_output = sparse_output

    def _weighting(self):
        flags = (self.use_idf, self.smooth_idf, self.sublinear_tf)
        if not all(isinstance(flag, (bool, np.bool_)) for flag in flags):
            raise ValueError("Expected booleans for use_idf, smooth_idf and sublinear_tf")
        if self.norm is not None and not isinstance(self.norm, str):
            raise ValueError("Expected norm='l1', 'l2' or None")
        return (self.norm, *map(bool, flags))

    def _store_idf(self, model, dtype=np.float64):
        if self.use_idf:
            self.idf_ = np.asarray(model.idf(), dtype=dtype)
        else:
            self.__dict__.pop("idf_", None)


class TfidfVectorizer(_Tfidf, _Text):
    """Weight word counts or binary presence with optional IDF and row normalization."""
    _weighted = True

    def __init__(self, *, input="content", encoding="utf-8", decode_error="strict",
                 strip_accents=None, lowercase=True, preprocessor=None, tokenizer=None,
                 stop_words=None, token_pattern=WORD_PATTERN, ngram_range=(1, 1),
                 analyzer="word", max_df=1.0, min_df=1, max_features=None, vocabulary=None,
                 binary=False, dtype=np.float64, norm="l2", use_idf=True, smooth_idf=True,
                 sublinear_tf=False, sparse_output=False):
        _Text.__init__(self, input=input, encoding=encoding, decode_error=decode_error,
                       strip_accents=strip_accents, lowercase=lowercase, preprocessor=preprocessor,
                       tokenizer=tokenizer, stop_words=stop_words, token_pattern=token_pattern,
                       ngram_range=ngram_range, analyzer=analyzer, max_df=max_df, min_df=min_df,
                       max_features=max_features, vocabulary=vocabulary, binary=binary, dtype=dtype,
                       sparse_output=sparse_output)
        self.norm, self.use_idf = norm, use_idf
        self.smooth_idf, self.sublinear_tf = smooth_idf, sublinear_tf

    @property
    def idf_(self):
        if "idf_" not in self.__dict__:
            raise _not_fitted()
        return self.__dict__["idf_"]

    @idf_.setter
    def idf_(self, value):
        settings = self._weighting()
        if not self.use_idf:
            raise ValueError("`idf_` cannot be set when `user_idf=False`.")
        terms = _declared_terms(self.vocabulary)
        fixed = terms is not None
        if not fixed:
            terms = self._fitted().terms()
        idf = np.asarray(value)
        if idf.shape != (len(terms),) or idf.dtype.kind not in "fiu":
            raise ValueError("Expected one inverse document frequency per term")
        idf = idf.astype(np.float32 if np.dtype(self.dtype) == np.float32 else np.float64)
        model = _native.Vocabulary.declared(terms, (settings, idf))
        self._publish(model, fixed, idf)

    @property
    def _tfidf(self):
        """Expose the fitted weighting without copying its state on every fit."""
        model = self._fitted()
        norm, use, smooth, log = model.weighting()
        transformer = TfidfTransformer(norm=norm, use_idf=use, smooth_idf=smooth, sublinear_tf=log,
                                       sparse_output=self.sparse_output)
        transformer._model = model.tfidf()
        transformer.n_features_in_ = len(self.vocabulary_)
        if use:
            transformer.idf_ = self.idf_
        return transformer


def _counts(X: _Rows) -> Any:
    _check_real(X)
    return _features(X)


class _SearchIndex:
    def __init__(self, postings: Any) -> None:
        self._postings = postings

    @property
    def n_documents(self) -> int:
        """Number of indexed documents, including empty rows."""
        return self._postings.n_documents

    def top_k(self, X: _Rows, k: int) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        """Return scores and row indices of shape (n_queries, k), best match first.

        X contains query counts in the original feature order. Ties,
        including zero scores, prefer earlier documents.
        """
        k = _integer(k, "k", 1)
        if k > self.n_documents:
            raise ValueError("k exceeds the number of indexed documents")
        scores, ids = self._postings.top_k(_counts(X), k)
        return scores, ids.view(np.intp)


class TfidfIndex(_SearchIndex):
    """Snapshot built by ``fit_index`` or ``index``. L2-normalized scores are cosines."""


class BM25Index(_SearchIndex):
    """Search nonnegative document counts with fixed BM25 weights.

    Pass dense or sparse document rows in corpus order. Use the same
    vocabulary for ``top_k``. Scores sum each query count times the
    document's BM25 weight (k1=1.2, b=0.75, natural-log IDF with
    numerator n_documents + 1 and denominator document_frequency + 0.5).
    The index owns its data and includes empty rows in mean length.
    """

    def __init__(self, X: _Rows) -> None:
        super().__init__(_native.TfidfPostings.bm25(_counts(X)))


def _count_dtype(X):
    dtype = getattr(X, "dtype", None)
    if dtype is None:
        dtype = np.asarray(X).dtype
    return np.float32 if dtype == np.float32 else np.float64


class TfidfTransformer(_Tfidf, _OneToOne):
    """Weight nonnegative counts with optional log TF, IDF and L1 or L2 normalization."""
    _sparse_input = True

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def _train_counts(self, X):
        x = _counts(X)
        dtype = _count_dtype(X)
        model = _native.Tfidf(x, self._weighting(), _single_idf if dtype == np.float32 else None)
        return model, x, dtype

    def _publish(self, model, x, dtype):
        self._store_idf(model, dtype)
        return self._store(model, x)

    def fit(self, X, y=None):
        return self._publish(*self._train_counts(X))

    def transform(self, X):
        result = _output(self._fitted(), _counts(X), self.sparse_output)
        return result.astype(_count_dtype(X), copy=False)

    def fit_index(self, X: _Rows) -> TfidfIndex:
        """Fit on document counts and return an independent search index."""
        model, x, dtype = self._train_counts(X)
        index = TfidfIndex(model.index(x))
        self._publish(model, x, dtype)
        return index

    def index(self, X: _Rows) -> TfidfIndex:
        """Index document counts with the already fitted weights, without refitting."""
        return TfidfIndex(self._fitted().index(_counts(X)))


_Dictionary = TypeVar("_Dictionary", bound="DictVectorizer")
_Record = TypeVar("_Record", bound=MutableMapping[Any, Any])
_Mappings = Mapping[Any, object] | Iterable[Mapping[Any, object]]


def _expanded_record(row, separator, *, fit_only=False, legacy=False, integer=None, known=None):
    """Map categorical values to numeric indicators; repeated tags count."""
    result = {}

    def add(name, value):
        if fit_only:
            result[name] = 0.
        elif known is None or name in known:
            if integer is None:
                number = np.nan if value is None else float(value)
                result[name] = result[name] + number if name in result else number
            else:
                # Apply NumPy's scalar conversion to *each* contribution.
                # A numeric key can collide with an expanded tag. Sum in
                # the requested dtype, then hand Rust an exact Python int.
                number = integer(value)
                if name in result:
                    number = np.add(result[name], number, dtype=integer)
                result[name] = int(number)

    for key, value in row.items():
        if isinstance(value, (Number, np.bool_)) or value is None:
            name = str(key) if legacy else key
            if name is not None:
                add(name, value)
            continue
        if isinstance(value, Mapping) and fit_only:
            raise TypeError(f"Unsupported value type {type(value)} for {key}: {value}.\n"
                            "Mapping objects are not supported.")
        if isinstance(value, Mapping) or not isinstance(value, Iterable):
            raise TypeError(f"Unsupported value Type {type(value)} for {key}: {value}.\n"
                            f"{type(value)} objects are not supported.")
        for item in (value,) if isinstance(value, str) else value:
            if not isinstance(item, str):
                raise TypeError(f"Unsupported type {type(item)} in iterable value. "
                                "Only iterables of string are supported.")
            add(f"{key}{separator}{item}", 1)
    return result


class DictVectorizer(_Estimator):
    """Encode numeric features, categories and lists of tags. CSR by default."""
    _params = ("dtype", "separator", "sparse", "sort")
    feature_names_: list[Hashable]
    vocabulary_: dict[Hashable, int]
    _columns: NDArray[np.intp] | None
    _tokens: dict[Hashable, str] | None = None
    _legacy_keys = False

    def __init__(self, *, dtype=np.float64, separator="=", sparse=True, sort=True):
        self.dtype = dtype
        self.separator = separator
        self.sparse = sparse
        self.sort = sort

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.dict = True
        tags.input_tags.two_d_array = False
        return tags

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Older wrappers stringified numeric keys before learning columns.
        # The original key types cannot be recovered without refitting.
        if "_model" in state and "_tokens" not in state:
            self._legacy_keys = True
        self.__dict__.pop("n_features_in_", None)

    def _encode(self, X, method, *args, fitting=False):
        rows = [X] if isinstance(X, Mapping) else X
        fit_only = fitting and not args
        dtype = None if fit_only else np.dtype(self.dtype)
        integer = dtype.type if dtype is not None and dtype.kind in "iu" else None
        if integer is not None:
            args = (*args, dtype.kind)
        # Rust accepts full-width Python integers directly. Narrow types
        # need NumPy's scalar bounds checks before any repeated tags add.
        direct = integer is None or dtype.itemsize == 8
        if direct and type(rows) in (list, tuple) and (self.sort if fitting else self._tokens is None):
            try:
                # Ordinary string-key numeric dictionaries go straight to Rust.
                return method(rows, *args), None, None
            except TypeError:
                pass
        # Finish each mapping and its nested iterables before advancing a
        # generator that may reuse the same record or tag list.
        expanded = (_expanded_record(row, self.separator, fit_only=fit_only,
                                     legacy=not fitting and self._legacy_keys, integer=integer,
                                     known=None if fitting else self.vocabulary_) for row in rows)
        if not fitting:
            if self._tokens is not None:
                encoded = self._intern(expanded, self._tokens)
            else:
                # An unknown integer 1 must not hit a training key "1".
                encoded = [{str.__str__(k): v for k, v in row.items() if isinstance(k, str)}
                           for row in expanded]
            return method(encoded, *args), None, None

        # A fit without output only needs the distinct keys. With output,
        # retain each record once until its internal column IDs are known.
        records = expanded if fit_only else list(expanded)
        names = list(dict.fromkeys(key for row in records for key in row))
        if self.sort:
            names.sort()
        tokens = None
        if not all(type(k) is str for k in names):
            # Only Python knows key equality. Intern all keys, including
            # strings resembling IDs. Pad IDs to keep lexical order numeric.
            digits = len(str(len(names) - 1))
            tokens = {key: str(i).zfill(digits) for i, key in enumerate(names)}
        model = _native.DictVec.from_names(names if tokens is None else list(tokens.values()))
        if fit_only:
            return model, names, tokens
        if tokens is not None:
            records = self._intern(records, tokens)
        return (model, model.transform(records, *args)), names, tokens

    @staticmethod
    def _intern(records, tokens):
        return [{tokens[k]: v for k, v in row.items() if k in tokens} for row in records]

    def _publish(self, model, names, columns, tokens):
        vocabulary = {name: i for i, name in enumerate(names)}
        self._model, self._columns, self._tokens = model, columns, tokens
        self.feature_names_ = names
        self.vocabulary_ = vocabulary

    def _finish(self, model, names, tokens, encoded=None):
        ordered = model.vocabulary()
        columns = None
        if names is None:
            names = ordered
        else:
            internal = names if tokens is None else [tokens[key] for key in names]
            if internal != ordered:
                positions = {key: j for j, key in enumerate(ordered)}
                columns = np.asarray([positions[key] for key in internal], dtype=np.intp)
        if encoded is not None:
            result = self._output(encoded, columns)
        self._publish(model, names, columns, tokens)
        self._legacy_keys = False
        return self if encoded is None else result

    def _output(self, encoded, columns):
        out = _unpack(encoded)
        if columns is not None:
            out = out[:, columns]
            if self.sparse:
                out.sort_indices()
        return out.astype(self.dtype, copy=False)

    def fit(self: _Dictionary, X: _Mappings, y: object = None) -> _Dictionary:
        return self._finish(*self._encode(X, _native.DictVec, fitting=True))

    def fit_transform(self, X: _Mappings, y: object = None) -> _DenseOrCSR:
        (model, encoded), names, tokens = self._encode(
            X, _native.DictVec.fit_transform, self.sparse, fitting=True)
        return self._finish(model, names, tokens, encoded)

    def transform(self, X: _Mappings) -> _DenseOrCSR:
        encoded, _, _ = self._encode(X, self._fitted().transform, self.sparse)
        return self._output(encoded, self._columns)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        self._fitted()
        return np.asarray([str(name) for name in self.feature_names_], dtype=object)

    def restrict(self: _Dictionary, support: Iterable[SupportsIndex | np.bool_],
                 indices: bool = False) -> _Dictionary:
        """Keep a mask or ordered column indices, updating this estimator in place."""
        model = self._fitted()
        width = len(self.feature_names_)
        if indices:
            positions = range(width)
            chosen = [positions[int(i) if isinstance(i, np.bool_) else i] for i in support]
        else:
            mask = np.asarray(support if isinstance(support, np.ndarray) else list(support))
            if mask.shape != (width,):
                raise ValueError("Expected a mask with one entry per feature")
            chosen = np.flatnonzero(mask).tolist()
        internal = chosen if self._columns is None else self._columns[chosen].tolist()
        compact, order = model.restrict(internal)
        names = [self.feature_names_[j] for j in chosen]
        tokens = None if self._tokens is None else {key: self._tokens[key] for key in names}
        columns = None if order == list(range(len(order))) else np.asarray(order, dtype=np.intp)
        self._publish(compact, names, columns, tokens)
        return self

    @overload
    def inverse_transform(self, X: _Rows) -> list[dict[Hashable, np.generic]]: ...

    @overload
    def inverse_transform(self, X: _Rows, dict_type: Callable[[], _Record]) -> list[_Record]: ...

    def inverse_transform(self, X: _Rows, dict_type: Callable[[], Any] = dict) -> list[Any]:
        """Recover nonzero features, keeping expanded categories and their counts."""
        self._fitted()
        names = self.feature_names_
        x = self._checked_matrix(X, len(names))
        if x.dtype.kind == "O":
            x = x.astype(np.float64)
        if x.dtype.kind not in "biuf":
            raise ValueError("Expected numeric features")
        sparse = hasattr(x, "tocsr")
        if sparse:
            x = x.tocsr()
            if not x.has_canonical_format:
                x = x.copy()
                x.sum_duplicates()
        if not np.isfinite(x.data if sparse else x).all():
            raise ValueError("Expected finite feature values")
        result = []
        for i in range(x.shape[0]):
            row = dict_type()
            if sparse:
                for k in range(x.indptr[i], x.indptr[i + 1]):
                    if x.data[k] != 0:
                        row[names[x.indices[k]]] = x.data[k]
            else:
                for j in np.flatnonzero(x[i]):
                    row[names[j]] = x[i, j]
            result.append(row)
        return result


class FeatureHasher(_Transformer):
    """Hash mappings, (name, value) pairs or sequences of names into fixed columns.

    Text names use UTF-8. Byte names are hashed directly. A string-valued
    pair contributes one to ``name=value``. Repeated keys are additive.
    """
    _requires_fit = False
    _params = ("n_features", "input_type", "dtype", "alternate_sign", "sparse_output")
    # Wrappers saved before the three options always used signed dictionaries.
    input_type = "dict"
    dtype = np.float64
    alternate_sign = True

    def __init__(self, n_features=2**20, *, input_type="dict", dtype=np.float64,
                 alternate_sign=True, sparse_output=True):
        self.n_features = n_features
        self.input_type = input_type
        self.dtype = dtype
        self.alternate_sign = alternate_sign
        self.sparse_output = sparse_output

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.string = self.input_type == "string"
        tags.input_tags.dict = self.input_type == "dict"
        return tags

    def _settings(self):
        width = _integer(self.n_features, "n_features", 1)
        if width > 2**31 - 1:
            raise ValueError("n_features must fit in a signed 32-bit integer")
        if not isinstance(self.input_type, str) or self.input_type not in ("dict", "pair", "string"):
            raise ValueError("input_type must be 'dict', 'pair' or 'string'")
        if not isinstance(self.alternate_sign, (bool, np.bool_)):
            raise ValueError("alternate_sign must be a boolean")
        dtype = np.dtype(self.dtype)
        if dtype.kind not in "biufc" or (self.sparse_output and dtype == np.float16):
            raise ValueError("Expected a numeric dtype supported by the output format")
        return width, dtype

    def fit(self, X=None, y=None):
        self._settings()
        return self

    def transform(self, raw_X):
        return self._transform(raw_X, binary=False)

    def _transform(self, raw_X, *, binary):
        width, dtype = self._settings()
        (data, indices, offsets), shape = _native.hash_features(
            raw_X, width, self.input_type, bool(self.alternate_sign))
        # Each occurrence rounds separately. For example 1.9 + 1.9 in an
        # integer bucket is 1 + 1, not int(3.8).
        if dtype.kind in "iu" and data.size:
            limits = np.iinfo(dtype)
            if np.trunc(data.min()) < int(limits.min) or np.trunc(data.max()) >= int(limits.max) + 1:
                raise OverflowError("feature value is outside the requested integer dtype")
        data = data.astype(dtype, copy=False)
        if self.sparse_output:
            out = _unpack(((data, indices, offsets), shape))
            out.sum_duplicates()
            if binary:
                out.data.fill(1)
            return out
        # Dense output is also available with NumPy alone.
        out = np.zeros(shape, dtype=dtype)
        rows = np.repeat(np.arange(shape[0]), np.diff(offsets.view(np.intp)))
        if binary:
            # Occupied columns include those whose signed sum would be zero.
            out[rows, indices] = 1
        else:
            np.add.at(out, (rows, indices), data)
        return out


class HashingVectorizer(_DocumentAnalysis, _Transformer):
    """Hash word or character windows without learning a vocabulary.

    Binary mode counts occupied columns *after* collisions. The default
    tokenizer shares the Rust word vectorizers' Unicode boundaries.
    """
    _requires_fit = False
    alternate_sign = True
    binary = False
    norm = "l2"
    dtype = np.float64

    def __init__(self, *, input="content", encoding="utf-8", decode_error="strict",
                 strip_accents=None, lowercase=True, preprocessor=None, tokenizer=None,
                 stop_words=None, token_pattern=WORD_PATTERN, ngram_range=(1, 1),
                 analyzer="word", n_features=2**20, binary=False, norm="l2",
                 alternate_sign=True, dtype=np.float64, sparse_output=True):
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
        self.n_features = n_features
        self.binary = binary
        self.norm = norm
        self.alternate_sign = alternate_sign
        self.dtype = dtype
        self.sparse_output = sparse_output

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.string = True
        return tags

    def _settings(self):
        self._validate_analysis()
        if self.norm not in ("l1", "l2", None):
            raise ValueError("Expected norm='l1', 'l2' or None")
        for key in ("binary", "lowercase"):
            if not isinstance(getattr(self, key), (bool, np.bool_)):
                raise ValueError(f"{key} must be boolean")
        hasher = FeatureHasher(self.n_features, input_type="string", dtype=self.dtype,
                               alternate_sign=self.alternate_sign, sparse_output=self.sparse_output)
        width, dtype = hasher._settings()
        if self.norm is not None and dtype.kind == "c":
            raise ValueError("Complex data not supported for normalization")
        return hasher, width, dtype

    def partial_fit(self, X, y=None):
        self._settings()
        return self

    def fit(self, X, y=None):
        self._check_documents(X)
        self._settings()
        self._warn_unused()
        return self

    def transform(self, X):
        self._check_documents(X)
        hasher, width, dtype = self._settings()
        documents, analyze = self._document_stream(X)
        if dtype == np.float64 and isinstance(analyze, _native.TextWindows):
            settings = bool(self.alternate_sign), bool(self.binary), self.norm
            return _unpack(analyze.hash(documents, width, bool(self.sparse_output), settings))
        # Callables supply their own tokens. Narrow dtypes must round each
        # occurrence before addition, just as in the feature-pair API.
        counts = hasher._transform(map(analyze, documents), binary=self.binary)
        if self.norm is None:
            return counts
        if dtype == np.float32 and self.norm == "l2":
            if self.sparse_output:
                _native.TextWindows.normalize_float32(counts.data, counts.indptr.astype(np.uintp, copy=False))
            else:
                offsets = np.arange(counts.shape[0] + 1, dtype=np.uintp) * width
                _native.TextWindows.normalize_float32(counts.ravel(), offsets)
            return counts
        return Normalizer(norm=self.norm, copy=False).transform(counts)


_Patches = TypeVar("_Patches", bound="PatchExtractor")


class PatchExtractor(_Transformer):
    """Extract overlapping windows from (images, height, width[, channels]).

    A positive count or fraction samples with replacement per image.
    Omit max_patches for every position. A bare 2D image keeps the original
    flattened output and half-size default; batches use tenths of each side.
    """
    _requires_fit = False
    # Older pickles only have patch_size.
    max_patches = None
    random_state = None

    def __init__(self, *, patch_size=None, max_patches=None, random_state=None):
        self.patch_size = patch_size
        self.max_patches = max_patches
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.three_d_array = True
        return tags

    def _settings(self):
        if self.patch_size is not None and not isinstance(self.patch_size, tuple):
            raise ValueError("patch_size must be a tuple of two integers")
        limit = self.max_patches
        if isinstance(limit, Integral):
            limit = _integer(limit, "max_patches", 1)
        elif limit is not None and not (isinstance(limit, float) and 0 < limit < 1):
            raise ValueError("max_patches must be a positive count or a fraction in (0, 1)")
        state = self.random_state
        if state is not None and not isinstance(state, np.random.RandomState):
            state = _seed(state)
        return limit, state

    def fit(self: _Patches, X: Any, y: Any = None) -> _Patches:
        self._settings()
        return self

    def fit_transform(self, X: ArrayLike, y: Any = None, **fit_params: Any) -> NDArray[np.float64]:
        return self.fit(X, y, **fit_params).transform(X)

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        limit, state = self._settings()
        values = np.asarray(X)
        _check_real(values)
        single = values.ndim == 2
        if values.ndim < 2 or not values.size or (not single and values.dtype.kind in "US"):
            raise ValueError("Expected a nonempty image or batch of numeric images")
        if single:
            values = values[None, ...]
        n, height, width = values.shape[:3]
        images = np.asarray(values, dtype=np.float64).reshape(n, height, width, -1)
        channels = images.shape[3]
        if self.patch_size is None:
            if single:
                h, w = max(1, height // 2), max(1, width // 2)
            else:
                h, w = height // 10, width // 10
        else:
            if len(self.patch_size) != 2:
                raise ValueError("patch_size must be a tuple of two integers")
            h, w = (_integer(v, "patch_size", 1) for v in self.patch_size)
        if not (0 < h <= height and 0 < w <= width):
            raise ValueError("patch_size must be positive and fit inside the image")

        sample = positions = None
        if limit is not None:
            ny, nx = height - h + 1, width - w + 1
            count = min(limit, ny * nx) if isinstance(limit, int) else int(limit * (ny * nx))
            if count and isinstance(state, int):
                sample = count, state
            else:
                # Never replace an external stream by one seed. Validate
                # the complete batch before advancing a caller's generator.
                if not np.isfinite(images).all():
                    raise ValueError("X must be finite")
                rng = np.random if state is None else state
                positions = np.empty((n, 2, count), dtype=np.uintp)
                if count:
                    for row, col in positions:
                        row[:] = rng.randint(ny, size=count)
                        col[:] = rng.randint(nx, size=count)
        rows = _native.extract_patches(images, (h, w), sample, positions)
        if single:
            return rows
        shape = (len(rows), h, w)
        return rows.reshape(shape if channels == 1 else (*shape, channels))
