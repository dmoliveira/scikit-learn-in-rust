"""Vocabulary models, configurable TF-IDF and streamed feature hashing."""
from collections.abc import Iterable, Mapping
from numbers import Integral, Real

import numpy as np

from . import _native
from ._base import _features, _integer, _seed, _Transformer, _unpack
from ._sparse import numeric_entries
from ._text_analysis import WORD_PATTERN, _DocumentAnalysis
from .preprocessing import Normalizer, _OneToOne


def _documents(docs):
    if hasattr(docs, "tocsr"):
        raise ValueError("Expected an iterable of documents, not a sparse matrix")
    if isinstance(docs, (str, bytes)):
        raise ValueError("Pass an iterable of documents, not a single string")
    return [doc.decode("utf-8") if isinstance(doc, bytes) else doc for doc in docs]


def _output(model, x, sparse):
    return _unpack(model.transform(x, sparse))


class _Text(_Transformer):
    _transformer = False
    _params: tuple[str, ...] = ("binary", "sparse_output")
    binary = False  # Older pickles always used occurrence counts.

    def __init__(self, *, binary=False, sparse_output=False):
        self.binary = binary
        self.sparse_output = sparse_output

    def _binary(self):
        if not isinstance(self.binary, (bool, np.bool_)):
            raise ValueError("Expected a boolean for binary")
        return bool(self.binary)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.string = True
        return tags

    def _fit(self, raw_documents, *, transform):
        binary = self._binary()
        options = self._weighting() if self._weighted else None
        sparse = self.sparse_output
        # Both native passes must see the same documents, even when a list
        # subclass supplies a different stream on a second traversal.
        docs = _documents(raw_documents)
        model = _native.Vocabulary(docs, options)
        result = _unpack(model.transform(docs, sparse, binary)) if transform else self
        vocabulary = {term: i for i, term in enumerate(model.terms())}
        if self._weighted:
            self._store_idf(model)
        self.vocabulary_, self._model = vocabulary, model
        return result

    def fit(self, raw_documents, y=None):
        return self._fit(raw_documents, transform=False)

    def transform(self, raw_documents):
        model = self._fitted()
        binary, sparse = self._binary(), self.sparse_output
        return _unpack(model.transform(_documents(raw_documents), sparse, binary))

    def fit_transform(self, raw_documents, y=None):
        return self._fit(raw_documents, transform=True)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self._fitted().terms(), dtype=object)


class CountVectorizer(_Text):
    """Count lowercase words of at least two characters, once per document if binary."""
    _weighted = False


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

    def _store_idf(self, model):
        # The fitted vector is empty only when weighting was disabled.
        weights = model.idf()
        if weights:
            self.idf_ = np.asarray(weights)
        else:
            self.__dict__.pop("idf_", None)


class TfidfVectorizer(_Tfidf, _Text):
    """Weight word counts or binary presence with optional IDF and row normalization."""
    _weighted = True
    _params = ("binary", *_Tfidf._params)

    def __init__(self, *, binary=False, norm="l2", use_idf=True, smooth_idf=True,
                 sublinear_tf=False, sparse_output=False):
        super().__init__(norm=norm, use_idf=use_idf, smooth_idf=smooth_idf,
                         sublinear_tf=sublinear_tf, sparse_output=sparse_output)
        self.binary = binary


class TfidfTransformer(_Tfidf, _OneToOne):
    """Weight nonnegative counts with optional log TF, IDF and L1 or L2 normalization."""
    _sparse_input = True

    def _input(self, X):
        # Native validation checks nonnegativity on the logical counts.
        return _features(numeric_entries(self._checked_matrix(X)))

    def _fit(self, X, *, transform):
        options, sparse = self._weighting(), self.sparse_output
        x = self._input(X)
        model = _native.Tfidf(x, options)
        result = _output(model, x, sparse) if transform else self
        self._store_idf(model)
        self._store(model, x)
        return result

    def fit(self, X, y=None):
        return self._fit(X, transform=False)

    def fit_transform(self, X, y=None):
        return self._fit(X, transform=True)

    def transform(self, X):
        return _output(self._fitted(), self._input(X), self.sparse_output)


def _expanded_record(row, separator):
    """Map categorical values to numeric indicators; repeated tags count."""
    if type(row) is not dict and not isinstance(row, Mapping):
        row = dict(row)
    result = {}
    for key, value in row.items():
        # Plain numeric items need no expansion. A preceding tag can still
        # have produced the same name, e.g. "pet"="cat" then "pet=cat".
        if type(key) is str and (type(value) is float or type(value) is int) and key not in result:
            result[key] = float(value)
            continue
        if isinstance(value, np.ndarray) and value.ndim == 0:
            value = value.item()
        if isinstance(value, Mapping):
            raise TypeError(f"Nested mappings are not supported for {key}")
        if isinstance(value, str) or isinstance(value, Iterable):
            for item in [value] if isinstance(value, str) else value:
                if not isinstance(item, str):
                    raise TypeError(f"Expected strings in the values for {key}")
                name = f"{key}{separator}{item}"
                result[name] = result.get(name, 0.) + 1.
        else:
            name = str(key)
            number = np.nan if value is None else float(value)
            result[name] = result[name] + number if name in result else number
    return result


class DictVectorizer(_Transformer):
    """Encode numeric features, categories and lists of tags. CSR by default."""
    _params = ("dtype", "separator", "sparse", "sort")

    def __init__(self, *, dtype=np.float64, separator="=", sparse=True, sort=True):
        self.dtype = dtype
        self.separator = separator
        self.sparse = sparse
        self.sort = sort

    def _encode(self, X, method, *args, fitting=False):
        separator, first_seen = self.separator, fitting and not self.sort
        if isinstance(X, Mapping):
            X = [X]
        if not first_seen and type(X) in (list, tuple):
            try:
                # PyO3 can unpack a stable batch of numeric dictionaries directly.
                return method(X, *args), None
            except TypeError:
                pass
        # A shallow dictionary copy still borrows tag lists, iterators and
        # boxed numbers. Finish each expansion before requesting another row.
        rows = [_expanded_record(row, separator) for row in X]
        names = list(dict.fromkeys(key for row in rows for key in row)) if first_seen else None
        return method(rows, *args), names

    def _fit(self, X, transform):
        dtype = self.dtype
        if transform:
            (model, encoded), names = self._encode(X, _native.DictVec.fit_transform, self.sparse,
                                                   fitting=True)
        else:
            model, names = self._encode(X, _native.DictVec, fitting=True)
        ordered = model.vocabulary()
        columns = None
        if names is None:
            names = ordered
        else:
            index = {key: j for j, key in enumerate(ordered)}
            columns = np.asarray([index[key] for key in names], dtype=np.intp)
        result = self._output(encoded, columns, dtype) if transform else self
        self._model, self._columns = model, columns
        self.feature_names_ = names
        self.vocabulary_ = {name: i for i, name in enumerate(names)}
        self.n_features_in_ = len(names)
        return result

    @staticmethod
    def _output(encoded, columns, dtype):
        out = _unpack(encoded)
        if columns is not None:
            out = out[:, columns]
            if hasattr(out, "sort_indices"):
                out.sort_indices()
        return out.astype(dtype, copy=False)

    def fit(self, X, y=None):
        return self._fit(X, False)

    def fit_transform(self, X, y=None):
        return self._fit(X, True)

    def transform(self, X):
        model, columns, dtype = self._fitted(), self._columns, self.dtype
        encoded, _ = self._encode(X, model.transform, self.sparse)
        return self._output(encoded, columns, dtype)

    def get_feature_names_out(self, input_features=None):
        names = np.asarray(self._fitted().vocabulary(), dtype=object)
        return names if self._columns is None else names[self._columns]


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
        sparse = bool(self.sparse_output)
        (data, indices, offsets), shape = _native.hash_features(
            raw_X, width, self.input_type, bool(self.alternate_sign))
        # Each occurrence rounds separately. For example 1.9 + 1.9 in an
        # integer bucket is 1 + 1, not int(3.8).
        if dtype.kind in "iu" and data.size:
            limits = np.iinfo(dtype)
            if np.trunc(data.min()) < int(limits.min) or np.trunc(data.max()) >= int(limits.max) + 1:
                raise OverflowError("feature value is outside the requested integer dtype")
        data = data.astype(dtype, copy=False)
        if sparse:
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

    @staticmethod
    def _check_documents(X):
        if isinstance(X, (str, bytes)):
            raise ValueError("Iterable over raw text documents expected, string object received.")
        if hasattr(X, "tocsr"):
            raise ValueError("Expected an iterable of documents, not a sparse matrix")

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
        # Stop-word checks, the source and analyzers can all run user code.
        # Both normalization paths must use the layout selected above.
        sparse, binary, norm = bool(hasher.sparse_output), bool(self.binary), self.norm
        if type(self).build_analyzer is _DocumentAnalysis.build_analyzer:
            prepare, analyze = self._analysis()
            documents = map(prepare, X)
        else:
            analyze = self.build_analyzer()
            documents = X
        if dtype == np.float64 and isinstance(analyze, _native.TextWindows):
            settings = bool(hasher.alternate_sign), binary, norm
            return _unpack(analyze.hash(documents, width, sparse, settings))
        # Callables supply their own tokens. Narrow dtypes must round each
        # occurrence before addition, just as in the feature-pair API.
        counts = hasher._transform(map(analyze, documents), binary=binary)
        if norm is None:
            return counts
        if dtype == np.float32 and norm == "l2":
            if sparse:
                _native.TextWindows.l2_float32(counts.data, counts.indptr.astype(np.uintp, copy=False))
            else:
                offsets = np.arange(counts.shape[0] + 1, dtype=np.uintp) * width
                _native.TextWindows.l2_float32(counts.ravel(), offsets)
            return counts
        return Normalizer(norm=norm, copy=False).transform(counts)


class PatchExtractor(_Transformer):
    """Gather overlapping patches in image order, optionally sampling with replacement.

    A 2D image returns flattened patches. Batches have shape (images,
    height, width[, channels]) and retain patch axes and nontrivial channels.
    """
    _requires_fit = False
    max_patches = random_state = None

    def __init__(self, *, patch_size=None, max_patches=None, random_state=None):
        self.patch_size = patch_size
        self.max_patches = max_patches
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.three_d_array = True
        return tags

    def _settings(self):
        size, limit, state = self.patch_size, self.max_patches, self.random_state
        if size is not None:
            if not isinstance(size, (list, tuple)) or len(size) != 2:
                raise ValueError("patch_size must be a pair of positive integers")
            size = tuple(_integer(v, "patch_size", 1) for v in size)
        if isinstance(limit, Integral):
            limit = _integer(limit, "max_patches", 1)
        elif limit is not None and not (isinstance(limit, Real) and 0 < limit < 1):
            raise ValueError("max_patches must be a positive integer or a fraction in (0, 1)")
        if state is not None and not isinstance(state, np.random.RandomState):
            state = _seed(state)
        return size, limit, state

    def fit(self, X, y=None):
        self._settings()
        return self

    def transform(self, X):
        size, limit, state = self._settings()
        images = np.asarray(X)
        if images.ndim not in (2, 3, 4) or not images.size:
            raise ValueError("Expected a nonempty 2D image or a batch of images")
        flat = images.ndim == 2
        if flat:
            images = images[None, ...]
        n, height, width = images.shape[:3]
        channels = images.shape[3] if images.ndim == 4 else 1
        if size is None:
            divisor = 2 if flat else 10
            size = max(1, height // divisor), max(1, width // divisor)
        h, w = size
        if h > height or w > width:
            raise ValueError("patch_size cannot exceed the image dimensions")
        rows, cols = height - h + 1, width - w + 1
        count = rows * cols
        if limit is not None:
            count = min(count, limit) if isinstance(limit, int) else int(limit * count)
        # Validate every image before consuming the first random position.
        images = self._checked_matrix(images.reshape(n * height, width * channels))
        images = np.asarray(images, dtype=np.float64).reshape(n, height, width * channels)
        if not np.isfinite(images).all():
            raise ValueError("Expected finite image values")
        rng = np.random if state is None else state
        if isinstance(rng, int):
            rng = np.random.RandomState(rng)
        shape = (n * count, h, w) + ((channels,) if channels > 1 else ())
        if n > 1:
            out = np.empty((n, count, h * w * channels))
        for i, image in enumerate(images):
            ids = None
            if limit is not None:
                # The reference draws all vertical coordinates first,
                # then all horizontal coordinates, for each image.
                ids = rng.randint(rows, size=count) * cols
                ids += rng.randint(cols, size=count)
                ids = ids.astype(np.uintp, copy=False)
            block = _native.extract_patches(image, size, channels, ids)
            if n == 1:
                return block if flat else block.reshape(shape)
            out[i] = block
        return out.reshape(shape)
