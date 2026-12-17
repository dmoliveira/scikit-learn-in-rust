"""Word unigrams, configurable TF-IDF and sparse feature dictionaries."""
from collections.abc import Iterable, Mapping
from numbers import Integral, Real

import numpy as np

from . import _native
from ._base import _features, _integer, _seed, _Transformer, _unpack
from ._sparse import numeric_entries
from .preprocessing import _OneToOne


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


def _records(X):
    return [{str(k): float(v) for k, v in row.items()} for row in X]


def _expanded_record(row, separator):
    """Map categorical values to numeric indicators; repeated tags count."""
    result = {}
    for key, value in row.items():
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
        if isinstance(X, Mapping):
            rows = [X]
        elif isinstance(X, (list, tuple)):
            rows = X
        else:
            # An iterator may refill and yield the same mapping each time.
            rows = [dict(row) for row in X]
        if not self.sort and fitting:
            rows = [_expanded_record(row, self.separator) for row in rows]
            names = list(dict.fromkeys(key for row in rows for key in row))
            return method(rows, *args), names
        try:
            # Let PyO3 unpack ordinary numeric dictionaries directly.
            return method(rows, *args), None
        except TypeError:
            expanded = [_expanded_record(row, self.separator) for row in rows]
            return method(expanded, *args), None

    def _finish(self, model, names, encoded=None):
        ordered = model.vocabulary()
        columns = None
        if names is None:
            names = ordered
        else:
            index = {key: j for j, key in enumerate(ordered)}
            columns = np.asarray([index[key] for key in names], dtype=np.intp)
        if encoded is not None:
            result = self._output(encoded, columns)
        self._model, self._columns = model, columns
        self.feature_names_ = names
        self.vocabulary_ = {name: i for i, name in enumerate(names)}
        self.n_features_in_ = len(names)
        return self if encoded is None else result

    def _output(self, encoded, columns):
        out = _unpack(encoded)
        if columns is not None:
            out = out[:, columns]
            if self.sparse:
                out.sort_indices()
        return out.astype(self.dtype, copy=False)

    def fit(self, X, y=None):
        model, names = self._encode(X, _native.DictVec, fitting=True)
        return self._finish(model, names)

    def fit_transform(self, X, y=None):
        (model, encoded), names = self._encode(X, _native.DictVec.fit_transform, self.sparse, fitting=True)
        return self._finish(model, names, encoded)

    def transform(self, X):
        encoded, _ = self._encode(X, self._fitted().transform, self.sparse)
        return self._output(encoded, self._columns)

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        return np.asarray(self.feature_names_, dtype=object)


class FeatureHasher(_Transformer):
    """Implements feature hashing (hashing trick) on mapping inputs."""
    _params = ("n_features", "sparse_output")

    def __init__(self, n_features=2**20, *, sparse_output=True):
        self.n_features = n_features
        self.sparse_output = sparse_output

    def fit(self, X, y=None):
        return self

    def transform(self, raw_X):
        return _unpack(_native.hash_features(_records(raw_X), int(self.n_features), bool(self.sparse_output)))


class HashingVectorizer(_Transformer):
    """Convert a collection of text documents to a matrix of token occurrences."""
    _params = ("n_features", "sparse_output")

    def __init__(self, *, n_features=2**20, sparse_output=True):
        self.n_features = n_features
        self.sparse_output = sparse_output

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return _unpack(_native.hash_text(_documents(X), int(self.n_features), bool(self.sparse_output)))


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
