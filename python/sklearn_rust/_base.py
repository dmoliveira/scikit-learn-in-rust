"""Shared estimator conventions and dense input conversion."""
import numpy as np

from . import _native, metrics


def _array(x):
    return np.asarray(x, dtype=np.float64)


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _seed(value):
    if value is None:
        return int(np.random.randint(2**32, dtype=np.int64))
    seed = _integer(value, "random_state", 0)
    if seed >= 2**32:
        raise ValueError("Expected a 32-bit seed")
    return seed


def _unpack(result):
    """Convert native CSR parts without importing SciPy for dense output."""
    if not isinstance(result, tuple):
        return result
    from scipy.sparse import csr_matrix
    (data, indices, offsets), shape = result
    return csr_matrix((data, indices.view(np.intp), offsets.view(np.intp)), shape=shape)


def _features(x):
    """Accept dense arrays or SciPy sparse objects without densifying them."""
    if not hasattr(x, "tocsr"):
        return _native.Input(_array(x))
    if x.ndim != 2:
        raise ValueError("Expected a two-dimensional sparse input")
    csr = x.astype(np.float64, copy=False).tocsr()
    if not csr.has_canonical_format:
        csr = csr.copy()
        csr.sum_duplicates()
    return _native.Input.csr(csr.shape, csr.indptr.astype(np.uintp, copy=False),
                             csr.indices.astype(np.uintp, copy=False), csr.data)


class _Estimator:
    _params = ()

    def get_params(self, deep=True):
        return {key: getattr(self, key) for key in self._params}

    def set_params(self, **params):
        for key, value in params.items():
            if key not in self._params:
                raise ValueError(f"Unknown parameter: {key}")
            setattr(self, key, value)
        return self

    def _fitted(self):
        if not hasattr(self, "_model"):
            raise ValueError("Call fit first")
        return self._model

    def _store(self, model, x):
        self._model = model
        self.n_features_in_ = x.shape[1]
        return self


class _Transformer(_Estimator):
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def transform(self, X):
        return self._fitted().transform(_array(X))


class _Regressor:
    def predict(self, X):
        return self._fitted().predict(_array(X))

    def score(self, X, y, sample_weight=None):
        return metrics.r2_score(y, self.predict(X), sample_weight=sample_weight)


class _Classifier:
    @staticmethod
    def _labels(y):
        labels = np.asarray(y)
        if labels.ndim != 1:
            raise ValueError("Expected one label per row")
        if labels.dtype.kind == "f" and (
            not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all()
        ):
            raise ValueError("Expected finite, discrete class labels")
        classes, encoded = np.unique(labels, return_inverse=True)
        return classes, encoded.astype(np.uintp, copy=False)

    def predict(self, X):
        codes = self._fitted().predict(_array(X))
        return self.classes_[codes]

    def score(self, X, y):
        return metrics.accuracy_score(y, self.predict(X))
