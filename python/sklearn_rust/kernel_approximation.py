"""Reproducible kernel approximations for dense and CSR observations."""
import warnings
from typing import Any, Generic, Literal, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _Transformer, _features, _input_names, _integer, _seed, _unpack
from ._row_types import _DenseOrCSR, _Rows

_Count = int | np.integer[Any]
_Real = float | np.floating[Any]
_Seed = _Count | np.random.RandomState | None
_Dense = NDArray[np.float32] | NDArray[np.float64]
_Output = TypeVar("_Output", bound=_Dense)
_Fit = TypeVar("_Fit", bound="_Map[Any]")
_Landmark = TypeVar("_Landmark", bound="Nystroem")
_Bands = TypeVar("_Bands", bound="AdditiveChi2Sampler")


def _map_input(X, width=None):
    x = X if hasattr(X, "shape") else np.asarray(X)
    if x.ndim != 2 or (width is not None and x.shape[1] != width):
        raise ValueError("Expected a matrix with matching feature count")
    return _features(x)


class _Map(_Transformer, Generic[_Output]):
    _single = False
    _n_features_out: int

    def fit(self: _Fit, X: _Rows, y: object = None) -> _Fit:
        rows: Any = X if hasattr(X, "shape") else np.asarray(X)
        model, attrs, single = self._fit_attributes(rows)
        self.__dict__.update(attrs)
        self._single = single
        self._n_features_out = getattr(self, "n_components", rows.shape[1])
        return self._store(model, rows)

    def _fit_attributes(self, X):
        model = self._fit_map(_features(X))
        return model, model.attributes(), False

    def fit_transform(self, X: _Rows, y: object = None) -> _Output:  # type: ignore[override]
        return self.fit(X, y).transform(X)

    def transform(self, X: _Rows) -> _Output:  # type: ignore[override]
        model = self._fitted()
        rows: Any = np.asarray(X) if self._single and not hasattr(X, "dtype") else X
        result = model.transform(_map_input(rows, self.n_features_in_))
        return result.astype(np.float32) if self._single and rows.dtype == np.float32 else result

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        self._fitted()
        return self._prefixed_names(input_features, self._n_features_out)


class Nystroem(_Map[_Dense]):
    """Learn a low-rank kernel map from a seeded sample of landmark rows.

    Float32 fits and queries preserve float32 output except for the Laplacian
    kernel, which uses float64 normalization and output.
    """
    _sparse_input = True
    _params = ("kernel", "gamma", "coef0", "degree", "n_components", "random_state")

    component_indices_: NDArray[np.intp]
    components_: _DenseOrCSR
    normalization_: _Dense

    def __init__(self, kernel: str = "rbf", *, gamma: _Real | None = None,
                 coef0: _Real | None = None, degree: _Count | None = None,
                 n_components: _Count = 100, random_state: _Seed = None) -> None:
        self.kernel = kernel
        self.gamma = gamma
        self.coef0 = coef0
        self.degree = degree
        self.n_components = n_components
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        if self.kernel != "laplacian":
            tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def fit(self: _Landmark, X: _Rows, y: object = None) -> _Landmark:
        x: Any = X.tocsr() if hasattr(X, "tocsr") else np.asarray(X)
        if not hasattr(x, "tocsr") and x.dtype != np.float32:
            x = np.asarray(x, dtype=np.float64)
        super().fit(x)
        self.component_indices_ = self.component_indices_.view(np.intp)
        self.components_ = x[self.component_indices_]
        self._n_features_out = len(self.component_indices_)
        if self._n_features_out < self.n_components:
            warnings.warn("n_components exceeds training size; using all rows", stacklevel=2)
        return self

    def _fit_attributes(self, X):
        single = X.dtype == np.float32 and self.kernel != "laplacian"
        x = _features(X)
        m = _integer(self.n_components, "n_components", 1)
        degree = 3 if self.degree is None else _integer(self.degree, "degree", 0)
        opts = (self.kernel, self.gamma, degree, 1. if self.coef0 is None else self.coef0)
        model = _native.Landmarks(x, m, _seed(self.random_state), opts, single)
        attrs = model.attributes()
        if single:
            attrs["normalization_"] = attrs["normalization_"].astype(np.float32)
        return model, attrs, single


class _Fourier(_Map[_Dense]):
    random_weights_: _Dense
    random_offset_: _Dense

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def _fit_attributes(self, X):
        single = getattr(X, "dtype", None) == np.float32
        model = self._fit_map(_features(X), single)
        attrs = model.attributes()
        if single:
            for key in ("random_weights_", "random_offset_"):
                attrs[key] = attrs[key].astype(np.float32)
        return model, attrs, single


class RBFSampler(_Fourier):
    """Random Fourier features for exp(-gamma * squared_distance)."""
    _sparse_input = True
    _params = ("gamma", "n_components", "random_state")

    def __init__(self, *, gamma: _Real | Literal["scale"] = 1., n_components: _Count = 100,
                 random_state: _Seed = None) -> None:
        self.gamma = gamma
        self.n_components = n_components
        self.random_state = random_state

    def _fit_map(self, x, single):
        m = _integer(self.n_components, "n_components", 1)
        if self.gamma is None or (isinstance(self.gamma, str) and self.gamma != "scale"):
            raise ValueError("Expected gamma='scale' or nonnegative gamma")
        gamma = None if self.gamma == "scale" else self.gamma
        return _native.FeatureMap.sample(x, m, _seed(self.random_state), gamma, None, single)


class SkewedChi2Sampler(_Fourier):
    """Random Fourier features in log(X + skewedness) coordinates."""
    _params = ("skewedness", "n_components", "random_state")

    def __init__(self, *, skewedness: _Real = 1., n_components: _Count = 100,
                 random_state: _Seed = None) -> None:
        self.skewedness = skewedness
        self.n_components = n_components
        self.random_state = random_state

    def _fit_map(self, x, single):
        m = _integer(self.n_components, "n_components", 1)
        if self.skewedness is None:
            raise ValueError("Expected a numeric skewedness")
        return _native.FeatureMap.sample(x, m, _seed(self.random_state), None, self.skewedness, single)


class PolynomialCountSketch(_Map[NDArray[np.float64]]):
    """Approximate a polynomial kernel by FFT convolution of signed hashes."""
    _sparse_input = True
    _params = ("gamma", "degree", "coef0", "n_components", "random_state")

    indexHash_: NDArray[np.uintp]
    bitHash_: NDArray[np.int64]

    def __init__(self, *, gamma: _Real = 1., degree: _Count = 2, coef0: _Real = 0.,
                 n_components: _Count = 100, random_state: _Seed = None) -> None:
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.n_components = n_components
        self.random_state = random_state

    def _fit_map(self, x):
        m = _integer(self.n_components, "n_components", 1)
        d = _integer(self.degree, "degree", 1)
        return _native.FeatureMap.polynomial(x, m, _seed(self.random_state), d, self.gamma, self.coef0)


class AdditiveChi2Sampler(_Transformer):
    """Map nonnegative coordinates to bands. Fit only records the input width."""
    _requires_fit = False
    _sparse_input = True
    _params = ("sample_steps", "sample_interval")

    def __init__(self, *, sample_steps: _Count = 2, sample_interval: _Real | None = None) -> None:
        self.sample_steps = sample_steps
        self.sample_interval = sample_interval

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.positive_only = True
        return tags

    def _map(self, x=None):
        steps = _integer(self.sample_steps, "sample_steps", 1)
        interval = self.sample_interval
        if interval is None:
            if steps > 3:
                raise ValueError("Provide sample_interval when sample_steps exceeds three")
            interval = (0.8, 0.5, 0.4)[steps-1]
        return _native.FeatureMap.histogram(x, steps, interval)

    def fit(self: _Bands, X: _Rows, y: object = None) -> _Bands:
        x = _map_input(X)
        self._map(x)
        return self._store(True, x)

    def fit_transform(self, X: _Rows, y: object = None) -> _DenseOrCSR:  # type: ignore[override]
        return self.fit(X, y).transform(X)

    def transform(self, X: _Rows) -> _DenseOrCSR:  # type: ignore[override]
        x = _map_input(X, getattr(self, "n_features_in_", None))
        return _unpack(self._map().transform(x))

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        self._fitted()
        input_features = _input_names(self.n_features_in_, input_features)
        bands = ["sqrt"] + [f"{f}{i}" for i in range(1, self.sample_steps) for f in ("cos", "sin")]
        return np.asarray([f"additivechi2sampler_{x}_{b}" for b in bands for x in input_features],
                          dtype=object)


class KernelCenterer(_Map[NDArray[np.float64]]):
    """Center training and test Gram matrices using the training mean."""
    _pairwise_input = True
    K_fit_rows_: NDArray[np.float64]
    K_fit_all_: float

    def _fit_map(self, x):
        return _native.FeatureMap.center(x)
