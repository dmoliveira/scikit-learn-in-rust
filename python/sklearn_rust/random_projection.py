"""Random linear maps with seeded generation and sparse multiplication in Rust."""
import warnings
from typing import Any, Generic, Literal, Sized, TypeVar

import numpy as np
from numpy.typing import NDArray

from . import _native
from ._base import _Transformer, _features, _integer, _seed, _unpack
from ._row_types import _CSR, _Rows

_Count = int | np.integer[Any]
_Real = float | np.floating[Any]
_Seed = _Count | np.random.RandomState | None
_Dense = NDArray[np.float32] | NDArray[np.float64]
_Output = TypeVar("_Output", bound=_Dense | _CSR)
_Fit = TypeVar("_Fit", bound="_Projection[Any]")


def johnson_lindenstrauss_min_dim(n_samples: _Count, *, eps: _Real = 0.1) -> int:
    """Conservative target dimension for a sample count and squared-distance tolerance."""
    return _native.jl_dimension(_integer(n_samples, "n_samples", 1), eps)


def _single_precision(X):
    dtype = getattr(X, "dtype", None)
    if dtype is None:
        dtype = np.asarray(X).dtype
    return dtype == np.float32


class _Projection(_Transformer, Generic[_Output]):
    n_components_: int
    inverse_components_: _Dense
    _model: Any
    _params: tuple[str, ...] = ("n_components", "eps", "compute_inverse_components", "random_state")
    _sparse = False
    dense_output = True
    _single = False

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def __init__(self, n_components: _Count | Literal["auto"] = "auto", *, eps: _Real = .1,
                 compute_inverse_components: bool = False, random_state: _Seed = None) -> None:
        self.n_components = n_components
        self.eps = eps
        self.compute_inverse_components = compute_inverse_components
        self.random_state = random_state

    def _fit(self, x, single):
        k = None if self.n_components == "auto" else _integer(self.n_components, "n_components", 1)
        density = None
        if self._sparse and self.density != "auto":
            if self.density is None:
                raise ValueError("Expected a density in (0, 1] or 'auto'")
            density = self.density
        if k is not None and k > x.shape[1]:
            warnings.warn("The projection increases the feature count", UserWarning, stacklevel=3)
        model = _native.RandomAxes(x, k, self.eps, _seed(self.random_state), self._sparse, density,
                                   single_precision=single)
        if self.compute_inverse_components:
            inverse = model.inverse_components()
            self.inverse_components_ = inverse.astype(np.float32) if single else inverse
        else:
            self.__dict__.pop("inverse_components_", None)
        self._single = single
        self.n_components_, density = model.dimensions()
        if self._sparse:
            self.density_ = density
        return self._store(model, x)

    @property
    def components_(self) -> _Output:
        if not hasattr(self, "_model"):
            raise AttributeError("Call fit before reading components_")
        result = _unpack(self._model.components())
        return result.astype(np.float32) if self._single else result

    def fit(self: _Fit, X: _Rows, y: object = None) -> _Fit:
        return self._fit(_features(X), _single_precision(X))

    def fit_transform(self, X: _Rows, y: object = None) -> _Output:  # type: ignore[override]
        x = _features(X)
        self._fit(x, _single_precision(X))
        return self._output(self._model.transform(x, self.dense_output), X)

    def _output(self, result, X):
        values = _unpack(result)
        if self._single and _single_precision(X):
            return values.astype(np.float32)
        return values

    def transform(self, X: _Rows) -> _Output:  # type: ignore[override]
        return self._output(self._fitted().transform(_features(X), self.dense_output), X)

    def inverse_transform(self, X: _Rows) -> _Dense:
        return self._output(self._fitted().inverse_transform(_features(X)), X)

    def get_feature_names_out(self, input_features: Sized | None = None) -> NDArray[np.object_]:
        self._fitted()
        if input_features is not None and len(input_features) != self.n_features_in_:
            raise ValueError("Expected one name per feature")
        prefix = type(self).__name__.lower()
        return np.asarray([f"{prefix}{i}" for i in range(self.n_components_)], dtype=object)


class GaussianRandomProjection(_Projection[_Dense]):
    """Reduce feature count using Gaussian axes scaled by the target dimension."""
    _sparse_input = True


class SparseRandomProjection(_Projection[_Dense | _CSR]):
    """Signed sparse random map. CSR inputs retain sparse output for density < 1."""
    _sparse_input = True
    _params = _Projection._params + ("density", "dense_output")
    _sparse = True
    density_: float

    def __init__(self, n_components: _Count | Literal["auto"] = "auto", *,
                 density: _Real | Literal["auto"] = "auto", eps: _Real = .1,
                 dense_output: bool = False, compute_inverse_components: bool = False,
                 random_state: _Seed = None) -> None:
        super().__init__(n_components, eps=eps, compute_inverse_components=compute_inverse_components,
                         random_state=random_state)
        self.density, self.dense_output = density, dense_output
