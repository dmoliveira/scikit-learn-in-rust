"""Paired latent projections. Rust owns the fitted factors and copies inputs on entry."""
from functools import cached_property
from typing import Any, Literal, TypeVar, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _Estimator, _integer, _real_array

_P = TypeVar("_P", bound="_Paired")
_Count = int | np.integer[Any]
_Matrix = NDArray[np.float64]
_Blocks = tuple[_Matrix, _Matrix]


def _block(values: ArrayLike, *, vector: bool = False) -> _Matrix:
    a = _real_array(values)
    if vector and a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError("Expected a matrix" + (" or target vector" if vector else ""))
    return a


class _Paired(_Estimator):
    _kind: str
    n_components: _Count
    scale: bool
    _y_mean: _Matrix
    x_weights_: _Matrix
    y_weights_: _Matrix

    def fit(self: _P, X: ArrayLike, y: ArrayLike) -> _P:
        x, target = _block(X), _real_array(y)
        settings = (_integer(self.n_components, "n_components", 1), self.scale,
                    _integer(getattr(self, "max_iter", 500), "max_iter", 1),
                    getattr(self, "tol", 1e-6))
        m = _native.Paired(x, _block(target, vector=True), self._kind, settings,
                           getattr(self, "algorithm", "nipals"))
        self.__dict__.update(m.attributes())
        if self._kind != "svd":
            self.intercept_ = self._y_mean
            self._predict_1d = target.ndim == 1
            for name in ("coef_", "x_scores_", "y_scores_"):
                self.__dict__.pop(name, None)
        return self._store(m, x)

    def fit_transform(self, X: ArrayLike, y: ArrayLike) -> _Blocks:
        return self.fit(X, y).transform(X, y)

    @overload
    def transform(self, X: ArrayLike, y: None = None, copy: bool = True) -> _Matrix: ...
    @overload
    def transform(self, X: ArrayLike, y: ArrayLike, copy: bool = True) -> _Blocks: ...
    def transform(self, X: ArrayLike, y: ArrayLike | None = None,
                  copy: bool = True) -> _Matrix | _Blocks:
        m = self._fitted()
        z = m.transform(_block(X), False)
        return z if y is None else (z, m.transform(_block(y, vector=True), True))

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        self._fitted()
        return self._prefixed_names(input_features, self.x_weights_.shape[1])


class PLSSVD(_Paired):
    """Find paired axes with a single cross-product SVD."""
    _kind = "svd"
    _params = ("n_components", "scale", "copy")

    def __init__(self, n_components: _Count = 2, *, scale: bool = True, copy: bool = True) -> None:
        self.n_components, self.scale, self.copy = n_components, scale, copy


class _Deflated(_Paired):
    _estimator_type = "regressor"
    _target_multi_output = True
    _params: tuple[str, ...] = ("n_components", "scale", "max_iter", "tol", "copy")
    n_iter_: list[int]
    x_loadings_: _Matrix
    y_loadings_: _Matrix
    x_rotations_: _Matrix
    y_rotations_: _Matrix

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.regressor_tags.poor_score = True
        return tags

    def __init__(self, n_components: _Count = 2, *, scale: bool = True, max_iter: _Count = 500,
                 tol: float = 1e-6, copy: bool = True) -> None:
        self.n_components, self.scale, self.copy = n_components, scale, copy
        self.max_iter, self.tol = max_iter, tol

    @cached_property
    def coef_(self) -> _Matrix:
        """Materialize targets × features only when requested."""
        return self._fitted().coefficients()

    @overload
    def inverse_transform(self, X: ArrayLike, y: None = None) -> _Matrix: ...
    @overload
    def inverse_transform(self, X: ArrayLike, y: ArrayLike) -> _Blocks: ...
    def inverse_transform(self, X: ArrayLike, y: ArrayLike | None = None) -> _Matrix | _Blocks:
        m = self._fitted()
        x = m.inverse(_block(X), False)
        return x if y is None else (x, m.inverse(_block(y), True))

    def predict(self, X: ArrayLike, copy: bool = True) -> _Matrix:
        pred = self._fitted().predict(_block(X))
        return pred.ravel() if self._predict_1d else pred

    def score(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        """Return mean R² over targets, weighting validation rows within each target."""
        m = self._fitted()
        w = None if sample_weight is None else _real_array(sample_weight)
        if w is not None and w.ndim != 1:
            raise ValueError("Expected one weight per validation row")
        return m.score(_block(X), _block(y, vector=True), w)


class PLSRegression(_Deflated):
    """Partial least squares with predictor-score deflation of both blocks."""
    _kind = "regression"

    @cached_property
    def x_scores_(self) -> _Matrix:
        return self._fitted().scores(False)

    @cached_property
    def y_scores_(self) -> _Matrix:
        return self._fitted().scores(True)


class CCA(_Deflated):
    """Mode-B canonical correlation analysis."""
    _kind = "cca"


class PLSCanonical(_Deflated):
    """Canonical partial least squares with power iteration or SVD."""
    _kind = "canonical"
    _params = _Deflated._params + ("algorithm",)

    def __init__(self, n_components: _Count = 2, *, scale: bool = True,
                 algorithm: Literal["nipals", "svd"] = "nipals", max_iter: _Count = 500,
                 tol: float = 1e-6, copy: bool = True) -> None:
        super().__init__(n_components, scale=scale, max_iter=max_iter, tol=tol, copy=copy)
        self.algorithm = algorithm
