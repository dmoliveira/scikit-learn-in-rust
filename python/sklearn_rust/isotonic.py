"""Isotonic regression using the pool-adjacent-violators algorithm."""
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _Regressor, _Transformer

_Isotonic = TypeVar("_Isotonic", bound="IsotonicRegression")
_Real = float | np.integer[Any] | np.floating[Any]


class IsotonicRegression(_Regressor, _Transformer):
    """Fit a non-decreasing or non-increasing piecewise-linear function."""
    _params = ("y_min", "y_max", "increasing", "out_of_bounds")
    increasing_: bool
    X_thresholds_: NDArray[np.float64]
    y_thresholds_: NDArray[np.float64]
    X_min_: float
    X_max_: float

    def __init__(self, *, y_min: _Real | None = None, y_max: _Real | None = None,
                 increasing: bool | np.bool_ | Literal["auto"] = True,
                 out_of_bounds: Literal["nan", "clip", "raise"] = "nan") -> None:
        self.y_min = y_min
        self.y_max = y_max
        self.increasing = increasing
        self.out_of_bounds = out_of_bounds

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.one_d_array = True
        tags.input_tags.two_d_array = False
        return tags

    if TYPE_CHECKING:
        def fit_transform(self, X: ArrayLike, y: ArrayLike, *,  # type: ignore[override]
                          sample_weight: ArrayLike | None = None) -> NDArray[np.float64]: ...

    def fit(self: _Isotonic, X: ArrayLike, y: ArrayLike,
            sample_weight: ArrayLike | None = None) -> _Isotonic:
        x = np.asarray(X, dtype=np.float64)
        if x.ndim == 2 and x.shape[1] == 1:
            x = x[:, 0]
        elif x.ndim != 1:
            raise ValueError("Isotonic regression input X should be a 1d array")
        inc = None if self.increasing == "auto" else bool(self.increasing)
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        model = _native.Isotonic(
            x, np.asarray(y, dtype=np.float64), inc, self.y_min, self.y_max, self.out_of_bounds, w
        )
        self._model = model
        self.increasing_ = model.increasing
        self.X_thresholds_ = model.x_thresholds()
        self.y_thresholds_ = model.y_thresholds()
        self.X_min_ = float(self.X_thresholds_[0])
        self.X_max_ = float(self.X_thresholds_[-1])
        return self

    def predict(self, T: ArrayLike) -> NDArray[np.float64]:
        t = np.asarray(T, dtype=np.float64)
        if t.ndim == 2 and t.shape[1] == 1:
            t = t[:, 0]
        elif t.ndim != 1:
            raise ValueError("Isotonic regression input T should be a 1d array")
        return self._fitted().predict(t)

    def transform(self, T: ArrayLike) -> NDArray[np.float64]:
        return self.predict(T)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Name the single response, independent of the input label."""
        self._fitted()
        return self._prefixed_names(None, 1)
