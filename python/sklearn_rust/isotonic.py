"""Isotonic regression using the pool-adjacent-violators algorithm."""
import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _Regressor, _Transformer


class IsotonicRegression(_Regressor, _Transformer):
    """Fit a non-decreasing or non-increasing piecewise-linear function."""
    _params = ("y_min", "y_max", "increasing", "out_of_bounds")

    def __init__(self, *, y_min=None, y_max=None, increasing=True, out_of_bounds="nan"):
        self.y_min = y_min
        self.y_max = y_max
        self.increasing = increasing
        self.out_of_bounds = out_of_bounds

    def fit(self, X, y, sample_weight=None):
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

    def predict(self, T):
        t = np.asarray(T, dtype=np.float64)
        if t.ndim == 2 and t.shape[1] == 1:
            t = t[:, 0]
        elif t.ndim != 1:
            raise ValueError("Isotonic regression input T should be a 1d array")
        return self._fitted().predict(t)

    def transform(self, T):
        return self.predict(T)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Name the single response, independent of the input label."""
        self._fitted()
        return self._prefixed_names(None, 1)
