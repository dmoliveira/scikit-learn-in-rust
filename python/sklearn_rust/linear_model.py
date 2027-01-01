"""Linear regression and classification with dense or sparse prediction."""
import warnings
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (_array, _class_factors, _Classifier, _Estimator, _features, _integer,
                    _label_array, _parallel_limit, _prepared_input, _real_array, _Regressor, _responses, _seed,
                    _weight_vector)
from ._row_types import _Rows
from ._stochastic import Perceptron, SGDClassifier, SGDOneClassSVM, SGDRegressor
from .model_selection import _native_cv, _PROBABILITY_LOSSES, _ranking_score, _RANKING_METRICS

_L = TypeVar("_L", bound="_Linear")
_LeastSquares = TypeVar("_LeastSquares", bound="LinearRegression")
_Huber = TypeVar("_Huber", bound="HuberRegressor")
_Quantile = TypeVar("_Quantile", bound="QuantileRegressor")
_Consensus = TypeVar("_Consensus", bound="RANSACRegressor")
_TheilSen = TypeVar("_TheilSen", bound="TheilSenRegressor")
_R = TypeVar("_R", bound="Ridge")
_RidgeCV = TypeVar("_RidgeCV", bound="RidgeCV")
_Bayes = TypeVar("_Bayes", bound="BayesianRidge")
_ARD = TypeVar("_ARD", bound="ARDRegression")
_GLM = TypeVar("_GLM", bound="_Generalized")
_Net = TypeVar("_Net", bound="ElasticNet")
_NetCV = TypeVar("_NetCV", bound="ElasticNetCV")
_Pursuit = TypeVar("_Pursuit", bound="OrthogonalMatchingPursuit")
_PursuitCV = TypeVar("_PursuitCV", bound="OrthogonalMatchingPursuitCV")
_Path = TypeVar("_Path", bound="_Angle")
_PathCV = TypeVar("_PathCV", bound="LarsCV")
_PathIC = TypeVar("_PathIC", bound="LassoLarsIC")
_Margin = TypeVar("_Margin", bound="RidgeClassifier")
_MarginCV = TypeVar("_MarginCV", bound="RidgeClassifierCV")
_Logit = TypeVar("_Logit", bound="LogisticRegression")
_LogitCV = TypeVar("_LogitCV", bound="LogisticRegressionCV")

# Dense query blocks target 4 MiB of owned float64 input before alignment.
_QUERY_VALUES = 1 << 19


class _Linear(_Regressor, _Estimator):
    coef_: NDArray[np.float64]
    intercept_: float | NDArray[np.float64]

    def _linear(self: _L, model: Any, x: Any) -> _L:
        weights, self.intercept_ = model.parameters()
        self.coef_ = np.asarray(weights)
        return self._store(model, x)

    def predict(self, X: Any) -> NDArray[np.float64]:
        model = self._fitted()
        x = _prepared_input(X, self.n_features_in_) if isinstance(X, _native.Input) else _features(X)
        return cast(NDArray[np.float64], model.predict(x))


class LinearRegression(_Linear):
    """Weighted least squares via dense SVD, nonnegative QR or sparse LSQR.

    ``positive=True`` constrains the slopes only and requires dense training
    data. ``tol`` controls the unconstrained SVD and LSQR solvers.
    """
    positive = False  # Wrappers saved before the option was introduced.
    _target_multi_output = True
    _sparse_input = property(lambda self: not self.positive)
    _params = ("fit_intercept", "tol", "positive")

    def __init__(self, *, fit_intercept: bool = True, tol: float = 1e-6, positive: bool = False) -> None:
        self.fit_intercept, self.tol = fit_intercept, tol
        self.positive = positive

    def fit(self: _LeastSquares, X: _Rows, y: ArrayLike,
            sample_weight: ArrayLike | None = None) -> _LeastSquares:
        if not isinstance(self.positive, (bool, np.bool_)):
            raise ValueError("positive must be boolean")
        if self.positive and hasattr(X, "tocsr"):
            raise TypeError("positive=True requires dense training data")
        x = _features(X)
        targets, single = _responses(y)
        w = _weight_vector(sample_weight, len(targets))
        settings = self.fit_intercept, self.tol, bool(self.positive)
        return self._linear(_native.least_squares(x, targets, single, settings, w), x)


class HuberRegressor(_Linear):
    """Huber regression with an estimated noise scale and bounded residual influence.

    Positive scalar weights multiply the data loss, leaving ``alpha``
    unchanged. A weight vector must be nonnegative with positive mass.
    """
    _sparse_input = True
    _params = ("epsilon", "max_iter", "alpha", "warm_start", "fit_intercept", "tol")

    outliers_: NDArray[np.bool_]

    def __init__(self, *, epsilon: float = 1.35, max_iter: int = 100, alpha: float = .0001,
                 warm_start: bool = False, fit_intercept: bool = True, tol: float = 1e-5) -> None:
        self.epsilon, self.max_iter, self.alpha = epsilon, max_iter, alpha
        self.warm_start, self.fit_intercept, self.tol = warm_start, fit_intercept, tol

    def fit(self: _Huber, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _Huber:
        x = _features(X)
        previous = getattr(self, "_model", None) if self.warm_start else None
        settings = (self.epsilon, self.alpha, self.fit_intercept, _integer(self.max_iter, "max_iter", 1), self.tol)
        w = _weight_vector(sample_weight, x.shape[0])
        result = _native.huber(x, _targets(y, single=True)[0], settings, w, previous)
        # Warnings can raise. Keep the diagnostics with the accepted model.
        if not result[4] and result[3] == self.max_iter:
            warnings.warn("Huber regression reached max_iter", RuntimeWarning, stacklevel=2)
        (model, self.scale_, self.outliers_, self.n_iter_, self.converged_,
         self.gradient_norm_, self.loss_) = result
        return self._linear(model, x)


class QuantileRegressor(_Linear):
    """Minimize weighted pinball loss with an L1 penalty on slopes."""
    _sparse_input = True
    _params = ("quantile", "alpha", "fit_intercept", "max_iter", "tol")

    def __init__(self, *, quantile: float = .5, alpha: float = 1., fit_intercept: bool = True,
                 max_iter: int = 10000, tol: float = 1e-10) -> None:
        self.quantile, self.alpha, self.fit_intercept = quantile, alpha, fit_intercept
        self.max_iter, self.tol = max_iter, tol

    def fit(self: _Quantile, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _Quantile:
        x = _features(X)
        settings = (self.quantile, self.alpha, self.fit_intercept, _integer(self.max_iter, "max_iter", 1), self.tol)
        w = None if sample_weight is None else _array(sample_weight)
        result = _native.quantile_regression(x, _targets(y, single=True)[0], settings, w)
        if not result[2]:
            warnings.warn("Quantile regression reached max_iter", RuntimeWarning, stacklevel=2)
        model, self.n_iter_, self.converged_, self.objective_, self.dual_, self.max_violation_ = result
        return self._linear(model, x)


class RANSACRegressor(_Regressor, _Estimator):
    """Random sample consensus with a weighted linear least-squares estimator."""
    _sparse_input = True
    _target_multi_output = True
    _params = ("estimator", "min_samples", "residual_threshold", "max_trials", "max_skips",
               "stop_n_inliers", "stop_score", "stop_probability", "loss", "random_state")

    inlier_mask_: NDArray[np.bool_]
    estimator_: LinearRegression

    def __init__(self, estimator: LinearRegression | None = None, *, min_samples: float | None = None,
                 residual_threshold: float | None = None, max_trials: int = 100, max_skips: float = np.inf,
                 stop_n_inliers: float = np.inf, stop_score: float = np.inf, stop_probability: float = .99,
                 loss: str = "absolute_error", random_state: int | np.random.RandomState | None = None) -> None:
        self.estimator, self.min_samples = estimator, min_samples
        self.residual_threshold, self.max_trials, self.max_skips = residual_threshold, max_trials, max_skips
        self.stop_n_inliers, self.stop_score = stop_n_inliers, stop_score
        self.stop_probability, self.loss, self.random_state = stop_probability, loss, random_state

    def fit(self: _Consensus, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _Consensus:
        if self.estimator is not None and type(self.estimator) is not LinearRegression:
            raise ValueError("The native RANSAC estimator must be LinearRegression")
        if self.loss not in ("absolute_error", "squared_error"):
            raise ValueError("Unknown residual loss")
        x = _features(X)
        targets, single = _responses(y)
        estimator = LinearRegression() if self.estimator is None else LinearRegression(**self.estimator.get_params())
        k = self.min_samples
        if k is not None:
            k = int(np.ceil(x.shape[0] * k)) if 0 < k < 1 else _integer(k, "min_samples", 1)
        sampling = (k, self.residual_threshold, self.loss == "squared_error",
                    estimator.fit_intercept, estimator.tol, _seed(self.random_state))
        stopping = (_integer(self.max_trials, "max_trials", 1),
                    None if self.max_skips == np.inf else _integer(self.max_skips, "max_skips", 0),
                    None if self.stop_n_inliers == np.inf else _integer(self.stop_n_inliers, "stop_n_inliers", 0),
                    self.stop_score, self.stop_probability)
        w = None if sample_weight is None else _array(sample_weight)
        result = _native.ransac(x, targets, single, sampling, stopping, w)
        (model, self.inlier_mask_, self.residual_threshold_, self.n_trials_,
         self.n_skips_no_inliers_, self.n_skips_invalid_data_) = result
        self.n_skips_invalid_model_ = 0
        self.estimator_ = estimator._linear(model, x)
        return self._store(self.estimator_, x)

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().predict(X)


class TheilSenRegressor(_Linear):
    """Spatial median of exhaustive or reproducibly sampled least-squares solutions."""
    _params = ("fit_intercept", "max_subpopulation", "n_subsamples", "max_iter", "tol", "random_state")

    def __init__(self, *, fit_intercept: bool = True, max_subpopulation: float = 1e4,
                 n_subsamples: int | None = None, max_iter: int = 300, tol: float = 1e-3,
                 random_state: int | np.random.RandomState | None = None) -> None:
        self.fit_intercept, self.max_subpopulation = fit_intercept, max_subpopulation
        self.n_subsamples, self.max_iter, self.tol = n_subsamples, max_iter, tol
        self.random_state = random_state

    def fit(self: _TheilSen, X: ArrayLike, y: ArrayLike) -> _TheilSen:
        x = _array(X)
        if not np.isfinite(self.max_subpopulation) or self.max_subpopulation < 1:
            raise ValueError("max_subpopulation must be at least one")
        k = None if self.n_subsamples is None else _integer(self.n_subsamples, "n_subsamples", 1)
        options = (self.fit_intercept, k, _integer(self.max_iter, "max_iter", 1), self.tol)
        result = _native.theil_sen(x, _targets(y, single=True)[0], int(self.max_subpopulation),
                                   _seed(self.random_state), options)
        model, self.n_subpopulation_, self.breakdown_, self.n_iter_, self.converged_ = result
        if not self.converged_:
            warnings.warn("Spatial median reached max_iter", RuntimeWarning, stacklevel=2)
        return self._linear(model, x)


class Ridge(_Linear):
    """Weighted ridge; dense single-output batches also support partial_fit."""
    _sparse_input = True
    _target_multi_output = True
    _params = ("alpha", "fit_intercept")

    def __init__(self, alpha: float = 1.0, *, fit_intercept: bool = True) -> None:
        self.alpha, self.fit_intercept = alpha, fit_intercept

    def fit(self: _R, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _R:
        targets, single = _responses(y)
        if single and self.fit_intercept and self.alpha > 0 and sample_weight is None and not hasattr(X, "tocsr"):
            x = _array(X)
            if x.ndim == 2 and x.shape[1] <= max(256, x.shape[0]):
                return self._start(x, targets[:, 0])
        x = _features(X)
        w = None if sample_weight is None else _array(sample_weight)
        model = _native.ridge(x, targets, single, self.alpha, self.fit_intercept, w)
        self._stats = None
        return self._linear(model, x)

    def _start(self: _R, x: NDArray[np.float64], y: NDArray[np.float64]) -> _R:
        stats = _native.NormalEquations(x, y)
        model = stats.solve(self.alpha)
        self._stats = stats
        return self._linear(model, x)

    def partial_fit(self: _R, X: ArrayLike, y: ArrayLike) -> _R:
        if not np.isfinite(self.alpha) or self.alpha <= 0 or not self.fit_intercept:
            raise ValueError("Streaming ridge requires positive finite alpha and an intercept")
        target = _array(y)
        if hasattr(X, "tocsr") or target.ndim != 1:
            raise ValueError("Streaming ridge requires dense data and a target vector")
        x = _array(X)
        if not hasattr(self, "_model"):
            return self._start(x, target)
        if self._stats is None:
            raise ValueError("Start a new estimator with partial_fit to retain streaming statistics")
        model = self._stats.update_and_solve(x, target, self.alpha)
        return self._linear(model, x)


def _cv_features(design, cv, weights, *, targets=None, ridge_outputs=None):
    """Reject bad data before calling a splitter or taking its first pair."""
    if cv is not None and not isinstance(cv, Integral):
        # Rust validates integer plans and leave-one-out internally. CSR
        # construction checks stored values even for external plans.
        if ridge_outputs is not None:
            # Mirror the native coefficient and damped LSQR limits before
            # consuming a one-shot splitter, including the final refit.
            n, p = design.shape
            limit = np.iinfo(np.intp).max // np.dtype(np.float64).itemsize
            if p > limit // ridge_outputs or (hasattr(design, "tocsr") and n > limit - p):
                raise ValueError("too many features for least squares")
        if not hasattr(design, "tocsr"):
            design = _array(design)
            if not np.isfinite(design.min()) or not np.isfinite(design.max()):
                raise ValueError("Expected finite features without NaN or infinity")
        if targets is not None and (not np.isfinite(targets.min()) or not np.isfinite(targets.max())):
            raise ValueError("Expected finite targets without NaN or infinity")
        if weights is not None and (not np.isfinite(weights).all() or
                                    weights.min() < 0 or not weights.any()):
            raise ValueError("Expected finite nonnegative weights with positive mass")
    return _features(design)


class _RidgeGrid:
    def _grid(self, X, y, groups, *, alpha_per_target=False):
        alphas = _real_array(self.alphas)
        if alphas.ndim != 1:
            raise ValueError("Expected a vector of penalties")
        if not alphas.size or not np.isfinite(alphas).all() or alphas.min() < 0:
            raise ValueError("Expected finite nonnegative penalties")
        for name, value in (("fit_intercept", self.fit_intercept),
                            ("store_cv_results", self.store_cv_results),
                            ("alpha_per_target", alpha_per_target)):
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be boolean")
        if self.cv is not None and (self.store_cv_results or alpha_per_target):
            raise ValueError("Storing deleted errors and per-target selection require leave-one-out")
        cv = _native_cv(self.cv, X, y, groups, default=None)
        return alphas.tolist(), self.fit_intercept, cv, self.store_cv_results

    def _results(self, results, single=False):
        alpha, best, self.scores_, errors = results
        self.alpha_ = alpha.item() if alpha.size == 1 else alpha
        self.best_score_ = best.item() if best.size == 1 else best
        if errors is None:
            self.__dict__.pop("cv_results_", None)
        else:
            self.cv_results_ = errors[:, 0, :] if single else errors


class RidgeCV(_RidgeGrid, _Linear):
    """Select by exact leave-one-out error (cv=None) or mean validation R²."""
    _sparse_input = True
    _params = ("alphas", "fit_intercept", "cv", "store_cv_results", "alpha_per_target")

    def __init__(self, alphas: ArrayLike = (.1, 1., 10.), *, fit_intercept: bool = True, cv: Any = None,
                 store_cv_results: bool = False, alpha_per_target: bool = False) -> None:
        self.alphas, self.fit_intercept, self.cv = alphas, fit_intercept, cv
        self.store_cv_results, self.alpha_per_target = store_cv_results, alpha_per_target

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        return tags

    def fit(self: _RidgeCV, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None,
            *, groups: ArrayLike | None = None) -> _RidgeCV:
        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None")
        design = self._checked_matrix(X)
        if design.shape[0] < 2:
            raise ValueError("RidgeCV needs at least two samples, got one sample")
        targets, single = _responses(_real_array(y))
        if len(targets) != design.shape[0]:
            raise ValueError("Expected one target row per sample")
        w = _linear_sample_weight(sample_weight, len(targets))
        x = _cv_features(design, self.cv, w, targets=targets, ridge_outputs=targets.shape[1])
        grid = self._grid(X, y, groups, alpha_per_target=self.alpha_per_target)
        model, results = _native.ridge_cv(x, targets, single, grid, self.alpha_per_target, w)
        self._results(results, single)
        return self._linear(model, x)

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().predict(_features(self._checked_matrix(X, self.n_features_in_)))


def _linear_labels(y):
    """A single-column table is a label vector, never a multi-target fit."""
    labels = _label_array(y)
    if labels.ndim == 2 and labels.shape[1] == 1:
        try:
            from sklearn.exceptions import DataConversionWarning  # type: ignore[import-untyped]
        except ImportError:
            DataConversionWarning = UserWarning
        warnings.warn("A column-vector y was passed when a 1d array was expected; "
                      "use y.ravel() for a single target.", DataConversionWarning, stacklevel=3)
        labels = labels[:, 0]
    return _Classifier._labels(labels)


def _linear_sample_weight(sample_weight, rows):
    if sample_weight is not None and not isinstance(sample_weight, Real):
        sample_weight = _real_array(sample_weight)
    w = _weight_vector(sample_weight, rows)
    if w is not None and w.shape != (rows,):
        raise ValueError("Expected one sample weight per row")
    return w


def _linear_weights(classes, codes, class_weight, sample_weight):
    w = _linear_sample_weight(sample_weight, len(codes))
    if isinstance(class_weight, dict):
        factors = _real_array(_class_factors(classes, class_weight))
        if factors.shape != classes.shape:
            raise ValueError("Expected one class_weight per class")
        factors = factors[codes]
        w = factors if w is None else w * factors
    elif class_weight not in (None, "balanced"):
        raise ValueError("Expected None, 'balanced' or a class-weight dictionary")
    return w


class _LinearClassifier(_Classifier):
    _sparse_input = True
    classes_: NDArray[Any]
    coef_: NDArray[np.float64]
    intercept_: NDArray[np.float64]

    if TYPE_CHECKING:
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...

    def _query_rows(self, x):
        """Preferred block length and minimum rows in the final block."""
        return max(1, _QUERY_VALUES // x.shape[1]), 1

    def _query(self, X, respond, *args):
        if isinstance(X, _native.Input):
            return respond(_prepared_input(X, self.n_features_in_), *args)
        x = self._checked_matrix(X, self.n_features_in_)
        if hasattr(x, "tocsr") or x.size <= _QUERY_VALUES:
            return respond(_features(x), *args)
        n = len(x)
        batch, tail = self._query_rows(x)
        if n < batch + tail:
            return respond(_features(x), *args)
        # Convert one block at a time, including for non-float64 inputs.
        # The native call releases the GIL only after taking its own copy.
        first = respond(_features(x[:batch]), *args)
        result = np.empty((n, *first.shape[1:]), dtype=first.dtype)
        result[:batch] = first
        del first
        i = batch
        while i < n:
            end = i + batch if i + batch + tail <= n else n
            result[i:end] = respond(_features(x[i:end]), *args)
            i = end
        return result

    def predict(self, X: _Rows) -> NDArray[Any]:
        codes = self._query(X, self._fitted().predict)
        return self.classes_[codes]


class _RidgeLabels(_LinearClassifier):
    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_label = True
        return tags

    def _query_rows(self, x):
        n, p = x.shape
        k = len(self.classes_)
        # For narrow rows the extra calls can cost more than the copy.
        if p < 256 or not x.flags.c_contiguous or n * max(p, k) > 2**31 - 1:
            return n, 1
        # Keep every block eligible for gemm_scores (256 rows and 2**21
        # products) to avoid rounding changes on near ties. Only three
        # classes need a larger target; binary scoring uses a single margin.
        values = 2 * _QUERY_VALUES if k == 3 else _QUERY_VALUES
        batch = ((values - 1) // (256 * p) + 1) * 256
        return batch, batch

    def _training(self, X, y, sample_weight):
        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None")
        design = self._checked_matrix(X)
        target = _label_array(y)
        if target.ndim == 2 and target.shape[1] > 1:
            if (len(target) != design.shape[0] or target.dtype.kind not in "biuf"
                    or not np.all((target == 0) | (target == 1))):
                raise ValueError("Expected one label or a row of binary indicators per sample")
            if self.class_weight not in (None, "balanced"):
                raise ValueError("For multilabel classification use None or 'balanced' for class_weight")
            w = _linear_sample_weight(sample_weight, len(target))
            codes = target.astype(np.uintp, copy=False)
            return design, np.arange(target.shape[1]), codes, w
        classes, codes = _linear_labels(target)
        if len(codes) != design.shape[0]:
            raise ValueError("Expected one label per row")
        if len(classes) < 2:
            raise ValueError("Ridge classification requires at least two classes; got only one class")
        w = _linear_weights(classes, codes, self.class_weight, sample_weight)
        return design, classes, codes, w

    def _store_margins(self, model, x, classes):
        self.classes_ = classes
        self.coef_, self.intercept_ = model.weights(), model.intercept()
        return self._store(model, x)

    def decision_function(self, X: _Rows) -> NDArray[np.float64]:
        scores = self._query(X, self._fitted().decision)
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict(self, X: _Rows) -> NDArray[Any]:
        model = self._fitted()
        codes = self._query(X, model.predict)
        if isinstance(model, _native.MultilabelMargins):
            return codes.view(np.intp)
        return self.classes_[codes]

    def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        """Weighted accuracy for class labels or whole rows of indicators."""
        from .metrics import accuracy_score
        prediction = self.predict(X)
        if prediction.ndim == 1:
            return accuracy_score(y, prediction, sample_weight=sample_weight)
        target = _label_array(y)
        if (target.shape != prediction.shape or target.dtype.kind not in "biuf"
                or not np.all((target == 0) | (target == 1))):
            raise ValueError("Expected matching binary indicator matrices")
        matches = np.all(target == prediction, axis=1)
        return accuracy_score(np.ones_like(matches), matches, sample_weight=sample_weight)


class RidgeClassifier(_RidgeLabels):
    """Ridge on signed binary, one-vs-rest or multilabel indicator targets."""
    _params = ("alpha", "fit_intercept", "class_weight")

    def __init__(self, alpha: float = 1., *, fit_intercept: bool = True,
                 class_weight: dict[Any, float] | Literal["balanced"] | None = None) -> None:
        self.alpha, self.fit_intercept, self.class_weight = alpha, fit_intercept, class_weight

    def fit(self: _Margin, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _Margin:
        design, classes, codes, w = self._training(X, y, sample_weight)
        x = _features(design)
        margins = _native.MultilabelMargins if codes.ndim == 2 else _native.Margins
        model = margins(x, codes, self.alpha, self.fit_intercept, self.class_weight == "balanced", w)
        return self._store_margins(model, x, classes)


class RidgeClassifierCV(_RidgeGrid, _RidgeLabels):
    """Select by deleted squared margin error or mean validation accuracy."""
    alpha_: float
    best_score_: float
    scores_: NDArray[np.float64]
    cv_results_: NDArray[np.float64]  # Only when storing leave-one-out errors.
    _params = ("alphas", "fit_intercept", "cv", "class_weight", "store_cv_results")

    def __init__(self, alphas: ArrayLike = (.1, 1., 10.), *, fit_intercept: bool = True,
                 cv: Any = None, class_weight: dict[Any, float] | Literal["balanced"] | None = None,
                 store_cv_results: bool = False) -> None:
        self.alphas, self.fit_intercept, self.cv = alphas, fit_intercept, cv
        self.class_weight, self.store_cv_results = class_weight, store_cv_results

    def fit(self: _MarginCV, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None,
            *, groups: ArrayLike | None = None) -> _MarginCV:
        design, classes, codes, w = self._training(X, y, sample_weight)
        outputs = 1 if codes.ndim == 1 and len(classes) == 2 else len(classes)
        x = _cv_features(design, self.cv, w, ridge_outputs=outputs)
        grid = self._grid(X, y, groups)
        margins = _native.MultilabelMargins if codes.ndim == 2 else _native.Margins
        model, results = margins.select(x, codes, grid, self.class_weight == "balanced", w)
        self._results(results)
        return self._store_margins(model, x, classes)


_MeanAndStd = tuple[NDArray[np.float64], NDArray[np.float64]]


class _Bayesian(_Regressor, _Estimator):
    coef_: NDArray[np.float64]
    intercept_: float
    scores_: NDArray[np.float64]
    _params: tuple[str, ...] = (
        "max_iter", "tol", "alpha_1", "alpha_2", "lambda_1", "lambda_2", "compute_score", "fit_intercept",
    )

    def __init__(self, max_iter, tol, alpha_1, alpha_2, lambda_1, lambda_2,
                 compute_score, fit_intercept):
        self.max_iter, self.tol = max_iter, tol
        self.alpha_1, self.alpha_2 = alpha_1, alpha_2
        self.lambda_1, self.lambda_2 = lambda_1, lambda_2
        self.compute_score, self.fit_intercept = compute_score, fit_intercept

    def _fit(self, X, y, init, weights=None):
        x = _array(X)
        settings = (_integer(self.max_iter, "max_iter", 1), self.tol, self.fit_intercept, self.compute_score)
        priors = (self.alpha_1, self.alpha_2, self.lambda_1, self.lambda_2)
        w = None if weights is None else _array(weights)
        model = _native.Posterior(x, _array(y), settings, priors, init, w)
        coef, self.intercept_, offset = model.parameters()
        self.coef_, self.X_offset_ = np.asarray(coef), np.asarray(offset)
        self.X_scale_ = np.ones(x.shape[1])
        self.alpha_, penalty, self.n_iter_, scores = model.diagnostics()
        self.lambda_ = penalty[0] if init[2] is None else np.asarray(penalty)
        self.scores_ = np.asarray(scores)
        return self._store(model, x)

    @property
    def sigma_(self) -> NDArray[np.float64]:
        """Materialize the active covariance only when requested."""
        if not hasattr(self, "_model"):
            raise AttributeError("Call fit before reading sigma_")
        return self._model.covariance()

    @overload
    def predict(self, X: ArrayLike, return_std: Literal[False] = False) -> NDArray[np.float64]: ...

    @overload
    def predict(self, X: ArrayLike, return_std: Literal[True]) -> _MeanAndStd: ...

    @overload
    def predict(self, X: ArrayLike, return_std: bool) -> NDArray[np.float64] | _MeanAndStd: ...

    def predict(self, X: ArrayLike, return_std: bool = False) -> NDArray[np.float64] | _MeanAndStd:
        mean, std = self._fitted().predict(_array(X), return_std)
        return (mean, std) if return_std else mean


class BayesianRidge(_Bayesian):
    """Learn one regularizer and estimate observation and coefficient uncertainty."""
    _params = _Bayesian._params + ("alpha_init", "lambda_init")

    lambda_: float

    def __init__(self, *, max_iter: int = 300, tol: float = 1e-3, alpha_1: float = 1e-6,
                 alpha_2: float = 1e-6, lambda_1: float = 1e-6, lambda_2: float = 1e-6,
                 alpha_init: float | None = None, lambda_init: float | None = None,
                 compute_score: bool = False, fit_intercept: bool = True) -> None:
        super().__init__(max_iter, tol, alpha_1, alpha_2, lambda_1, lambda_2, compute_score, fit_intercept)
        self.alpha_init, self.lambda_init = alpha_init, lambda_init

    def fit(self: _Bayes, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _Bayes:
        return self._fit(X, y, (self.alpha_init, self.lambda_init, None), sample_weight)


class ARDRegression(_Bayesian):
    """Learn and prune per-feature precisions by automatic relevance determination."""
    _params = _Bayesian._params + ("threshold_lambda",)

    lambda_: NDArray[np.float64]

    def __init__(self, *, max_iter: int = 300, tol: float = 1e-3, alpha_1: float = 1e-6,
                 alpha_2: float = 1e-6, lambda_1: float = 1e-6, lambda_2: float = 1e-6,
                 threshold_lambda: float = 1e4, compute_score: bool = False, fit_intercept: bool = True) -> None:
        super().__init__(max_iter, tol, alpha_1, alpha_2, lambda_1, lambda_2, compute_score, fit_intercept)
        self.threshold_lambda = threshold_lambda

    def fit(self: _ARD, X: ArrayLike, y: ArrayLike) -> _ARD:
        if self.threshold_lambda is None:
            raise ValueError("threshold_lambda must be nonnegative")
        return self._fit(X, y, (None, None, self.threshold_lambda))


class _Generalized(_Linear):
    _params: tuple[str, ...] = ("alpha", "l1_ratio", "fit_intercept", "solver", "max_iter", "tol", "warm_start")
    link = "log"
    power: float

    def __init__(self, *, alpha: float = 1., l1_ratio: float = 0., fit_intercept: bool = True,
                 solver: str = "auto", max_iter: int = 100, tol: float = 1e-4, warm_start: bool = False) -> None:
        self.alpha, self.l1_ratio = alpha, l1_ratio
        self.fit_intercept, self.solver = fit_intercept, solver
        self.max_iter, self.tol, self.warm_start = max_iter, tol, warm_start

    @staticmethod
    def _weights(value, rows):
        # A constant cancels in the weighted average, including for D².
        if isinstance(value, Real):
            if not np.isfinite(float(value)) or value == 0:
                raise ValueError("Expected a finite nonzero sample weight")
            return None
        return _weight_vector(value, rows)

    def fit(self: _GLM, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _GLM:
        if self.solver not in ("auto", "lbfgs") or (self.solver == "lbfgs" and self.l1_ratio):
            raise ValueError("Use solver='auto' for elastic net or 'lbfgs' for L2 only")
        x = _features(X)
        w = self._weights(sample_weight, x.shape[0])
        previous = getattr(self, "_model", None) if self.warm_start else None
        settings = (self.alpha, self.l1_ratio, self.fit_intercept,
                    _integer(self.max_iter, "max_iter", 1), self.tol)
        model = _native.Glm(x, _array(y), (self.power, self.link), settings, w, previous)
        steps, converged, gradient, loss = model.diagnostics()
        if not converged:
            warnings.warn(f"Stopped after {steps} steps with gradient norm {gradient:.3g}",
                          RuntimeWarning, stacklevel=2)
        self.solver_ = "owl-qn" if self.alpha * self.l1_ratio else "lbfgs"
        self.n_iter_, self.converged_ = steps, converged
        self.gradient_norm_, self.loss_ = gradient, loss
        return self._linear(model, x)

    def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        """Weighted fraction of deviance explained (D²)."""
        x = _features(X)
        return self._fitted().score(x, _array(y), self._weights(sample_weight, x.shape[0]))


class PoissonRegressor(_Generalized):
    """Log-link regression for counts and rates, with optional exposure weights."""
    _sparse_input = True
    _target_positive_only = True
    power = 1.


class GammaRegressor(_Generalized):
    """Log-link regression for positive, continuous targets."""
    _sparse_input = True
    _target_positive_only = True
    power = 2.


class TweedieRegressor(_Generalized):
    """Elastic-net GLM. Automatic link is log for positive powers, identity otherwise."""
    _sparse_input = True
    _params = _Generalized._params + ("power", "link")

    def __init__(self, *, power: float = 0., alpha: float = 1., l1_ratio: float = 0.,
                 fit_intercept: bool = True, link: str = "auto", solver: str = "auto",
                 max_iter: int = 100, tol: float = 1e-4, warm_start: bool = False) -> None:
        super().__init__(alpha=alpha, l1_ratio=l1_ratio, fit_intercept=fit_intercept, solver=solver,
                         max_iter=max_iter, tol=tol, warm_start=warm_start)
        self.power, self.link = power, link


_Seed = int | np.integer[Any] | np.random.RandomState | None
_Selection = Literal["cyclic", "random"]


class _Coordinate(_Linear):
    # Defaults also apply to wrappers saved before feature order was configurable.
    selection: _Selection = "cyclic"
    random_state: _Seed = None
    _joint = False
    _independent = False
    _target_multi_output = property(lambda self: self._joint or self._independent)
    _target_single_output = property(lambda self: not self._joint)
    n_iter_: int | list[int]
    dual_gap_: float | NDArray[np.float64]
    converged_: bool

    def _order_seed(self) -> int | None:
        if not isinstance(self.selection, str) or self.selection not in ("cyclic", "random"):
            raise ValueError("selection must be 'cyclic' or 'random'")
        if self.selection == "random":
            return _seed(self.random_state)
        # Validate integer seeds even when cyclic updates need no draws.
        if self.random_state is not None and not isinstance(self.random_state, np.random.RandomState):
            _seed(self.random_state)
        return None

    def _inputs(self, X, y, sample_weight):
        y = _real_array(y)
        if not self._target_multi_output and y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if self._joint and y.ndim != 2:
            raise ValueError("Expected a target matrix")
        if not self._target_multi_output and y.ndim != 1:
            raise ValueError("Expected a target vector")
        if y.ndim not in (1, 2) or not y.size:
            raise ValueError("Expected a nonempty target vector or matrix")
        # Coordinate descent ignores a scalar (even 0); a vector must
        # normalize to mean one, so a vector of zeros is still invalid.
        if isinstance(sample_weight, Real):
            if not np.isfinite(float(sample_weight)):
                raise ValueError("Expected a finite sample weight")
            sample_weight = None
        w = None if sample_weight is None else _real_array(sample_weight)
        if w is not None and w.ndim != 1:
            raise ValueError("Expected one sample weight per row")
        return _features(X), y, w

    def _finish(self, x, fit):
        model, steps, gap, converged = fit
        if isinstance(steps, list):
            for j, ok in enumerate(converged):
                if not ok:
                    warnings.warn(f"Coordinate descent reached max_iter for output {j} "
                                  f"with dual gap {gap[j]:.3g}", RuntimeWarning, stacklevel=3)
            converged = all(converged)
        elif not converged:
            warnings.warn(f"Coordinate descent reached max_iter with dual gap {gap:.3g}",
                          RuntimeWarning, stacklevel=3)
        self.n_iter_, self.dual_gap_, self.converged_ = steps, gap, converged
        return self._linear(model, x)


class ElasticNet(_Coordinate):
    """Independent L1 and L2 penalties per target.

    With selection="random", each sweep draws one feature per column with
    replacement. An integer random_state repeats the order on every fit.
    With warm_start=True, a refit uses coef_ as its initial slopes and
    recomputes the intercept and diagnostics from the new data.
    """
    _sparse_input = True
    _independent = True
    warm_start: bool = False  # Also applies to older saved estimators.
    _params: tuple[str, ...] = ("alpha", "l1_ratio", "fit_intercept", "max_iter", "tol",
                                "warm_start", "positive", "random_state", "selection")

    def __init__(self, alpha: float = 1.0, *, l1_ratio: float = 0.5, fit_intercept: bool = True,
                 max_iter: int = 1000, tol: float = 1e-4, warm_start: bool = False,
                 positive: bool = False, random_state: _Seed = None, selection: _Selection = "cyclic") -> None:
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.warm_start = warm_start
        self.positive = positive
        self.random_state, self.selection = random_state, selection

    def fit(self: _Net, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _Net:
        if not isinstance(self.warm_start, (bool, np.bool_)):
            raise ValueError("warm_start must be a boolean")
        x, targets, w = self._inputs(X, y, sample_weight)
        column = not self._joint and targets.ndim == 2 and targets.shape[1] == 1
        if column:
            targets = targets[:, 0]
        start = None
        if self.warm_start and getattr(self, "coef_", None) is not None:
            start = _real_array(self.coef_)
            if start.ndim != targets.ndim:
                raise ValueError("warm start coefficient shape does not match targets")
        settings = (self.alpha, self.l1_ratio, self.fit_intercept,
                    _integer(self.max_iter, "max_iter", 1), self.tol)
        if self._joint:
            fit = _native.Joint.coordinate(x, targets, settings, w, self._order_seed(), start)
            return self._finish(x, fit)
        fit = _native.Linear.coordinate(x, targets, settings + (self.positive,),
                                        w, self._order_seed(), start)
        self._finish(x, fit)
        # A single target column has scalar diagnostics and vector predictions.
        if column and self.fit_intercept:
            self.intercept_ = np.atleast_1d(self.intercept_)
        elif not self.fit_intercept:
            self.intercept_ = 0.
        return self


class Lasso(ElasticNet):
    """L1-penalized regression with cyclic or random feature updates."""
    _sparse_input = True
    _params = ("alpha", "fit_intercept", "max_iter", "tol", "warm_start", "positive",
               "random_state", "selection")

    def __init__(self, alpha: float = 1.0, *, fit_intercept: bool = True, max_iter: int = 1000,
                 tol: float = 1e-4, warm_start: bool = False, positive: bool = False,
                 random_state: _Seed = None, selection: _Selection = "cyclic") -> None:
        super().__init__(alpha, l1_ratio=1.0, fit_intercept=fit_intercept,
                         max_iter=max_iter, tol=tol, warm_start=warm_start, positive=positive,
                         random_state=random_state, selection=selection)


class MultiTaskElasticNet(ElasticNet):
    """Joint regression with a feature-wise Euclidean norm penalty."""
    _sparse_input = True
    _params: tuple[str, ...] = ("alpha", "l1_ratio", "fit_intercept", "max_iter", "tol",
                                "warm_start", "random_state", "selection")
    _joint = True
    n_iter_: int
    dual_gap_: float

    def __init__(self, alpha: float = 1., *, l1_ratio: float = .5, fit_intercept: bool = True,
                 max_iter: int = 1000, tol: float = 1e-4, warm_start: bool = False,
                 random_state: _Seed = None, selection: _Selection = "cyclic") -> None:
        super().__init__(alpha, l1_ratio=l1_ratio, fit_intercept=fit_intercept,
                         max_iter=max_iter, tol=tol, warm_start=warm_start,
                         random_state=random_state, selection=selection)


class MultiTaskLasso(MultiTaskElasticNet):
    """Select a shared set of features across related targets."""
    _sparse_input = True
    _params = ("alpha", "fit_intercept", "max_iter", "tol", "warm_start", "random_state", "selection")

    def __init__(self, alpha: float = 1., *, fit_intercept: bool = True, max_iter: int = 1000,
                 tol: float = 1e-4, warm_start: bool = False, random_state: _Seed = None,
                 selection: _Selection = "cyclic") -> None:
        super().__init__(alpha, l1_ratio=1., fit_intercept=fit_intercept, max_iter=max_iter, tol=tol,
                         warm_start=warm_start, random_state=random_state, selection=selection)


class ElasticNetCV(_Coordinate):
    """Select penalties by mean validation MSE on K-fold or supplied splits.

    n_jobs limits concurrent fold workspaces (None: two, 1: serial, -1: all).
    https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/bounded-folds.md#python-job-limits
    """
    _sparse_input = True
    n_iter_: int
    dual_gap_: float
    _params: tuple[str, ...] = (
        "l1_ratio", "eps", "alphas", "fit_intercept", "max_iter", "tol", "cv", "positive", "n_jobs",
        "random_state", "selection",
    )

    def __init__(self, *, l1_ratio: ArrayLike = .5, eps: float = 1e-3, alphas: ArrayLike = 100,
                 fit_intercept: bool = True, max_iter: int = 1000, tol: float = 1e-4, cv: Any = None,
                 positive: bool = False, n_jobs: int | None = None, random_state: _Seed = None,
                 selection: _Selection = "cyclic") -> None:
        self.l1_ratio, self.eps, self.alphas = l1_ratio, eps, alphas
        self.fit_intercept, self.max_iter, self.tol = fit_intercept, max_iter, tol
        self.cv, self.positive, self.n_jobs = cv, positive, n_jobs
        self.random_state, self.selection = random_state, selection

    def fit(self: _NetCV, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None,
            *, groups: ArrayLike | None = None) -> _NetCV:
        cv = _native_cv(self.cv, X, y, groups)
        x, y, w = self._inputs(X, y, sample_weight)
        parallel = _parallel_limit(self.n_jobs, cv if isinstance(cv, int) else len(cv))
        settings = (cv, parallel, self.fit_intercept, _integer(self.max_iter, "max_iter", 1),
                    self.tol, self.positive)
        ratios = np.atleast_1d(_array(self.l1_ratio))
        auto = isinstance(self.alphas, (int, np.integer))
        fixed = None if auto else _array(self.alphas)
        if ratios.ndim != 1 or (fixed is not None and fixed.ndim != 1):
            raise ValueError("Expected one-dimensional penalty grids")
        count = _integer(self.alphas, "alphas", 1) if auto else 0
        grid = (ratios.tolist(), None if fixed is None else fixed.tolist(), count, self.eps)
        fit, alpha, ratio, grids, scores = _native.coordinate_path(x, y, grid, settings, w, self._order_seed())
        self._finish(x, fit)
        self.alpha_ = alpha
        if "l1_ratio" in self._params:
            self.l1_ratio_ = ratio
        self.alphas_ = np.stack(grids) if auto and len(grids) > 1 else grids[0]
        self.mse_path_ = np.squeeze(np.stack(scores))
        return self


class LassoCV(ElasticNetCV):
    """L1-only regression with a warm-started penalty path per fold.

    n_jobs limits concurrent fold workspaces (None: two, 1: serial, -1: all).
    https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/bounded-folds.md#python-job-limits
    """
    _sparse_input = True
    _params = ("eps", "alphas", "fit_intercept", "max_iter", "tol", "cv", "positive", "n_jobs",
               "random_state", "selection")

    def __init__(self, *, eps: float = 1e-3, alphas: ArrayLike = 100, fit_intercept: bool = True,
                 max_iter: int = 1000, tol: float = 1e-4, cv: Any = None, positive: bool = False,
                 n_jobs: int | None = None, random_state: _Seed = None,
                 selection: _Selection = "cyclic") -> None:
        super().__init__(l1_ratio=1., eps=eps, alphas=alphas, fit_intercept=fit_intercept,
                         max_iter=max_iter, tol=tol, cv=cv, positive=positive, n_jobs=n_jobs,
                         random_state=random_state, selection=selection)


class MultiTaskElasticNetCV(ElasticNetCV):
    """Choose the group penalty and L2 mixture for a target matrix.

    n_jobs limits concurrent fold workspaces (None: two, 1: serial, -1: all).
    https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/bounded-folds.md#python-job-limits
    """
    _sparse_input = True
    _params: tuple[str, ...] = ("l1_ratio", "eps", "alphas", "fit_intercept", "max_iter", "tol",
                                "cv", "n_jobs", "random_state", "selection")
    _joint = True

    def __init__(self, *, l1_ratio: ArrayLike = .5, eps: float = 1e-3, alphas: ArrayLike = 100,
                 fit_intercept: bool = True, max_iter: int = 1000, tol: float = 1e-4,
                 cv: Any = None, n_jobs: int | None = None, random_state: _Seed = None,
                 selection: _Selection = "cyclic") -> None:
        super().__init__(l1_ratio=l1_ratio, eps=eps, alphas=alphas, fit_intercept=fit_intercept,
                         max_iter=max_iter, tol=tol, cv=cv, n_jobs=n_jobs,
                         random_state=random_state, selection=selection)


class MultiTaskLassoCV(MultiTaskElasticNetCV):
    """Choose the shared feature penalty by cross-validation.

    n_jobs limits concurrent fold workspaces (None: two, 1: serial, -1: all).
    https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/bounded-folds.md#python-job-limits
    """
    _sparse_input = True
    _params = ("eps", "alphas", "fit_intercept", "max_iter", "tol", "cv", "n_jobs", "random_state", "selection")

    def __init__(self, *, eps: float = 1e-3, alphas: ArrayLike = 100, fit_intercept: bool = True,
                 max_iter: int = 1000, tol: float = 1e-4, cv: Any = None, n_jobs: int | None = None,
                 random_state: _Seed = None, selection: _Selection = "cyclic") -> None:
        super().__init__(l1_ratio=1., eps=eps, alphas=alphas, fit_intercept=fit_intercept,
                         max_iter=max_iter, tol=tol, cv=cv, n_jobs=n_jobs,
                         random_state=random_state, selection=selection)


def _targets(y, *, single=False):
    y = _array(y)
    if y.ndim == 1:
        return [y]
    if y.ndim != 2 or not y.shape[1] or (single and y.shape[1] != 1):
        raise ValueError("Expected a target vector" if single else "Expected a target vector or matrix")
    return list(y.T)


def _one(values):
    return values[0] if len(values) == 1 else list(values)


class _Independent(_Regressor, _Estimator):
    """Fit one support per target; each fit borrows the same native feature matrix."""
    coef_: NDArray[np.float64]
    intercept_: float | NDArray[np.float64]
    n_iter_: int | list[int]

    def _finish(self, x, models):
        weights, offsets = zip(*(m.parameters() for m in models))
        self.coef_ = np.asarray(_one(weights))
        self.intercept_ = offsets[0] if len(models) == 1 else np.asarray(offsets)
        return self._store(models, x)

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        x = _features(X)
        results = [m.predict(x) for m in self._fitted()]
        return results[0] if len(results) == 1 else np.column_stack(results)


def _budget(value):
    return None if value is None else _integer(value, "n_nonzero_coefs", 1)


_MAX_FLOATS = np.iinfo(np.intp).max // np.dtype(np.float64).itemsize


def _cv_parameters(x, outputs=1, intercept=False):
    # Reject an impossible fit before asking a one-shot splitter for rows.
    count = (int(x.shape[1]) + int(bool(intercept))) * outputs
    if count > _MAX_FLOATS:
        raise ValueError("too many features for linear model")
    return count


class OrthogonalMatchingPursuit(_Independent):
    """Greedy least squares with either a feature budget or a residual energy limit."""
    _params = ("n_nonzero_coefs", "tol", "fit_intercept")
    _target_multi_output = True

    def __init__(self, *, n_nonzero_coefs: int | None = None, tol: float | None = None,
                 fit_intercept: bool = True) -> None:
        self.n_nonzero_coefs, self.tol, self.fit_intercept = n_nonzero_coefs, tol, fit_intercept

    def fit(self: _Pursuit, X: _Rows, y: ArrayLike) -> _Pursuit:
        x = _features(X)
        count = _budget(self.n_nonzero_coefs)
        settings = (count, self.tol, self.fit_intercept)
        fits = [_native.pursuit(x, col, settings, False) for col in _targets(y)]
        self.n_nonzero_coefs_ = None if self.tol is not None else (count or max(1, x.shape[1] // 10))
        self.n_iter_ = _one([f[1] for f in fits])
        return self._finish(x, [f[0] for f in fits])


def orthogonal_mp(X, y, *, n_nonzero_coefs=None, tol=None, return_path=False, return_n_iter=False):
    """Solve without an intercept. Multi-target paths end at the last shared step."""
    x = _features(X)
    settings = (_budget(n_nonzero_coefs), tol, False)
    fits = [_native.pursuit(x, col, settings, return_path) for col in _targets(y)]
    steps = [f[1] for f in fits]
    if return_path:
        length = min(steps)
        weights = np.stack([f[2][:, :length] for f in fits], axis=1)
    else:
        weights = np.asarray([f[0].parameters()[0] for f in fits]).T
    weights = weights.squeeze()
    return (weights, _one(steps)) if return_n_iter else weights


class OrthogonalMatchingPursuitCV(_Linear):
    """Choose the number of active features by cross-validation."""
    _params = ("fit_intercept", "max_iter", "cv")

    def __init__(self, *, fit_intercept: bool = True, max_iter: int | None = None, cv: Any = None) -> None:
        self.fit_intercept, self.max_iter, self.cv = fit_intercept, max_iter, cv

    def fit(self: _PursuitCV, X: _Rows, y: ArrayLike, *, groups: ArrayLike | None = None) -> _PursuitCV:
        x = _features(X)
        _cv_parameters(x)
        limit = None if self.max_iter is None else _integer(self.max_iter, "max_iter", 0) or None
        cv = _native_cv(self.cv, X, y, groups)
        result = _native.pursuit_cv(x, _targets(y, single=True)[0], cv,
                                    self.fit_intercept, limit)
        model, self.n_iter_, self.n_nonzero_coefs_, self.mse_path_ = result
        return self._linear(model, x)


def lars_path(X, y, *, max_iter=500, alpha_min=0., method="lar", return_path=True,
              return_n_iter=False, positive=False):
    """Least-angle or Lasso knots for an uncentered design, including the zero solution."""
    if method not in ("lar", "lasso"):
        raise ValueError("method must be 'lar' or 'lasso'")
    options = (False, _integer(max_iter, "max_iter", 1), positive)
    model = _native.Angle(_features(X), _targets(y, single=True)[0], options,
                          method == "lasso", alpha_min)
    alphas, active = model.knots()
    result = ((alphas, active, model.coefficients()) if return_path
              else (alphas[-1:], active, model.parameters()[0]))
    return result + (len(alphas) - 1,) if return_n_iter else result


class _Angle(_Independent):
    _lasso = False
    positive = False
    fit_path = True
    fit_intercept: bool
    jitter: float | np.floating[Any] | None = None
    random_state: _Seed = None

    def _knots(self, x, models):
        alphas, active = zip(*(m.knots() for m in models))
        self.n_iter_ = _one([len(a) - 1 for a in alphas])
        if self.fit_path:
            self.alphas_, self.active_ = _one(alphas), _one(active)
        else:
            self.alphas_ = _one([a[-1:] for a in alphas])
            self.__dict__.pop("active_", None)
        return self._finish(x, models)

    @property
    def coef_path_(self):
        """Expand the sparse knots only on request."""
        if not hasattr(self, "active_"):
            raise AttributeError("Fit with fit_path=True to access coef_path_")
        return _one([m.coefficients() for m in self._model])

    def fit(self: _Path, X: _Rows, y: ArrayLike) -> _Path:
        x = _features(X)
        if self._lasso:
            lasso = cast("LassoLars", self)
            steps, alpha = _integer(lasso.max_iter, "max_iter", 1), lasso.alpha
        else:
            budget = cast("Lars", self).n_nonzero_coefs
            steps, alpha = _integer(budget, "n_nonzero_coefs", 1), 0.
        settings = (self.fit_intercept, steps, self.positive)
        targets = _targets(y)
        state = self.random_state
        seed = None if state is None or isinstance(state, np.random.RandomState) else _seed(state)
        jitter = None
        if self.jitter is not None:
            scale = self.jitter
            if not isinstance(scale, Real) or not 0. <= scale <= float(np.finfo(float).max):
                raise ValueError("jitter must be finite and nonnegative")
            if len(targets[0]) != x.shape[0] or not all(np.isfinite(col).all() for col in targets):
                raise ValueError("expected a finite target per row")
            if seed is None:
                # Consume the caller's actual stream once, even for multiple targets.
                rng = state if isinstance(state, np.random.RandomState) else np.random
                noise = rng.uniform(high=float(scale), size=x.shape[0])
                targets = [col + noise for col in targets]
            else:
                jitter = (float(scale), seed)
        models = [_native.Angle(x, col, settings, self._lasso, alpha, jitter) for col in targets]
        return self._knots(x, models)


class Lars(_Angle):
    """Least-angle regression. Optional uniform jitter is shared across targets per row."""
    _params = ("fit_intercept", "n_nonzero_coefs", "fit_path", "jitter", "random_state")
    _target_multi_output = True

    def __init__(self, *, fit_intercept: bool = True, n_nonzero_coefs: int = 500,
                 fit_path: bool = True, jitter: float | np.floating[Any] | None = None,
                 random_state: _Seed = None) -> None:
        self.fit_intercept, self.n_nonzero_coefs, self.fit_path = fit_intercept, n_nonzero_coefs, fit_path
        self.jitter, self.random_state = jitter, random_state


class LassoLars(_Angle):
    """Trace a Lasso path with optional uniform jitter shared across targets per row."""
    _params = ("alpha", "fit_intercept", "max_iter", "fit_path", "positive", "jitter", "random_state")
    _lasso = True
    _target_multi_output = True

    def __init__(self, alpha: float = 1., *, fit_intercept: bool = True, max_iter: int = 500,
                 fit_path: bool = True, positive: bool = False,
                 jitter: float | np.floating[Any] | None = None, random_state: _Seed = None) -> None:
        self.alpha, self.fit_intercept, self.max_iter = alpha, fit_intercept, max_iter
        self.fit_path, self.positive = fit_path, positive
        self.jitter, self.random_state = jitter, random_state


class LarsCV(_Angle):
    """Compare least-angle paths at the union of the validation knots."""
    _params: tuple[str, ...] = ("fit_intercept", "max_iter", "max_n_alphas", "cv")

    def __init__(self, *, fit_intercept: bool = True, max_iter: int = 500,
                 max_n_alphas: int = 1000, cv: Any = None) -> None:
        self.fit_intercept, self.max_iter = fit_intercept, max_iter
        self.max_n_alphas, self.cv = max_n_alphas, cv

    def fit(self: _PathCV, X: _Rows, y: ArrayLike, *, groups: ArrayLike | None = None) -> _PathCV:
        x = _features(X)
        _cv_parameters(x)
        settings = (self.fit_intercept, _integer(self.max_iter, "max_iter", 1), self.positive)
        cv = _native_cv(self.cv, X, y, groups)
        result = _native.Angle.select(x, _targets(y, single=True)[0], settings, self._lasso,
                                      cv, _integer(self.max_n_alphas, "max_n_alphas", 1))
        model, self.alpha_, self.cv_alphas_, self.mse_path_ = result
        return self._knots(x, [model])


class LassoLarsCV(LarsCV):
    """Choose an L1 penalty using the fold-wise least-angle paths."""
    _params = LarsCV._params + ("positive",)
    _lasso = True

    def __init__(self, *, fit_intercept: bool = True, max_iter: int = 500,
                 max_n_alphas: int = 1000, cv: Any = None, positive: bool = False) -> None:
        super().__init__(fit_intercept=fit_intercept, max_iter=max_iter, max_n_alphas=max_n_alphas, cv=cv)
        self.positive = positive


class LassoLarsIC(_Linear):
    """Select a Lasso knot by the Akaike or Bayesian information criterion."""
    _params = ("criterion", "fit_intercept", "max_iter", "positive", "noise_variance")

    def __init__(self, criterion: str = "aic", *, fit_intercept: bool = True, max_iter: int = 500,
                 positive: bool = False, noise_variance: float | None = None) -> None:
        self.criterion, self.fit_intercept, self.max_iter = criterion, fit_intercept, max_iter
        self.positive, self.noise_variance = positive, noise_variance

    def fit(self: _PathIC, X: _Rows, y: ArrayLike) -> _PathIC:
        if self.criterion not in ("aic", "bic"):
            raise ValueError("criterion must be 'aic' or 'bic'")
        x = _features(X)
        settings = (self.fit_intercept, _integer(self.max_iter, "max_iter", 1), self.positive)
        result = _native.angle_ic(x, _targets(y, single=True)[0], settings,
                                  self.criterion == "bic", self.noise_variance)
        model, self.alpha_, self.alphas_, self.criterion_, self.noise_variance_, self.n_iter_ = result
        return self._linear(model, x)


class LogisticRegression(_LinearClassifier):
    """Binary logistic or multinomial softmax regression on dense or CSR input.

    Specify alpha or the older inverse strength C. Set l1_ratio to 0 for
    L2, 1 for L1 or a fraction for elastic net. The intercept is unpenalized.
    With solver="auto", a positive L1 penalty selects orthant-wise L-BFGS
    (solver_="owl-qn"). Otherwise solver_ is "lbfgs".
    With warm_start=True, each refit starts from coef_ and, if enabled,
    intercept_. Class rows follow sorted labels. Solver history starts fresh.
    """
    converged_: bool
    solver_: str
    # A single fit uses int32; the CV subclass returns native fold counts.
    n_iter_: NDArray[np.int32] | NDArray[np.uintp]
    _params: tuple[str, ...] = ("alpha", "C", "l1_ratio", "fit_intercept", "max_iter", "tol",
                                "class_weight", "solver", "warm_start")

    def __init__(self, *, alpha: float = 1.0, C: float | Literal["deprecated"] = "deprecated",
                 l1_ratio: float = 0., fit_intercept: bool = True, max_iter: int | np.integer[Any] = 100,
                 tol: float = 1e-4, class_weight: dict[Any, float] | Literal["balanced"] | None = None,
                 solver: Literal["auto", "lbfgs"] = "auto", warm_start: bool = False) -> None:
        self.alpha = alpha
        self.C = C
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.class_weight = class_weight
        self.solver = solver
        self.warm_start = warm_start

    def __setstate__(self, state):
        # Single-fit pickles predate these options. CV has its own penalty grid.
        self.__dict__.update(state)
        if "alpha" in state:
            self.__dict__.setdefault("l1_ratio", 0.)
            self.__dict__.setdefault("solver", "auto")
            self.__dict__.setdefault("warm_start", False)
            if "_model" in state:
                self.__dict__.setdefault("solver_", "lbfgs")

    def fit(self: _Logit, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _Logit:
        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None")
        alpha = self.alpha
        if self.C != "deprecated":
            # Real only declares < and <=. Keep the original comparison without rounding C.
            if alpha != 1.0 or not isinstance(self.C, Real) or not cast(float, self.C) > 0:
                raise ValueError("Specify either alpha or positive C")
            alpha = 1.0 / self.C
        if not isinstance(self.l1_ratio, Real) or not 0 <= float(self.l1_ratio) <= 1:
            raise ValueError("Expected l1_ratio in [0, 1]")
        elastic = alpha != 0 and self.l1_ratio != 0
        if self.solver not in ("auto", "lbfgs") or (self.solver == "lbfgs" and elastic):
            raise ValueError("Use solver='auto' for an L1 penalty or 'lbfgs' for L2 only")
        if not isinstance(self.warm_start, (bool, np.bool_)):
            raise ValueError("warm_start must be a boolean")
        x = _prepared_input(X) if isinstance(X, _native.Input) else _features(self._checked_matrix(X))
        classes, codes = _linear_labels(y)
        settings = (alpha, self.fit_intercept, _integer(self.max_iter, "max_iter", 1),
                    self.tol, self.class_weight == "balanced")
        weights = _linear_weights(classes, codes, self.class_weight, sample_weight)
        start = None
        if self.warm_start and getattr(self, "coef_", None) is not None:
            coef = _real_array(self.coef_)
            intercept = _real_array(getattr(self, "intercept_", [])) if self.fit_intercept else np.empty(0)
            if not self.fit_intercept and len(classes) == 2 and coef.ndim == 1:
                coef = coef[None, :]
            if coef.ndim != 2 or intercept.ndim != 1:
                raise ValueError("Expected a coefficient matrix and an intercept vector for warm_start")
            start = coef, intercept
        model = _native.Logit(x, codes, settings, weights, self.l1_ratio, start)
        steps, converged, gradient, loss = model.diagnostics()
        if not converged:
            method = "OWL-QN" if elastic else "L-BFGS"
            warnings.warn(f"{method} stopped after {steps} steps with gradient norm {gradient:.3g}",
                          RuntimeWarning, stacklevel=2)
        self.solver_ = "owl-qn" if elastic else "lbfgs"
        self.classes_ = classes
        self.coef_, self.intercept_ = model.weights(), np.asarray(model.intercept())
        self.n_iter_, self.converged_ = np.array([steps], dtype=np.int32), converged
        self.gradient_norm_, self.loss_ = gradient, loss
        return self._store(model, x)

    def decision_function(self, X: _Rows) -> NDArray[np.float64]:
        scores = self._query(X, self._fitted().scores, "decision")
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict_log_proba(self, X: _Rows) -> NDArray[np.float64]:
        return self._query(X, self._fitted().scores, "log")

    def predict_proba(self, X: _Rows) -> NDArray[np.float64]:
        return self._query(X, self._fitted().scores, "probability")


class LogisticRegressionCV(LogisticRegression):
    """Warm-started paths on stratified or explicit folds.

    Score by accuracy, neg_log_loss, neg_brier_score, or binary average_precision
    or roc_auc. Probability scores use all fitted classes on each fold.
    Folds rank decision margins for the larger encoded class. As in scikit-learn,
    score() uses the original labels, so average_precision expects label 1.

    n_jobs limits simultaneous fold workspaces independently of Rayon:
    None keeps the existing limit of two, -1 permits all folds, and positive
    integers set a limit. parallel_folds is retained as an explicit override;
    specifying it together with a non-None n_jobs raises ValueError.
    https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/bounded-folds.md#python-job-limits
    """
    alphas_: NDArray[np.float64]
    l1_ratios_: NDArray[np.float64]
    alpha_: float
    l1_ratio_: float
    scores_: NDArray[np.float64]
    n_iter_: NDArray[np.uintp]
    coefs_paths_: NDArray[np.float64] | None
    _params = ("alphas", "l1_ratios", "fit_intercept", "cv", "scoring", "max_iter",
               "tol", "class_weight", "refit", "store_paths", "parallel_folds", "n_jobs")

    def __init__(self, *, alphas: ArrayLike = 10, l1_ratios: ArrayLike = (0.,),
                 fit_intercept: bool = True, cv: Any = None, scoring: str | None = "warn",
                 max_iter: int | np.integer[Any] = 100, tol: float = 1e-4,
                 class_weight: dict[Any, float] | Literal["balanced"] | None = None,
                 refit: bool = True, store_paths: bool = True,
                 parallel_folds: int | np.integer[Any] | None = None,
                 n_jobs: int | np.integer[Any] | None = None) -> None:
        self.alphas, self.l1_ratios, self.cv = alphas, l1_ratios, cv
        self.fit_intercept, self.scoring, self.refit = fit_intercept, scoring, refit
        self.max_iter, self.tol, self.class_weight = max_iter, tol, class_weight
        self.store_paths, self.parallel_folds = store_paths, parallel_folds
        self.n_jobs = n_jobs

    def fit(self: _LogitCV, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None,
            *, groups: ArrayLike | None = None) -> _LogitCV:
        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None")
        if self.scoring == "warn":
            warnings.warn("The default scoring will change from accuracy to neg_log_loss. "
                          "Set scoring explicitly to select the metric.", FutureWarning, stacklevel=2)
        elif self.scoring not in (None, "accuracy", *_PROBABILITY_LOSSES, *_RANKING_METRICS):
            raise ValueError("Expected 'accuracy', 'neg_log_loss', 'neg_brier_score', "
                             "'average_precision' or 'roc_auc'")
        if self.parallel_folds is not None and self.n_jobs is not None:
            raise ValueError("Specify only one of n_jobs and parallel_folds")
        # Check the rows before consuming a one-shot split plan. Custom
        # splitters still receive the original objects, not integer codes.
        design = self._checked_matrix(X)
        classes, codes = _linear_labels(y)
        if len(codes) != design.shape[0]:
            raise ValueError("Expected one label per row")
        if self.scoring in _RANKING_METRICS and len(classes) != 2:
            raise ValueError("Ranking scores require a binary logistic model")
        weights = _linear_weights(classes, codes, self.class_weight, sample_weight)
        if self.cv is not None and not isinstance(self.cv, Integral) and len(classes) < 2:
            raise ValueError("Logistic regression requires at least two classes")
        outputs = 1 if len(classes) == 2 else len(classes)
        parameters = _cv_parameters(design, outputs, self.fit_intercept)
        auto = isinstance(self.alphas, (int, np.integer))
        alphas = None if auto else _array(self.alphas).copy()
        ratios = _array(self.l1_ratios).copy()
        if (alphas is not None and alphas.ndim != 1) or ratios.ndim != 1:
            raise ValueError("Expected one-dimensional alphas and l1_ratios")
        penalties = _integer(self.alphas, "alphas", 1) if alphas is None else len(alphas)
        per_fold = penalties * len(ratios) * (parameters if self.store_paths else 1)
        if penalties > _MAX_FLOATS or per_fold > _MAX_FLOATS:
            raise ValueError("logistic validation grid is too large")
        x = _cv_features(design, self.cv, weights)
        cv = _native_cv(self.cv, X, y, groups)
        count = cv if isinstance(cv, int) else len(cv)
        # The actual split count is now known. Check it before expanding
        # a requested integer grid into a vector of penalties.
        if count * per_fold > _MAX_FLOATS:
            raise ValueError("logistic validation grid is too large")
        if alphas is None:
            alphas = _array(_native.Logit.grid(penalties))
        parallel = (_parallel_limit(self.n_jobs, count) if self.parallel_folds is None
                    else _integer(self.parallel_folds, "parallel_folds", 1))
        grid = (alphas.tolist(), ratios.tolist(), cv, self.scoring, self.refit)
        solver = (self.fit_intercept, self.class_weight == "balanced", _integer(self.max_iter, "max_iter", 1),
                  self.tol, self.store_paths, parallel)
        model, alpha, ratio, scores, steps, paths, converged = _native.Logit.select(x, codes, grid, solver, weights)
        if not converged:
            warnings.warn("L-BFGS stopped before all logistic fits converged", RuntimeWarning, stacklevel=2)
        self.classes_, self.alphas_, self.l1_ratios_ = classes, alphas, ratios
        self.alpha_, self.l1_ratio_, self.converged_ = alpha, ratio, converged
        self.scores_, self.n_iter_, self.coefs_paths_ = scores, steps, paths
        self.coef_, self.intercept_ = model.weights(), np.asarray(model.intercept())
        return self._store(model, x)

    def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        model = self._fitted()
        design = self._checked_matrix(X, self.n_features_in_)
        labels = _label_array(y)
        if labels.ndim == 2 and labels.shape[1] == 1:
            labels = labels[:, 0]
        codes = self._known_labels(labels, self.classes_)
        w = None if sample_weight is None else _real_array(sample_weight)
        if w is not None and w.shape != codes.shape:
            raise ValueError("Expected one sample weight per row")
        if self.scoring is not None and self.scoring in _RANKING_METRICS:
            # Scikit-learn encodes y only inside the path. The public scorer
            # sees the original labels and may need to reverse the margin.
            return float(_ranking_score(_RANKING_METRICS[self.scoring], self, design,
                                        labels, sample_weight=w))
        return model.score(_features(design), codes, self.scoring, w)
