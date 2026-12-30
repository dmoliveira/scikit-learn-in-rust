"""Support Vector Machines with native and FerroLearn pair solvers."""
import warnings
from collections.abc import Callable
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (_array, _class_factors, _class_multipliers, _Classifier, _Estimator, _features, _integer,
                    _real_array, _Regressor, _require_full, _weight_vector)
from ._row_types import _Rows, _SparseRows
from .linear_model import _linear_labels

_SVC = TypeVar("_SVC", bound="LinearSVC")
_SVR = TypeVar("_SVR", bound="LinearSVR")
_OneClass = TypeVar("_OneClass", bound="OneClassSVM")
_KernelSVC = TypeVar("_KernelSVC", bound="_KernelClassifier")
_KernelSVR = TypeVar("_KernelSVR", bound="_KernelRegressor")
_RealParameter = float | np.floating[Any] | np.integer[Any]


def _one_vs_one_coef(dual_coef, n_support, support_vectors):
    """Reconstruct one-vs-one linear coefficients in (0v1, 0v2, ..., 1v2, ...) order."""
    if hasattr(support_vectors, "tocsr"):
        # SciPy's CSR product allocates scratch space per output column.
        # Renumber occupied columns for very wide inputs, once for all pairs.
        width = support_vectors.shape[1]
        if width > max(4096, 8 * support_vectors.nnz):
            columns, ids = np.unique(support_vectors.indices, return_inverse=True)
            csr = type(support_vectors)
            compact = csr((support_vectors.data, ids, support_vectors.indptr),
                          shape=(support_vectors.shape[0], len(columns)))
            coef = _one_vs_one_coef(dual_coef, n_support, compact)
            return csr((coef.data, columns[coef.indices], coef.indptr),
                       shape=(coef.shape[0], width))
    n_classes = len(n_support)
    if n_classes <= 2:
        return dual_coef @ support_vectors
    starts = np.concatenate(([0], np.cumsum(n_support)[:-1]))
    ends = np.cumsum(n_support)
    rows = []
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            w = (
                dual_coef[j - 1, starts[i]:ends[i]] @ support_vectors[starts[i]:ends[i]]
                + dual_coef[i, starts[j]:ends[j]] @ support_vectors[starts[j]:ends[j]]
            )
            rows.append(w)
    if hasattr(support_vectors, "tocsr"):
        from scipy.sparse import vstack  # type: ignore[import-untyped]
        return vstack(rows, format="csr")
    return np.vstack(rows)


class _KernelSvm(_Estimator):
    kernel: str
    support_vectors_: NDArray[np.float64] | _SparseRows
    dual_coef_: NDArray[np.float64] | _SparseRows
    n_support_: NDArray[np.int32]
    intercept_: NDArray[np.float64]
    _params: tuple[str, ...] = ("C", "kernel", "degree", "gamma", "coef0", "shrinking", "tol", "max_iter")


class _ClassificationSvm(_Classifier, _KernelSvm):
    def _voting(self):
        if self.decision_function_shape not in ("ovo", "ovr"):
            raise ValueError("decision_function_shape must be 'ovo' or 'ovr'")
        if not isinstance(self.break_ties, (bool, np.bool_)):
            raise ValueError("break_ties must be boolean")
        return self.decision_function_shape, bool(self.break_ties)

    def _probability_enabled(self):
        if self.probability == "deprecated":
            return False
        if not isinstance(self.probability, (bool, np.bool_)):
            raise ValueError("Expected probability to be a boolean")
        return bool(self.probability)

    @_Classifier._response_name("predict_proba")
    def _predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        model = self._fitted()
        rows = self._checked_matrix(X, self.n_features_in_)
        if hasattr(rows, "tocsr"):
            raise ValueError("Probability calibration requires dense rows")
        x = _array(rows)
        if not np.isfinite(x).all():
            raise ValueError("Probability calibration requires finite rows")
        return (getattr(self, "_calibrator", None) or model).predict_proba(x)

    @property
    def predict_proba(self) -> Callable[[ArrayLike], NDArray[np.float64]]:
        if not self._probability_enabled():
            raise AttributeError("predict_proba is not available when probability=False")
        return self._predict_proba

    @property
    def coef_(self) -> NDArray[np.float64] | _SparseRows:
        if getattr(self, "_kernel", self.kernel) != "linear":
            raise AttributeError("coef_ is only available when using a linear kernel")
        self._fitted()
        return _one_vs_one_coef(self.dual_coef_, self.n_support_, self.support_vectors_)


def _svr_target(y, rows):
    target = _real_array(y)
    if target.ndim == 2 and target.shape[1] == 1:
        try:
            from sklearn.exceptions import DataConversionWarning  # type: ignore[import-untyped]
        except ImportError:
            DataConversionWarning = UserWarning
        warnings.warn("A column-vector y was passed when a 1d array was expected; "
                      "use y.ravel() for a single target.", DataConversionWarning, stacklevel=3)
        target = target[:, 0]
    if target.shape != (rows,):
        raise ValueError("Expected one target per row")
    return target


def _linear_solver(model):
    if not isinstance(model.fit_intercept, (bool, np.bool_)):
        raise ValueError("fit_intercept must be boolean")
    for name in ("C", "intercept_scaling", "tol"):
        value = getattr(model, name)
        if not isinstance(value, Real) or not 0. < float(value) < np.inf:
            raise ValueError(f"{name} must be a finite positive real number")
    return (bool(model.fit_intercept), float(model.intercept_scaling), float(model.tol),
            _integer(model.max_iter, "max_iter", 1))


def _svm_sample_weights(sample_weight, rows):
    if sample_weight is not None and not isinstance(sample_weight, Real):
        sample_weight = _real_array(sample_weight)
    weights = _weight_vector(sample_weight, rows)
    if weights is not None and weights.shape != (rows,):
        raise ValueError("Expected one sample weight per row")
    return weights


def _svc_multipliers(classes, codes, class_weight, weights):
    if class_weight is None:
        return None
    if isinstance(class_weight, dict):
        factors = _real_array(_class_factors(classes, class_weight))
    elif isinstance(class_weight, str) and class_weight == "balanced":
        # LinearSVC balances the mass of each original class, before any
        # one-vs-rest split. The pooled negatives still use their row weights.
        mass = np.bincount(codes.view(np.intp), weights=weights)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            factors = mass.sum() / (len(classes) * mass)
    else:
        raise ValueError("class_weight must be None, 'balanced' or a dictionary")
    if factors.shape != classes.shape or not np.isfinite(factors).all() or np.any(factors <= 0.):
        raise ValueError("Expected a finite positive class_weight for every class")
    return factors


class LinearSVC(_Classifier, _Estimator):
    """Linear classifier with sparse, weighted L2 one-vs-rest training."""
    classes_: NDArray[Any]
    coef_: NDArray[np.float64]
    intercept_: NDArray[np.float64]
    n_iter_: int
    converged_: bool | None
    violation_: float | None
    _params = ("penalty", "loss", "dual", "tol", "C", "multi_class", "fit_intercept",
               "intercept_scaling", "class_weight", "max_iter")

    def __init__(self, penalty: Literal["l1", "l2"] = "l2",
                 loss: Literal["hinge", "squared_hinge"] = "squared_hinge", *,
                 dual: bool | np.bool_ | Literal["auto"] = "auto",
                 tol: _RealParameter = 1e-4, C: _RealParameter = 1.0,
                 multi_class: Literal["ovr", "crammer_singer"] = "ovr",
                 fit_intercept: bool | np.bool_ = True, intercept_scaling: _RealParameter = 1,
                 class_weight: dict[Any, float] | Literal["balanced"] | None = None,
                 max_iter: int | np.integer[Any] = 1000) -> None:
        self.penalty, self.loss, self.tol, self.C = penalty, loss, tol, C
        self.dual, self.multi_class, self.class_weight = dual, multi_class, class_weight
        self.fit_intercept, self.intercept_scaling, self.max_iter = fit_intercept, intercept_scaling, max_iter

    @property
    def _sparse_input(self):
        return self.penalty == "l2" and self.multi_class == "ovr"

    def fit(self: _SVC, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _SVC:
        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None")
        if not isinstance(self.dual, (bool, np.bool_)) and self.dual != "auto":
            raise ValueError("dual must be a boolean or 'auto'")
        if self.penalty not in ("l1", "l2") or self.loss not in ("hinge", "squared_hinge"):
            raise ValueError("Expected an l1 or l2 penalty and hinge or squared_hinge loss")
        if self.multi_class not in ("ovr", "crammer_singer"):
            raise ValueError("Expected multi_class='ovr' or 'crammer_singer'")
        if self.multi_class == "ovr":
            if self.loss == "hinge" and (self.penalty == "l1" or not self.dual):
                raise ValueError("hinge requires penalty='l2' and dual=True or 'auto'")
            if self.penalty == "l1" and self.dual != "auto" and self.dual:
                raise ValueError("penalty='l1' requires dual=False or 'auto'")
        x = self._checked_matrix(X)
        classes, codes = _linear_labels(y)
        if len(codes) != x.shape[0]:
            raise ValueError("Expected one label per row")
        if len(classes) < 2:
            raise ValueError("LinearSVC needs at least 2 classes, but got only one class")
        solver = _linear_solver(self)
        if self._sparse_input:
            weights = _svm_sample_weights(sample_weight, len(codes))
            factors = _svc_multipliers(classes, codes, self.class_weight, weights)
            loss = (float(self.C), self.loss == "squared_hinge")
            model, steps, violation, converged = _native.Responses.svc(
                _features(x), codes, loss, solver, factors, weights)
            if not converged:
                warnings.warn(f"LinearSVC reached max_iter with violation {violation:.3g}",
                              RuntimeWarning, stacklevel=2)
        else:
            _require_full("LinearSVC with L1 or Crammer-Singer")
            if hasattr(x, "tocsr") or sample_weight is not None:
                raise ValueError("L1 and Crammer-Singer fits do not support sparse X or sample_weight")
            factors = _svc_multipliers(classes, codes, self.class_weight, None)
            model, steps = _native.ferro_linear_svc(
                _array(x), codes, float(self.C), solver, self.multi_class == "crammer_singer", factors)
            violation = converged = None
        self.coef_, self.intercept_ = model.parameters()
        self.classes_, self.n_iter_ = classes, steps
        self.violation_, self.converged_ = violation, converged
        return self._store(model, x)

    def decision_function(self, X: _Rows) -> NDArray[np.float64]:
        scores = self._fitted().decision_svc(_features(self._checked_matrix(X, self.n_features_in_)))
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict(self, X: _Rows) -> NDArray[Any]:
        scores = self.decision_function(X)
        codes = (scores > 0.).astype(np.intp) if scores.ndim == 1 else scores.argmax(axis=1)
        return self.classes_[codes]

    if TYPE_CHECKING:
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...


class LinearSVR(_Regressor, _Estimator):
    """Linear support vector regression with a regularized intercept and sparse row updates."""
    _sparse_input = True
    coef_: NDArray[np.float64]
    intercept_: NDArray[np.float64]
    n_iter_: int
    converged_: bool
    violation_: float
    _params = ("epsilon", "tol", "C", "loss", "fit_intercept", "intercept_scaling", "max_iter")

    def __init__(self, *, epsilon=0.0, tol=1e-4, C=1.0, loss="epsilon_insensitive",
                 fit_intercept=True, intercept_scaling=1.0, max_iter=1000):
        self.epsilon, self.tol, self.C, self.loss = epsilon, tol, C, loss
        self.fit_intercept, self.intercept_scaling, self.max_iter = fit_intercept, intercept_scaling, max_iter

    def fit(self: _SVR, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _SVR:
        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None")
        if self.loss not in ("epsilon_insensitive", "squared_epsilon_insensitive"):
            raise ValueError("Unknown LinearSVR loss")
        if not isinstance(self.epsilon, Real):
            raise ValueError("epsilon must be a real number")
        solver = _linear_solver(self)
        x = _features(self._checked_matrix(X))
        target = _svr_target(y, x.shape[0])
        weights = _svm_sample_weights(sample_weight, x.shape[0])
        loss = (float(self.C), float(self.epsilon), self.loss == "squared_epsilon_insensitive")
        model, steps, violation, converged = _native.Linear.svr(x, target, loss, solver, weights)
        if not converged:
            warnings.warn(f"LinearSVR reached max_iter with violation {violation:.3g}",
                          RuntimeWarning, stacklevel=2)
        coef, intercept = model.parameters()
        self.coef_, self.intercept_ = np.asarray(coef), np.array([intercept])
        self.n_iter_, self.violation_, self.converged_ = steps, violation, converged
        return self._store(model, x)

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        model = self._fitted()
        return model.predict_svr(_features(self._checked_matrix(X, self.n_features_in_)))

    if TYPE_CHECKING:
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...


def _kernel_gamma(x, kernel, gamma):
    if isinstance(gamma, Real) and 0. <= float(gamma) < np.inf:
        return float(gamma)
    if not isinstance(gamma, str) or gamma not in ("scale", "auto"):
        raise ValueError("gamma must be 'scale', 'auto' or a finite nonnegative number")
    if kernel in ("linear", "precomputed"):
        return 0.
    if gamma == "auto":
        return 1. / x.shape[1]
    # Use the same two passes in row order for both layouts. Count all
    # zeros together, including explicitly stored ones. E[X²] - E[X]² can
    # erase the variance of a nearly constant feature.
    values = x.data if hasattr(x, "tocsr") else x.ravel()
    if np.count_nonzero(values) != values.size:
        values = values[values != 0.]
    size = x.shape[0] * x.shape[1]
    # Summing identical decimals can produce a mean different from every
    # reading. A nonzero constant must also occupy every sparse coordinate.
    if size and values.size == size and values[0] == values[-1] and np.isfinite(values[0]):
        if values.min() == values.max():
            return 1.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mean = values.sum() / size
        ss = np.square(values - mean).sum()
        if size > values.size:
            ss += (size - values.size) * (mean * mean)
        scale = 1. if ss == 0. else 1. / (x.shape[1] * (ss / size))
    if not 0. < scale < np.inf:
        raise ValueError("Invalid scaled gamma; check for NaN, infinity or extreme feature values")
    return float(scale)


class _KernelRows(_KernelSvm):
    """Validate kernel settings and preserve training row IDs across layouts."""
    max_iter: int | np.integer[Any]
    _pairwise_input = property(lambda self: self.kernel == "precomputed")
    _sparse_input = property(lambda self: not self._pairwise_input)
    support_: NDArray[np.intp]
    fit_status_: int
    shape_fit_: tuple[int, int]

    def _prepare(self, X, sample_weight, *loss_params):
        if self.kernel not in ("linear", "rbf", "poly", "sigmoid", "precomputed"):
            raise ValueError("Expected a linear, rbf, poly, sigmoid or precomputed kernel")
        if not isinstance(self.shrinking, (bool, np.bool_)):
            raise ValueError("shrinking must be boolean")
        for name in (*loss_params, "tol", "coef0", "cache_size"):
            value = getattr(self, name)
            if not isinstance(value, Real) or not np.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite real number")
        if not 0. < self.cache_size < (int(np.iinfo(np.uintp).max) + 1) // (1 << 20):
            raise ValueError("cache_size must be positive and fit in a byte count")
        degree = _integer(self.degree, "degree", 0)
        limit = _integer(self.max_iter, "max_iter", -1)
        if degree > np.iinfo(np.int32).max or limit > np.iinfo(np.intp).max:
            raise ValueError("degree or max_iter is too large")
        x = self._checked_matrix(X)
        weights = _svm_sample_weights(sample_weight, x.shape[0])
        sparse = hasattr(x, "tocsr")
        if sparse:
            if self._pairwise_input:
                raise ValueError("Sparse precomputed kernels are not supported")
            from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
            # Widen before duplicate reduction and leave the caller's rows intact.
            x = csr_matrix(x.astype(np.float64, copy=False))
            if not x.has_canonical_format:
                x = x.copy()
                x.sum_duplicates()
        else:
            x = np.ascontiguousarray(x, dtype=np.float64)
        gamma = _kernel_gamma(x, self.kernel, self.gamma)
        kernel = (self.kernel, gamma, degree, float(self.coef0))
        solver = (float(self.tol), None if limit < 0 else limit,
                  bool(self.shrinking), int(float(self.cache_size) * (1 << 20)))
        return x, kernel, solver, weights

    def _query(self, X):
        x = self._checked_matrix(X, self.n_features_in_)
        if self._kernel == "precomputed" and hasattr(x, "tocsr"):
            raise ValueError("Sparse precomputed kernels are not supported")
        return _features(x)


class _KernelClassifier(_ClassificationSvm, _KernelRows):
    _constraint: str
    class_weight: str | dict[Any, float] | None
    classes_: NDArray[Any]
    class_weight_: NDArray[np.float64]
    n_iter_: NDArray[np.intp]
    violation_: NDArray[np.float64]

    @property
    def _sparse_input(self):
        return not self._pairwise_input and not self._probability_enabled()

    def fit(self: _KernelSVC, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _KernelSVC:
        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None")
        voting = self._voting()
        probability = self._probability_enabled()
        if probability:
            _require_full(f"{type(self).__name__} with probability=True")
            if self._pairwise_input or hasattr(X, "tocsr") or sample_weight is not None:
                raise ValueError("Probability calibration requires dense features without sample_weight")
            if self.max_iter == 0:
                raise ValueError("Probability calibration requires max_iter=-1 or a positive limit")
        x, kernel, solver, weights = self._prepare(X, sample_weight, self._constraint)
        parameter = float(getattr(self, self._constraint))
        classes, codes = _linear_labels(y)
        if len(codes) != x.shape[0]:
            raise ValueError("Expected one label per row")
        if len(classes) < 2:
            raise ValueError(f"{type(self).__name__} needs at least 2 classes, but got only one class")
        # Unlike LinearSVC, balanced penalties use class frequencies,
        # including rows whose sample weight is zero.
        factors = _class_multipliers(classes, codes, self.class_weight)
        if self._constraint == "C" and np.any(factors <= 0.):
            raise ValueError("Expected a positive class_weight for every class")
        sparse = hasattr(x, "tocsr")
        # Retain the reference's full-precision diagonal for dense data
        # without materializing the Gram matrix. CSR uses sparse self dots.
        norms = None
        if not sparse and self.kernel in ("linear", "poly", "sigmoid"):
            with np.errstate(over="ignore", invalid="ignore"):
                norms = (x[:, None, :] @ x[:, :, None]).ravel()
            if weights is not None:
                # A finite, unused row can overflow its self dot. Like
                # CSR, only require a diagonal for rows in the solver.
                norms[weights == 0.] = 0.
        if self._constraint == "nu":
            # LIBSVM reports class_weight_ for NuSVC but fixes both class
            # masses using nu and the row weights alone.
            fit = _native.KernelSvc.nu(_features(x), codes, kernel, solver, (parameter, weights), norms)
        else:
            fit = _native.KernelSvc.fit(_features(x), codes, kernel, solver,
                                        (parameter, factors, weights), norms)
        model, support, counts, dual, bias, steps, gaps, converged = fit
        limited = not converged or bool(np.any(steps == self.max_iter))
        if limited:
            warnings.warn(f"Solver terminated early (max_iter={self.max_iter})",
                          RuntimeWarning, stacklevel=2)
        backend = None
        if probability:
            # Bound the optional calibrator even for coincident opponents.
            inputs = (x, codes, self.kernel, parameter, kernel[2], kernel[1], "scale", kernel[3])
            settings = (True, solver[0], solver[1] or 100_000, *voting)
            if self._constraint == "nu":
                backend = _native.FerroNuSvc(*inputs, *settings)
            else:
                backend = _native.FerroSvc(*inputs, solver[2], *settings,
                                           factors if self.class_weight is not None else None)
        support = support.view(np.intp)
        vectors = np.empty((0, 0)) if self._pairwise_input else x[support]
        self.dual_coef_ = type(x)(dual) if sparse else dual
        self._calibrator = backend
        self.classes_, self.class_weight_ = classes, factors
        self.support_, self.n_support_, self.support_vectors_ = support, counts, vectors
        self.intercept_, self.n_iter_, self.violation_ = bias, steps.view(np.intp), gaps
        self.fit_status_ = int(limited)
        self.shape_fit_, self._gamma, self._kernel = x.shape, kernel[1], self.kernel
        return self._store(model, x)

    def decision_function(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().decision_function(self._query(X), self._voting()[0] == "ovo")

    def predict(self, X: _Rows) -> NDArray[Any]:
        model = self._fitted()
        shape, ties = self._voting()
        if ties and shape == "ovo":
            raise ValueError("break_ties must be False with 'ovo'")
        return self.classes_[model.predict(self._query(X), ties)]

    if TYPE_CHECKING:
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...


class SVC(_KernelClassifier):
    """Weighted pairwise classification on dense, sparse or precomputed rows.

    ``cache_size`` is in MiB. ``max_iter=-1`` allows 100,000 updates per
    class pair. Optional probability calibration requires dense features
    and the ``full`` build and does not support ``sample_weight``.
    """
    _constraint = "C"
    _params = _KernelSvm._params + ("probability", "cache_size", "class_weight",
                                   "decision_function_shape", "break_ties")

    def __init__(self, *, C=1.0, kernel="rbf", degree=3, gamma="scale", coef0=0.0,
                 shrinking=True, probability="deprecated", tol=1e-3, cache_size=200,
                 class_weight=None, max_iter=-1, decision_function_shape="ovr", break_ties=False):
        self.C, self.kernel, self.degree, self.gamma, self.coef0 = C, kernel, degree, gamma, coef0
        self.shrinking, self.probability, self.tol, self.max_iter = shrinking, probability, tol, max_iter
        self.cache_size, self.class_weight = cache_size, class_weight
        self.decision_function_shape, self.break_ties = decision_function_shape, break_ties


class NuSVC(_KernelClassifier):
    """Nu classification on dense, sparse or precomputed rows.

    ``nu`` in (0, 1] sets each class's share of the pair's total sample
    weight. ``class_weight_`` reports the requested multipliers but leaves
    the constrained masses unchanged. ``cache_size`` is in MiB. ``max_iter=-1``
    allows 100,000 updates per pair. Optional probability calibration
    requires dense, unweighted features and the ``full`` build.
    """
    _constraint = "nu"
    _params = ("nu", "kernel", "degree", "gamma", "coef0", "shrinking", "probability", "tol",
               "cache_size", "class_weight", "max_iter", "decision_function_shape", "break_ties")

    def __init__(self, *, nu=0.5, kernel="rbf", degree=3, gamma="scale", coef0=0.0,
                 shrinking=True, probability="deprecated", tol=1e-3, cache_size=200,
                 class_weight=None, max_iter=-1, decision_function_shape="ovr", break_ties=False):
        self.nu, self.kernel, self.degree, self.gamma, self.coef0 = nu, kernel, degree, gamma, coef0
        self.shrinking, self.probability, self.tol, self.max_iter = shrinking, probability, tol, max_iter
        self.cache_size, self.class_weight = cache_size, class_weight
        self.decision_function_shape, self.break_ties = decision_function_shape, break_ties


class _SupportExpansion(_KernelRows):
    """One signed kernel expansion on original training row IDs."""
    n_iter_: int
    violation_: float

    def _store_expansion(self, model, x, gamma):
        support, dual, intercept, iterations, converged, violation = model.parameters()
        limited = not converged or iterations == self.max_iter
        if limited:
            warnings.warn(f"Solver terminated early (max_iter={self.max_iter})",
                          RuntimeWarning, stacklevel=3)
        support = support.view(np.intp)
        vectors = np.empty((0, 0)) if self._pairwise_input else x[support]
        self.dual_coef_ = type(x)(dual[None, :]) if hasattr(x, "tocsr") else dual[None, :]
        self.support_, self.support_vectors_ = support, vectors
        self.n_support_ = np.array([len(support)], dtype=np.int32)
        self.intercept_ = np.array([intercept])
        self.n_iter_, self.fit_status_, self.violation_ = iterations, int(limited), violation
        self.shape_fit_, self._gamma, self._kernel = x.shape, gamma, self.kernel
        self._store(model, x)

    @property
    def coef_(self) -> NDArray[np.float64] | _SparseRows:
        self._fitted()
        if self._kernel != "linear":
            raise AttributeError("coef_ is available only for the linear kernel")
        return _one_vs_one_coef(self.dual_coef_, self.n_support_, self.support_vectors_)


class _KernelRegressor(_Regressor, _SupportExpansion):
    C: float
    _tube_parameter: str

    def fit(self: _KernelSVR, X: _Rows, y: ArrayLike,
            sample_weight: ArrayLike | None = None) -> _KernelSVR:
        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None")
        param = self._tube_parameter
        x, kernel, solver, weights = self._prepare(X, sample_weight, "C", param)
        target = _svr_target(y, x.shape[0])
        loss = (float(self.C), float(getattr(self, param)))
        train = _native.KernelSvr.nu if param == "nu" else _native.KernelSvr
        model = train(_features(x), target, kernel, loss, solver, weights)
        self._store_expansion(model, x, kernel[1])
        return self

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().predict(self._query(X))

    if TYPE_CHECKING:
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...


class SVR(_KernelRegressor):
    """Epsilon-insensitive regression on dense, sparse or precomputed rows.

    ``sample_weight`` scales each row's penalty on both sides of the
    tube. ``cache_size`` is in MiB; ``max_iter=-1`` allows 100,000 updates.
    """
    _params = _KernelSvm._params + ("epsilon", "cache_size")
    _tube_parameter = "epsilon"

    def __init__(self, *, kernel="rbf", degree=3, gamma="scale", coef0=0.0, tol=1e-3,
                 C=1.0, epsilon=0.1, shrinking=True, cache_size=200, max_iter=-1):
        self.kernel, self.degree, self.gamma, self.coef0 = kernel, degree, gamma, coef0
        self.tol, self.C, self.epsilon = tol, C, epsilon
        self.shrinking, self.cache_size, self.max_iter = shrinking, cache_size, max_iter


class NuSVR(_KernelRegressor):
    """Learn the tube width on dense, sparse or precomputed rows.

    ``nu`` in (0, 1] fixes the dual mass on each side of the tube.
    ``sample_weight`` sets relative row penalties. ``cache_size`` is in
    MiB and ``max_iter=-1`` allows up to 100,000 pair updates.
    """
    _params = ("nu", "C", "kernel", "degree", "gamma", "coef0", "shrinking", "tol",
               "cache_size", "max_iter")
    _tube_parameter = "nu"

    def __init__(self, *, nu=0.5, C=1.0, kernel="rbf", degree=3, gamma="scale", coef0=0.0,
                 shrinking=True, tol=1e-3, cache_size=200, max_iter=-1):
        self.nu, self.C, self.kernel, self.degree = nu, C, kernel, degree
        self.gamma, self.coef0, self.tol = gamma, coef0, tol
        self.shrinking, self.cache_size, self.max_iter = shrinking, cache_size, max_iter

    @property
    def epsilon_(self) -> float:
        """Fitted nonnegative half-width from the two kernel optimality levels."""
        return self._fitted().epsilon


class OneClassSVM(_SupportExpansion):
    """Estimate a weighted support boundary on dense or sparse rows.

    A positive decision is an inlier. Zero belongs to the outliers.
    ``cache_size`` limits cached kernel rows in MiB. ``max_iter=-1``
    uses the native ceiling of 100,000 pair updates.
    """
    _estimator_type = "outlier_detector"
    _params = ("kernel", "degree", "gamma", "coef0", "tol", "nu", "shrinking", "cache_size", "max_iter")
    offset_: NDArray[np.float64]

    def __init__(self, *,
                 kernel: Literal["linear", "rbf", "poly", "sigmoid", "precomputed"] = "rbf",
                 degree: int | np.integer[Any] = 3,
                 gamma: _RealParameter | Literal["scale", "auto"] = "scale",
                 coef0: _RealParameter = 0.0, tol: _RealParameter = 1e-3,
                 nu: _RealParameter = 0.5, shrinking: bool | np.bool_ = True,
                 cache_size: _RealParameter = 200, max_iter: int | np.integer[Any] = -1) -> None:
        self.kernel, self.degree, self.gamma, self.coef0 = kernel, degree, gamma, coef0
        self.tol, self.nu, self.shrinking, self.max_iter = tol, nu, shrinking, max_iter
        self.cache_size = cache_size

    def fit(self: _OneClass, X: _Rows, y: object = None,
            sample_weight: ArrayLike | None = None) -> _OneClass:
        x, kernel, solver, weights = self._prepare(X, sample_weight, "nu")
        model = _native.OneClass(_features(x), kernel, (float(self.nu), *solver), weights)
        self._store_expansion(model, x, kernel[1])
        self.offset_ = -self.intercept_
        return self

    def fit_predict(self, X: _Rows, y: object = None, *,
                    sample_weight: ArrayLike | None = None) -> NDArray[np.intp]:
        return self.fit(X, y, sample_weight=sample_weight).predict(X)

    def predict(self, X: _Rows) -> NDArray[np.intp]:
        return np.where(self.decision_function(X) > 0., 1, -1)

    def _scores(self, X: _Rows, decision: bool) -> NDArray[np.float64]:
        return self._fitted().scores(self._query(X), decision)

    def decision_function(self, X: _Rows) -> NDArray[np.float64]:
        return self._scores(X, True)

    def score_samples(self, X: _Rows) -> NDArray[np.float64]:
        return self._scores(X, False)
