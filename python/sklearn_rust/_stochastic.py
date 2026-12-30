"""Streaming wrappers. The Rust optimizer owns both last and averaged weights."""
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (
    _array, _class_factors, _Classifier, _Estimator, _features, _integer, _Regressor, _seed,
    _weight_vector,
)
from ._row_types import _Rows

_Count = int | np.integer[Any]
_Flag = bool | np.bool_
_Seed = _Count | np.random.RandomState | None
_Average = _Count | _Flag
_ClassWeight = Literal["balanced"] | dict[Any, float] | None
_OnlineT = TypeVar("_OnlineT", bound="_Online")
_SgdRegressorT = TypeVar("_SgdRegressorT", bound="SGDRegressor")
_SgdClassifierT = TypeVar("_SgdClassifierT", bound="SGDClassifier")
_SgdOutlierT = TypeVar("_SgdOutlierT", bound="SGDOneClassSVM")


class _ProbabilityResponse(Protocol):
    def __call__(self, X: _Rows) -> NDArray[np.float64]: ...


class _Online(_Estimator):
    _params: tuple[str, ...] = (
        "loss", "penalty", "alpha", "l1_ratio", "fit_intercept", "max_iter", "tol",
        "shuffle", "epsilon", "random_state", "learning_rate", "eta0", "power_t",
        "n_iter_no_change", "average",
    )
    _offset = False
    coef_: NDArray[np.float64]
    n_iter_: int
    t_: float

    if TYPE_CHECKING:
        # Options shared by the concrete constructors.
        fit_intercept: _Flag
        shuffle: _Flag
        random_state: _Seed
        average: _Average
        max_iter: _Count
        tol: float | None
        n_iter_no_change: _Count
        learning_rate: str
        eta0: float
        power_t: float

    def _update(self: _OnlineT, X: _Rows, y: ArrayLike | None, weights: ArrayLike | None,
                partial: bool, classes: NDArray[Any] | None = None) -> _OnlineT:
        x = _features(X)
        w = _weight_vector(weights, x.shape[0])
        if w is not None and w.shape != (x.shape[0],):
            raise ValueError("Expected one weight per row")
        previous = getattr(self, "_model", None) if partial else None
        labels = spec = None
        if classes is not None:
            labels, y = y, None
            class_weight = cast(SGDClassifier, self).class_weight
            factors = None
            if isinstance(class_weight, dict):
                factors = _class_factors(classes, class_weight)
            elif class_weight not in (None, "balanced"):
                raise ValueError("class_weight must be None, 'balanced' or a dictionary")
            spec = (len(classes), class_weight == "balanced", factors)
        elif not self._offset:
            y = _array(cast(ArrayLike, y))
            if y.ndim == 2 and y.shape[1] == 1:
                y = y[:, 0]
            if y.ndim != 1:
                raise ValueError("Expected a target vector")
        average = self.average
        if isinstance(average, (bool, np.bool_)):
            avg = 1 if average else None
        else:
            avg = _integer(average, "average", 1)
        schedule = (self.fit_intercept, self.shuffle, _seed(self.random_state), avg,
                    _integer(self.max_iter, "max_iter", 1), self.tol,
                    _integer(self.n_iter_no_change, "n_iter_no_change", 1))
        rate = (self.learning_rate, self.eta0, self.power_t)
        objective: tuple[str, float, str | None, float, float]
        outlier = cast(SGDOneClassSVM, self)
        supervised = cast(SGDClassifier | SGDRegressor, self)
        if self._offset:
            objective = ("one_class", 0., "l2", outlier.nu, 0.)
        else:
            objective = (supervised.loss, supervised.epsilon, supervised.penalty,
                         supervised.alpha, supervised.l1_ratio)
        config = (objective, rate, schedule, spec)
        if previous is None:
            model = _native.Online(x, config, partial, y, labels, w)
        else:
            previous.update(x, config, y, labels, w)
            model = previous
        self.coef_, bias, self.n_iter_, seen = model.parameters()
        if self._offset:
            outlier.offset_ = bias
        else:
            supervised.intercept_ = bias
        if classes is not None:
            cast(SGDClassifier, self).classes_ = classes
        self.t_ = float(seen + 1)
        return self._store(model, x)

    def predict(self, X: _Rows) -> NDArray[Any]:
        return self._fitted().predict(_features(X))


class SGDRegressor(_Online, _Regressor):
    """Weighted linear regression with one pass per partial_fit call."""
    _sparse_input = True
    intercept_: NDArray[np.float64]

    if TYPE_CHECKING:
        def predict(self, X: _Rows) -> NDArray[np.float64]: ...
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...

    def __init__(self, loss: str = "squared_error", *, penalty: str | None = "l2",
                 alpha: float = .0001, l1_ratio: float = .15, fit_intercept: _Flag = True,
                 max_iter: _Count = 1000, tol: float | None = .001, shuffle: _Flag = True,
                 epsilon: float = .1, random_state: _Seed = None, learning_rate: str = "invscaling",
                 eta0: float = .01, power_t: float = .25, n_iter_no_change: _Count = 5,
                 average: _Average = False) -> None:
        self.loss, self.penalty, self.alpha, self.l1_ratio = loss, penalty, alpha, l1_ratio
        self.fit_intercept, self.max_iter, self.tol = fit_intercept, max_iter, tol
        self.shuffle, self.epsilon, self.random_state = shuffle, epsilon, random_state
        self.learning_rate, self.eta0, self.power_t = learning_rate, eta0, power_t
        self.n_iter_no_change, self.average = n_iter_no_change, average

    def fit(self: _SgdRegressorT, X: _Rows, y: ArrayLike,
            sample_weight: ArrayLike | None = None) -> _SgdRegressorT:
        return self._update(X, y, sample_weight, False)

    def partial_fit(self: _SgdRegressorT, X: _Rows, y: ArrayLike,
                    sample_weight: ArrayLike | None = None) -> _SgdRegressorT:
        return self._update(X, y, sample_weight, True)


class SGDClassifier(_Online, _Classifier):
    """Binary and one-vs-rest SGD. Declare all classes on the first partial_fit."""
    _sparse_input = True
    _params: tuple[str, ...] = _Online._params + ("class_weight",)
    intercept_: NDArray[np.float64]
    classes_: NDArray[Any]

    if TYPE_CHECKING:
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...

    def __init__(self, loss: str = "hinge", *, penalty: str | None = "l2", alpha: float = .0001,
                 l1_ratio: float = .15, fit_intercept: _Flag = True, max_iter: _Count = 1000,
                 tol: float | None = .001, shuffle: _Flag = True, epsilon: float = .1,
                 random_state: _Seed = None, learning_rate: str = "optimal", eta0: float = .01,
                 power_t: float = .5, n_iter_no_change: _Count = 5,
                 class_weight: _ClassWeight = None, average: _Average = False) -> None:
        self.loss, self.penalty, self.alpha, self.l1_ratio = loss, penalty, alpha, l1_ratio
        self.fit_intercept, self.max_iter, self.tol = fit_intercept, max_iter, tol
        self.shuffle, self.epsilon, self.random_state = shuffle, epsilon, random_state
        self.learning_rate, self.eta0, self.power_t = learning_rate, eta0, power_t
        self.n_iter_no_change, self.average = n_iter_no_change, average
        self.class_weight = class_weight

    def fit(self: _SgdClassifierT, X: _Rows, y: ArrayLike,
            sample_weight: ArrayLike | None = None) -> _SgdClassifierT:
        classes, codes = self._labels(y)
        return self._update(X, codes, sample_weight, False, classes)

    def partial_fit(self: _SgdClassifierT, X: _Rows, y: ArrayLike, classes: ArrayLike | None = None,
                    sample_weight: ArrayLike | None = None) -> _SgdClassifierT:
        known = getattr(self, "classes_", None)
        if classes is not None:
            supplied, _ = self._labels(classes)
            if known is not None and not np.array_equal(supplied, known):
                raise ValueError("Classes cannot change during partial_fit")
            known = supplied
        if known is None:
            raise ValueError("Supply classes for the first batch")
        codes = self._known_labels(y, known)
        return self._update(X, codes, sample_weight, True, known)

    def predict(self, X: _Rows) -> NDArray[Any]:
        codes = super().predict(X)
        return self.classes_[codes]

    def decision_function(self, X: _Rows) -> NDArray[np.float64]:
        scores = self._fitted().scores(_features(X), False)
        return scores[:, 0] if scores.shape[1] == 1 else scores

    @_Classifier._response_name("predict_proba")
    def _predict_proba(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().scores(_features(X), True)

    @property
    def predict_proba(self) -> _ProbabilityResponse:
        if self.loss not in ("log_loss", "modified_huber"):
            raise AttributeError(f"Probability estimates are not available for loss={self.loss!r}")
        return self._predict_proba

    @_Classifier._response_name("predict_log_proba")
    def _predict_log_proba(self, X: _Rows) -> NDArray[np.float64]:
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))

    @property
    def predict_log_proba(self) -> _ProbabilityResponse:
        if not hasattr(self, "predict_proba"):
            raise AttributeError(f"Log probabilities are not available for loss={self.loss!r}")
        return self._predict_log_proba


class Perceptron(SGDClassifier):
    """Perceptron loss with constant learning rate."""
    _params = ("penalty", "alpha", "l1_ratio", "fit_intercept", "max_iter", "tol", "shuffle",
               "eta0", "random_state", "n_iter_no_change", "class_weight")

    def __init__(self, *, penalty: str | None = None, alpha: float = .0001, l1_ratio: float = .15,
                 fit_intercept: _Flag = True, max_iter: _Count = 1000, tol: float | None = .001,
                 shuffle: _Flag = True, eta0: float = 1., random_state: _Seed = 0,
                 n_iter_no_change: _Count = 5, class_weight: _ClassWeight = None) -> None:
        super().__init__("perceptron", penalty=penalty, alpha=alpha, l1_ratio=l1_ratio,
                         fit_intercept=fit_intercept, max_iter=max_iter, tol=tol, shuffle=shuffle,
                         learning_rate="constant", eta0=eta0, random_state=random_state,
                         n_iter_no_change=n_iter_no_change, class_weight=class_weight)


class SGDOneClassSVM(_Online):
    """Linear outlier detector with a learned offset."""
    _estimator_type = "outlier_detector"
    _sparse_input = True
    _offset = True
    _params = ("nu", "fit_intercept", "max_iter", "tol", "shuffle", "random_state",
               "learning_rate", "eta0", "power_t", "average")
    n_iter_no_change = 5
    offset_: NDArray[np.float64]

    if TYPE_CHECKING:
        def predict(self, X: _Rows) -> NDArray[np.int32]: ...

    def __init__(self, nu: float = .5, fit_intercept: _Flag = True, max_iter: _Count = 1000,
                 tol: float | None = .001, shuffle: _Flag = True, random_state: _Seed = None,
                 learning_rate: str = "optimal", eta0: float = .01, power_t: float = .5,
                 average: _Average = False) -> None:
        self.nu, self.fit_intercept, self.max_iter, self.tol = nu, fit_intercept, max_iter, tol
        self.shuffle, self.random_state, self.average = shuffle, random_state, average
        self.learning_rate, self.eta0, self.power_t = learning_rate, eta0, power_t

    def fit(self: _SgdOutlierT, X: _Rows, y: ArrayLike | None = None,
            sample_weight: ArrayLike | None = None) -> _SgdOutlierT:
        return self._update(X, None, sample_weight, False)

    def partial_fit(self: _SgdOutlierT, X: _Rows, y: ArrayLike | None = None,
                    sample_weight: ArrayLike | None = None) -> _SgdOutlierT:
        return self._update(X, None, sample_weight, True)

    def fit_predict(self, X: _Rows, y: ArrayLike | None = None,
                    sample_weight: ArrayLike | None = None) -> NDArray[np.int32]:
        return self.fit(X, sample_weight=sample_weight).predict(X)

    def decision_function(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().novelty(_features(X), False)

    def score_samples(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().novelty(_features(X), True)
