"""Feed-forward networks and persistent Bernoulli models."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (
    _array, _Classifier, _Estimator, _features, _integer, _label_array, _real_array, _Regressor, _seed,
    _Transformer, _weight_vector,
)
from ._row_types import _Rows

_R = TypeVar("_R", bound="BernoulliRBM")
_M = TypeVar("_M", bound="_MlpBase")
_C = TypeVar("_C", bound="MLPClassifier")
_G = TypeVar("_G", bound="MLPRegressor")


class _MlpBase(_Estimator):
    _sparse_input = True
    loss_curve_: list[float]
    loss_: float
    t_: int
    n_iter_: int
    n_layers_: int
    n_outputs_: int
    out_activation_: str
    validation_scores_: list[float] | None
    best_validation_score_: float | None
    best_loss_: float | None
    _params = (
        "hidden_layer_sizes", "activation", "solver", "alpha", "batch_size",
        "learning_rate", "learning_rate_init", "power_t", "max_iter", "shuffle",
        "random_state", "tol", "verbose", "warm_start", "momentum", "nesterovs_momentum",
        "early_stopping", "validation_fraction", "beta_1", "beta_2", "epsilon", "n_iter_no_change",
    )

    def __init__(self, hidden_layer_sizes: int | Sequence[int] = (100,),
                 activation: Literal["identity", "logistic", "tanh", "relu"] = "relu", *,
                 solver: Literal["adam", "sgd"] = "adam", alpha: float = 1e-4,
                 batch_size: int | Literal["auto"] = "auto",
                 learning_rate: Literal["constant", "invscaling", "adaptive"] = "constant",
                 learning_rate_init: float = 1e-3, power_t: float = .5,
                 max_iter: int = 200, shuffle: bool = True,
                 random_state: int | np.random.RandomState | None = None, tol: float = 1e-4,
                 verbose: bool = False, warm_start: bool = False, momentum: float = .9,
                 nesterovs_momentum: bool = True, early_stopping: bool = False,
                 validation_fraction: float = .1, beta_1: float = .9, beta_2: float = .999,
                 epsilon: float = 1e-8, n_iter_no_change: int = 10) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.learning_rate_init = learning_rate_init
        self.power_t = power_t
        self.max_iter = max_iter
        self.shuffle = shuffle
        self.tol = tol
        self.verbose = verbose
        self.warm_start = warm_start
        self.momentum = momentum
        self.nesterovs_momentum = nesterovs_momentum
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.beta_1, self.beta_2 = beta_1, beta_2
        self.epsilon = epsilon
        self.n_iter_no_change = n_iter_no_change

    def _train(self: _M, X: _Rows, y: NDArray[Any], classes: int | None,
               sample_weight: ArrayLike | None, partial: bool) -> _M:
        if partial and self.early_stopping:
            raise ValueError("partial_fit does not support early_stopping=True")
        x = _features(X)
        weights = _weight_vector(sample_weight, x.shape[0])
        sizes = self.hidden_layer_sizes
        if isinstance(sizes, (int, np.integer)):
            sizes = (sizes,)
        layers = [_integer(n, "hidden_layer_sizes", 1) for n in sizes]
        batch = 200 if self.batch_size == "auto" else _integer(self.batch_size, "batch_size", 1)
        epochs = _integer(self.max_iter, "max_iter", 1)
        patience = _integer(self.n_iter_no_change, "n_iter_no_change", 1)
        if not 0 <= self.momentum <= 1 or not 0 <= self.beta_1 < 1 or not 0 <= self.beta_2 < 1:
            raise ValueError("Invalid momentum or Adam decay rate")
        if not 0 <= self.validation_fraction < 1 or not 0 < self.epsilon < np.inf:
            raise ValueError("Invalid validation_fraction or epsilon")
        options = (layers, self.activation, self.alpha, self.learning_rate_init, batch,
                   1 if partial else epochs, self.tol, patience, bool(self.shuffle), _seed(self.random_state))
        solver = (self.solver, self.learning_rate, self.power_t, self.momentum, bool(self.nesterovs_momentum),
                  self.beta_1, self.beta_2, self.epsilon, self.validation_fraction if self.early_stopping else None)
        if (partial or self.warm_start) and hasattr(self, "_model"):
            model = self._model
            previous = len(self.loss_curve_)
            model.update(x, y, weights, options, solver, partial)
        else:
            previous = 0
            model = _native.Mlp(x, y, classes, weights, options, solver)
        losses, scores, self.t_ = model.history()
        self.loss_curve_ = losses
        self.loss_ = losses[-1]
        self.n_iter_ = len(losses) - previous
        self.n_layers_ = len(layers) + 2
        if y.ndim == 2:
            self.n_outputs_ = y.shape[1]
            self.out_activation_ = "identity" if classes is None else "logistic"
        else:
            self.n_outputs_ = classes if classes is not None and classes > 2 else 1
            self.out_activation_ = "identity" if classes is None else ("logistic" if classes <= 2 else "softmax")
        self.validation_scores_ = scores or None
        self.best_validation_score_ = max(scores) if scores else None
        self.best_loss_ = None if scores else min(losses)
        if self.verbose:
            for i, loss in enumerate(losses[previous:], 1):
                print(f"Iteration {i}, loss = {loss:.8f}")
        return self._store(model, x)

    @property
    def coefs_(self) -> list[NDArray[np.float64]]:
        return self._fitted().coefs

    @property
    def intercepts_(self) -> list[NDArray[np.float64]]:
        return self._fitted().intercepts


class MLPClassifier(_Classifier, _MlpBase):
    """Feed-forward classifier for class labels or a matrix of binary indicators."""
    classes_: NDArray[Any]

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_label = True
        return tags

    def _targets(self, y: ArrayLike, known: NDArray[Any] | None = None
                 ) -> tuple[NDArray[Any], NDArray[np.uintp]]:
        target = _label_array(y)
        if target.ndim == 2 and target.shape[1] > 1:
            if target.dtype.kind not in "biuf" or not np.all((target == 0) | (target == 1)):
                raise ValueError("Expected a binary indicator matrix")
            labels = np.arange(target.shape[1])
            if known is not None and not np.array_equal(labels, known):
                raise ValueError("classes must match the indicator column indices")
            return labels, target.astype(np.uintp, copy=False)
        if target.ndim == 2 and target.shape[1] == 1:
            target = target[:, 0]
        if known is not None:
            return known, self._known_labels(target, known)
        return self._labels(target)

    def fit(self: _C, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _C:
        classes, codes = self._targets(y)
        if self.warm_start and hasattr(self, "classes_") and not np.array_equal(classes, self.classes_):
            raise ValueError("warm_start requires the same classes")
        self._train(X, codes, len(classes), sample_weight, False)
        self.classes_ = classes
        return self

    def partial_fit(self: _C, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None,
                    classes: ArrayLike | None = None) -> _C:
        known = getattr(self, "classes_", None)
        if classes is not None:
            declared, _ = self._labels(classes)
            if known is not None and not np.array_equal(declared, known):
                raise ValueError("classes differ from the previous call")
            known = declared
        if known is None:
            raise ValueError("classes must be passed on the first call to partial_fit")
        labels, codes = self._targets(y, known)
        self._train(X, codes, len(labels), sample_weight, True)
        self.classes_ = labels
        return self

    def predict(self, X: _Rows) -> NDArray[Any]:
        codes = self._fitted().predict(_features(X))
        if codes.ndim == 2:
            return codes.view(np.intp)
        return self.classes_[codes]

    def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        """Weighted accuracy, counting a multilabel row only if all labels match."""
        from .metrics import accuracy_score
        predicted = self.predict(X)
        target = _label_array(y)
        if predicted.ndim == 1:
            if target.ndim == 2 and target.shape[1] == 1:
                target = target[:, 0]
            return accuracy_score(target, predicted, sample_weight=sample_weight)
        if target.shape != predicted.shape:
            raise ValueError("Expected matching indicator matrices")
        _, codes = self._targets(target, self.classes_)
        correct = np.all(codes == predicted, axis=1)
        return accuracy_score(np.ones_like(correct), correct, sample_weight=sample_weight)

    def predict_proba(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().predict_proba(_features(X))

    def predict_log_proba(self, X: _Rows) -> NDArray[np.float64]:
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))


class MLPRegressor(_Regressor, _MlpBase):
    """Fit one or more linear outputs with shared hidden layers and squared loss."""
    @staticmethod
    def _response(y: ArrayLike) -> NDArray[np.float64]:
        values = _real_array(y)
        if values.ndim == 2 and values.shape[1]:
            return values[:, 0] if values.shape[1] == 1 else values
        if values.ndim != 1:
            raise ValueError("Expected a target vector or matrix")
        return values

    def fit(self: _G, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _G:
        return self._train(X, self._response(y), None, sample_weight, False)

    def partial_fit(self: _G, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _G:
        return self._train(X, self._response(y), None, sample_weight, True)

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().predict(_features(X))

    def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        from .metrics import r2_score
        return r2_score(y, self.predict(X), sample_weight=sample_weight)


_RbmArray = NDArray[np.float32] | NDArray[np.float64]


class BernoulliRBM(_Transformer):
    """Bernoulli restricted Boltzmann machine with a persistent sampling chain."""
    _sparse_input = True
    _params = ("n_components", "learning_rate", "batch_size", "n_iter", "random_state")
    _single = False

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def __init__(self, n_components=256, *, learning_rate=0.1, batch_size=10, n_iter=10, random_state=None):
        self.n_components = n_components
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.n_iter = n_iter
        self.random_state = random_state

    def _train(self: _R, X: Any, partial: bool) -> _R:
        rows = X if hasattr(X, "dtype") else np.asarray(X)
        x = _features(rows)
        options = (
            _integer(self.n_components, "n_components", 1),
            float(self.learning_rate), _integer(self.batch_size, "batch_size", 1),
            _integer(self.n_iter, "n_iter", 0),
        )
        if partial and hasattr(self, "_model"):
            self._model.update(x, options[1])
            return self
        # A fresh partial_fit initializes the persistent chain in float64.
        single = not partial and rows.dtype == np.float32
        model = _native.Rbm(x, (*options, _seed(self.random_state)), partial, single)
        self._single = single
        return self._store(model, x)

    def fit(self: _R, X: Any, y: Any = None) -> _R:
        return self._train(X, False)

    def partial_fit(self: _R, X: Any, y: Any = None) -> _R:
        """Process every supplied row in one update, keeping the original chain size."""
        return self._train(X, True)

    def transform(self, X: Any) -> _RbmArray:  # type: ignore[override]
        model = self._fitted()
        rows = X if hasattr(X, "dtype") else np.asarray(X)
        result = model.transform(_features(rows))
        return result.astype(np.float32) if self._single and rows.dtype == np.float32 else result

    def gibbs(self, v: Any) -> NDArray[np.bool_]:
        return self._fitted().gibbs(_features(v))

    def score_samples(self, X: Any) -> _RbmArray:
        model = self._fitted()
        rows = X if hasattr(X, "dtype") else np.asarray(X)
        scores = model.score_samples(_features(rows), _seed(self.random_state))
        single = self._single and rows.dtype == np.float32 and not hasattr(rows, "tocsr")
        return scores.astype(np.float32) if single else scores

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        width = self._fitted().width
        if input_features is not None and len(np.asarray(input_features)) != self.n_features_in_:
            raise ValueError("Expected one name per feature")
        return np.asarray([f"bernoullirbm{i}" for i in range(width)], dtype=object)

    @property
    def components_(self) -> _RbmArray:
        return self._parameters(self._fitted().components)

    @property
    def intercept_hidden_(self) -> _RbmArray:
        return self._parameters(self._fitted().hidden)

    @property
    def intercept_visible_(self) -> _RbmArray:
        return self._parameters(self._fitted().visible)

    @property
    def h_samples_(self) -> _RbmArray:
        return self._parameters(self._fitted().chain)

    def _parameters(self, values: NDArray[np.float64]) -> _RbmArray:
        return values.astype(np.float32) if self._single else values
