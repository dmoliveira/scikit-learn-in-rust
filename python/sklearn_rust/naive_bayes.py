"""Incremental naive Bayes models in fitted class order."""
from numbers import Real
from typing import TYPE_CHECKING, Any, TypeVar
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _array, _Classifier, _features, _prepared_input, _weight_vector
from ._row_types import _Rows

_Gaussian = TypeVar("_Gaussian", bound="GaussianNB")
_Count = TypeVar("_Count", bound="_IncrementalNB")
_Discrete = TypeVar("_Discrete", bound="_DiscreteNB")


class _BaseNB(_Classifier):
    classes_: NDArray[Any]
    _input = staticmethod(_array)

    def _batch_labels(self, y, classes):
        if not hasattr(self, "_model"):
            if classes is None:
                raise ValueError("Supply classes for the first batch")
            labels, _ = self._labels(classes)
            if len(labels) != len(classes):
                raise ValueError("Declare each class only once")
        else:
            labels = self.classes_
            if classes is not None and not np.array_equal(np.unique(classes), labels):
                raise ValueError("Classes cannot change during partial_fit")
        return labels, self._known_labels(y, labels)

    @property
    def class_count_(self) -> NDArray[np.float64]:
        return np.asarray(self._fitted().class_count())

    def predict_log_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        return self._fitted().probabilities(self._input(X), True)

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        return self._fitted().probabilities(self._input(X), False)

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        codes = self.predict_log_proba(X).argmax(axis=1)
        return self.classes_[codes]


class GaussianNB(_BaseNB):
    """Gaussian likelihoods with optional fixed priors and per-batch variance smoothing."""
    _params = ("priors", "var_smoothing")

    def __init__(self, *, priors=None, var_smoothing=1e-9):
        self.priors = priors
        self.var_smoothing = var_smoothing

    def __setstate__(self, state):
        # The v0.3.0 native stream knew only the observed labels. Its
        # wrapper also holds classes that have not arrived yet.
        if isinstance(state.get("_model"), _native.Bayes):
            state["_model"] = state["_model"].as_batch(len(state["classes_"]))
        state.setdefault("priors", None)
        state.setdefault("var_smoothing", 1e-9)
        self.__dict__.update(state)

    def _start(self, X, labels, codes, sample_weight):
        x = _array(X)
        weights = _weight_vector(sample_weight, len(x))
        priors = None if self.priors is None else _array(self.priors)
        if priors is not None and priors.shape != labels.shape:
            raise ValueError("Expected one prior per class")
        model = _native.BatchBayes(x, codes, len(labels), self.var_smoothing, priors, weights)
        self.classes_ = labels
        return self._store(model, x)

    def fit(self: _Gaussian, X: ArrayLike, y: ArrayLike,
            sample_weight: ArrayLike | None = None) -> _Gaussian:
        return self._start(X, *self._labels(y), sample_weight)

    def partial_fit(self: _Gaussian, X: ArrayLike, y: ArrayLike, classes: ArrayLike | None = None,
                    sample_weight: ArrayLike | None = None) -> _Gaussian:
        labels, codes = self._batch_labels(y, classes)
        if not hasattr(self, "_model"):
            return self._start(X, labels, codes, sample_weight)
        x = _array(X)
        self._model.update(x, codes, self.var_smoothing, _weight_vector(sample_weight, len(x)))
        return self

    @property
    def class_prior_(self) -> NDArray[np.float64]:
        return self._fitted().class_prior()

    @property
    def theta_(self) -> NDArray[np.float64]:
        return self._fitted().mean()

    @property
    def var_(self) -> NDArray[np.float64]:
        return self._fitted().variance()

    @property
    def epsilon_(self) -> float:
        return self._fitted().epsilon()

    def predict_joint_log_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        return self._fitted().joint_log_proba(_array(X))


class _IncrementalNB(_BaseNB):
    if TYPE_CHECKING:
        # Each concrete model packs its own settings for the native update.
        def _settings(self, alpha: float) -> tuple[object, ...]: ...

    def _input(self, X, *, reset=False):
        if self._sparse_input and isinstance(X, _native.Input):
            return _prepared_input(X, None if reset else self.n_features_in_)
        x = self._checked_matrix(X, None if reset else self.n_features_in_)
        if self._sparse_input:
            return _features(x)
        if hasattr(x, "tocsr"):
            raise ValueError("CategoricalNB requires dense category codes; sparse input is unsupported")
        return _array(x)

    def __setstate__(self, state):
        # Earlier models stored the effective smoothing in the native fit.
        # Keep using the supplied value on the next batch as well.
        state.setdefault("force_alpha", True)
        state.setdefault("class_prior", None)
        state.setdefault("fit_prior", True)
        self.__dict__.update(state)

    def _alpha(self):
        if not isinstance(self.force_alpha, (bool, np.bool_)):
            raise ValueError("force_alpha must be a boolean")
        if not isinstance(self.alpha, Real):
            raise ValueError("alpha must be a nonnegative scalar")
        if not self.force_alpha and 0 <= self.alpha < 1e-10:
            warnings.warn("alpha too small will result in numeric errors, setting alpha = "
                          "1.0e-10. Use `force_alpha=True` to keep alpha unchanged.", stacklevel=3)
            return 1e-10
        return self.alpha

    def _prior(self):
        if self.class_prior is None:
            return None
        masses = _array(self.class_prior)
        if masses.ndim != 1:
            raise ValueError("Expected a vector of class priors")
        return masses

    def _start(self, X, labels, codes, alpha, sample_weight):
        x = self._input(X, reset=True)
        weights = _weight_vector(sample_weight, len(codes))
        model = self._factory(x, codes, len(labels), self._settings(alpha), self._prior(), weights)
        self.classes_ = labels
        return self._store(model, x)

    def fit(self: _Count, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _Count:
        """Count rows with optional nonnegative weights of positive finite total."""
        return self._start(X, *self._labels(y), self._alpha(), sample_weight)

    def partial_fit(self: _Count, X: ArrayLike, y: ArrayLike, classes: ArrayLike | None = None,
                    sample_weight: ArrayLike | None = None) -> _Count:
        """Add this batch's weighted counts. Declare all classes on the first call."""
        labels, codes = self._batch_labels(y, classes)
        alpha = self._alpha()
        if not hasattr(self, "_model"):
            return self._start(X, labels, codes, alpha, sample_weight)
        weights = _weight_vector(sample_weight, len(codes))
        self._model.update(self._input(X), codes, self._settings(alpha), self._prior(), weights)
        return self

    @property
    def class_log_prior_(self) -> NDArray[np.float64]:
        return np.asarray(self._fitted().class_log_prior())


class CategoricalNB(_IncrementalNB):
    """Dense nonnegative integer category codes, one code per feature."""
    _positive_input = True
    _factory = _native.Categories
    _params = ("alpha", "force_alpha", "fit_prior", "class_prior", "min_categories")

    def __init__(self, *, alpha=1.0, force_alpha=True, fit_prior=True, class_prior=None, min_categories=None):
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior
        self.min_categories = min_categories

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.categorical = True
        return tags

    def _settings(self, alpha):
        sizes = ()
        if self.min_categories is not None:
            n = np.atleast_1d(self.min_categories)
            if n.ndim != 1 or n.dtype.kind not in "iu" or not n.size or np.any(n < 0):
                raise ValueError("Expected nonnegative integer category counts")
            sizes = tuple(n.tolist())
        return alpha, self.fit_prior, sizes

    @property
    def n_categories_(self) -> NDArray[np.intp]:
        return np.asarray(self._fitted().n_categories(), dtype=np.intp)


class _DiscreteNB(_IncrementalNB):
    _factory = _native.Discrete

    if TYPE_CHECKING:
        # Only the three word-count models also accept sparse training and
        # query rows. They share the dense implementations through _input.
        def fit(self: _Discrete, X: _Rows, y: ArrayLike,
                sample_weight: ArrayLike | None = None) -> _Discrete: ...
        def partial_fit(self: _Discrete, X: _Rows, y: ArrayLike, classes: ArrayLike | None = None,
                        sample_weight: ArrayLike | None = None) -> _Discrete: ...
        def predict(self, X: _Rows) -> NDArray[Any]: ...
        def predict_log_proba(self, X: _Rows) -> NDArray[np.float64]: ...
        def predict_proba(self, X: _Rows) -> NDArray[np.float64]: ...
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...

    @property
    def feature_count_(self) -> NDArray[np.float64]:
        return self._fitted().feature_count()

    @property
    def feature_log_prob_(self) -> NDArray[np.float64]:
        return self._fitted().feature_log_prob()


class BernoulliNB(_DiscreteNB):
    """Use presence and absence. Set binarize=None for already binary inputs."""
    _sparse_input = True
    _params = ("alpha", "force_alpha", "binarize", "fit_prior", "class_prior")

    def __init__(self, *, alpha=1.0, force_alpha=True, binarize=0.0, fit_prior=True, class_prior=None):
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.binarize = binarize
        self.fit_prior = fit_prior
        self.class_prior = class_prior

    def _settings(self, alpha):
        return "binary", alpha, self.fit_prior, self.binarize, False


class MultinomialNB(_DiscreteNB):
    """Train on nonnegative feature counts or fractional weights."""
    _positive_input = True
    _sparse_input = True
    _params = ("alpha", "force_alpha", "fit_prior", "class_prior")

    def __init__(self, *, alpha=1.0, force_alpha=True, fit_prior=True, class_prior=None):
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior

    def _settings(self, alpha):
        return "counts", alpha, self.fit_prior, None, False


class ComplementNB(_DiscreteNB):
    """Score from counts outside each class. Multiclass scores omit the fitted prior."""
    _positive_input = True
    _sparse_input = True
    _params = ("alpha", "force_alpha", "fit_prior", "class_prior", "norm")

    def __init__(self, *, alpha=1.0, force_alpha=True, fit_prior=True, class_prior=None, norm=False):
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior
        self.norm = norm

    def _settings(self, alpha):
        return "complement", alpha, self.fit_prior, None, self.norm
