"""Incremental naive Bayes models in fitted class order."""
import numpy as np

from . import _native
from ._base import _array, _Classifier, _features, _weight_vector


class _BaseNB(_Classifier):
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
    def class_count_(self):
        return np.asarray(self._fitted().class_count())

    def predict_log_proba(self, X):
        return self._fitted().probabilities(self._input(X), True)

    def predict_proba(self, X):
        return self._fitted().probabilities(self._input(X), False)

    def predict(self, X):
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

    def fit(self, X, y, sample_weight=None):
        return self._start(X, *self._labels(y), sample_weight)

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        labels, codes = self._batch_labels(y, classes)
        if not hasattr(self, "_model"):
            return self._start(X, labels, codes, sample_weight)
        x = _array(X)
        self._model.update(x, codes, self.var_smoothing, _weight_vector(sample_weight, len(x)))
        return self

    @property
    def class_prior_(self):
        return self._fitted().class_prior()

    @property
    def theta_(self):
        return self._fitted().mean()

    @property
    def var_(self):
        return self._fitted().variance()

    @property
    def epsilon_(self):
        return self._fitted().epsilon()

    def predict_joint_log_proba(self, X):
        return self._fitted().joint_log_proba(_array(X))


class _IncrementalNB(_BaseNB):
    def __setstate__(self, state):
        # Before fixed priors, ComplementNB always used fit_prior=True.
        # Other count models already saved their choice of prior.
        self.__dict__.update(state)
        self.__dict__.setdefault("class_prior", None)
        self.__dict__.setdefault("fit_prior", True)

    def _prior(self):
        if self.class_prior is None:
            return None
        masses = _array(self.class_prior)
        if masses.ndim != 1:
            raise ValueError("Expected a vector of class priors")
        return masses

    def _start(self, X, labels, codes):
        x = self._input(X)
        model = self._factory(x, codes, len(labels), self._settings(), self._prior())
        self.classes_ = labels
        return self._store(model, x)

    def fit(self, X, y):
        return self._start(X, *self._labels(y))

    def partial_fit(self, X, y, classes=None):
        labels, codes = self._batch_labels(y, classes)
        if not hasattr(self, "_model"):
            return self._start(X, labels, codes)
        self._model.update(self._input(X), codes, self._settings(), self._prior())
        return self

    @property
    def class_log_prior_(self):
        return np.asarray(self._fitted().class_log_prior())


class CategoricalNB(_IncrementalNB):
    """Dense nonnegative integer category codes, one code per feature."""
    _factory = _native.Categories
    _params = ("alpha", "fit_prior", "class_prior", "min_categories")

    def __init__(self, *, alpha=1.0, fit_prior=True, class_prior=None, min_categories=None):
        self.alpha = alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior
        self.min_categories = min_categories

    def _settings(self):
        sizes = ()
        if self.min_categories is not None:
            n = np.atleast_1d(self.min_categories)
            if n.ndim != 1 or n.dtype.kind not in "iu" or not n.size or np.any(n < 0):
                raise ValueError("Expected nonnegative integer category counts")
            sizes = tuple(n.tolist())
        return self.alpha, self.fit_prior, sizes

    @property
    def n_categories_(self):
        return np.asarray(self._fitted().n_categories(), dtype=np.intp)


class _DiscreteNB(_IncrementalNB):
    _input = staticmethod(_features)
    _factory = _native.Discrete

    @property
    def feature_count_(self):
        return self._fitted().feature_count()

    @property
    def feature_log_prob_(self):
        return self._fitted().feature_log_prob()


class BernoulliNB(_DiscreteNB):
    """Use presence and absence. Set binarize=None for already binary inputs."""
    _sparse_input = True
    _params = ("alpha", "binarize", "fit_prior", "class_prior")

    def __init__(self, *, alpha=1.0, binarize=0.0, fit_prior=True, class_prior=None):
        self.alpha = alpha
        self.binarize = binarize
        self.fit_prior = fit_prior
        self.class_prior = class_prior

    def _settings(self):
        return "binary", self.alpha, self.fit_prior, self.binarize, False


class MultinomialNB(_DiscreteNB):
    """Train on nonnegative feature counts or fractional weights."""
    _sparse_input = True
    _params = ("alpha", "fit_prior", "class_prior")

    def __init__(self, *, alpha=1.0, fit_prior=True, class_prior=None):
        self.alpha = alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior

    def _settings(self):
        return "counts", self.alpha, self.fit_prior, None, False


class ComplementNB(_DiscreteNB):
    """Score from counts outside each class. Multiclass scores omit the fitted prior."""
    _sparse_input = True
    _params = ("alpha", "fit_prior", "class_prior", "norm")

    def __init__(self, *, alpha=1.0, fit_prior=True, class_prior=None, norm=False):
        self.alpha = alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior
        self.norm = norm

    def _settings(self):
        return "complement", self.alpha, self.fit_prior, None, self.norm
