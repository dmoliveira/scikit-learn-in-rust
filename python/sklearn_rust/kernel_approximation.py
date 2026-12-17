"""Reproducible kernel approximations for dense and CSR observations."""
import warnings
from numbers import Real

import numpy as np
from . import _native
from ._base import _Transformer, _features, _input_names, _integer, _seed, _unpack
from ._sparse import numeric_entries


def _parameter(value, name, *, nonnegative=True):
    if not isinstance(value, Real) or not np.isfinite(float(value)) or (nonnegative and value < 0):
        raise ValueError(f"Invalid {name}")
    return float(value)


class _MapInput(_Transformer):
    def _map_input(self, X, width=None, *, training=False):
        x = self._checked_matrix(X, width)
        if hasattr(x, "tocsr"):
            x = numeric_entries(x)
        elif training:
            # Reject invalid readings before drawing the native seed.
            x = np.asarray(x, dtype=np.float64)
            if not np.isfinite(x).all():
                raise ValueError("Expected finite training data")
        return _features(x)


class _Map(_MapInput):
    def _train(self, X, project):
        x = self._map_input(X, training=True)
        model = self._fit_map(x)
        # Both operations use the same owned input. Publish after all
        # projections, public copies and warnings have succeeded.
        result = model.transform(x) if project else self
        self.__dict__.update(self._attributes(model), _model=model, n_features_in_=x.shape[1])
        return result

    def _attributes(self, model):
        return model.attributes()

    def fit(self, X, y=None):
        return self._train(X, False)

    def fit_transform(self, X, y=None):
        return self._train(X, True)

    def transform(self, X):
        return self._fitted().transform(self._map_input(X, self.n_features_in_))

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        return self._prefixed_names(input_features, self._n_features_out)


class Nystroem(_Map):
    """Learn a low-rank kernel map from a seeded sample of landmark rows."""
    _sparse_input = True
    _params = ("kernel", "gamma", "coef0", "degree", "n_components", "random_state")

    def __init__(self, kernel="rbf", *, gamma=None, coef0=None, degree=None,
                 n_components=100, random_state=None):
        self.kernel = kernel
        self.gamma = gamma
        self.coef0 = coef0
        self.degree = degree
        self.n_components = n_components
        self.random_state = random_state

    def _attributes(self, model):
        attrs = model.attributes()
        attrs["component_indices_"] = attrs["component_indices_"].view(np.intp)
        attrs["components_"] = _unpack(attrs["components_"])
        if attrs["_n_features_out"] < self.n_components:
            warnings.warn("n_components exceeds training size; using all rows", stacklevel=4)
        return attrs

    def _fit_map(self, x):
        m = _integer(self.n_components, "n_components", 1)
        degree = 3 if self.degree is None else _integer(self.degree, "degree", 0)
        opts = (self.kernel, self.gamma, degree, 1. if self.coef0 is None else self.coef0)
        return _native.Landmarks(x, m, _seed(self.random_state), opts)


class RBFSampler(_Map):
    """Random Fourier features for exp(-gamma * squared_distance)."""
    _sparse_input = True
    _params = ("gamma", "n_components", "random_state")

    def __init__(self, *, gamma=1., n_components=100, random_state=None):
        self.gamma = gamma
        self.n_components = n_components
        self.random_state = random_state

    def _fit_map(self, x):
        m = _integer(self.n_components, "n_components", 1)
        gamma = (None if isinstance(self.gamma, str) and self.gamma == "scale"
                 else _parameter(self.gamma, "gamma"))
        return _native.FeatureMap.sample(x, m, _seed(self.random_state), gamma, None)


class SkewedChi2Sampler(_Map):
    """Random Fourier features in log(X + skewedness) coordinates."""
    _params = ("skewedness", "n_components", "random_state")

    def __init__(self, *, skewedness=1., n_components=100, random_state=None):
        self.skewedness = skewedness
        self.n_components = n_components
        self.random_state = random_state

    def _fit_map(self, x):
        m = _integer(self.n_components, "n_components", 1)
        skew = _parameter(self.skewedness, "skewedness", nonnegative=False)
        return _native.FeatureMap.sample(x, m, _seed(self.random_state), None, skew)


class PolynomialCountSketch(_Map):
    """Approximate a polynomial kernel by FFT convolution of signed hashes."""
    _sparse_input = True
    _params = ("gamma", "degree", "coef0", "n_components", "random_state")

    def __init__(self, *, gamma=1., degree=2, coef0=0., n_components=100, random_state=None):
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.n_components = n_components
        self.random_state = random_state

    def _fit_map(self, x):
        m = _integer(self.n_components, "n_components", 1)
        d = _integer(self.degree, "degree", 1)
        gamma, bias = _parameter(self.gamma, "gamma"), _parameter(self.coef0, "coef0")
        return _native.FeatureMap.polynomial(x, m, _seed(self.random_state), d, gamma, bias)


class AdditiveChi2Sampler(_MapInput):
    """Map nonnegative coordinates to bands. Fit only records the input width."""
    _requires_fit = False
    _sparse_input = True
    _params = ("sample_steps", "sample_interval")

    def __init__(self, *, sample_steps=2, sample_interval=None):
        self.sample_steps = sample_steps
        self.sample_interval = sample_interval

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.positive_only = True
        return tags

    def _map(self, x=None):
        steps = _integer(self.sample_steps, "sample_steps", 1)
        interval = self.sample_interval
        if interval is None:
            if steps > 3:
                raise ValueError("Provide sample_interval when sample_steps exceeds three")
            interval = (0.8, 0.5, 0.4)[steps-1]
        return _native.FeatureMap.histogram(x, steps, interval)

    def fit(self, X, y=None):
        x = self._map_input(X)
        self._map(x)
        return self._store(True, x)

    def fit_transform(self, X, y=None):
        x = self._map_input(X)
        result = _unpack(self._map().transform(x))
        self._store(True, x)
        return result

    def transform(self, X):
        x = self._map_input(X, getattr(self, "n_features_in_", None))
        return _unpack(self._map().transform(x))

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        input_features = _input_names(self.n_features_in_, input_features)
        bands = ["sqrt"] + [f"{f}{i}" for i in range(1, self.sample_steps) for f in ("cos", "sin")]
        return np.asarray([f"additivechi2sampler_{x}_{b}" for b in bands for x in input_features],
                          dtype=object)


class KernelCenterer(_Map):
    """Center training and test Gram matrices using the training mean."""
    _pairwise_input = True

    def _fit_map(self, x):
        return _native.FeatureMap.center(x)
