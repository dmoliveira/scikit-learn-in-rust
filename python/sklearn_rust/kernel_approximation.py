"""Reproducible kernel approximations for dense and CSR observations."""
import warnings
import numpy as np
from . import _native
from ._base import _Transformer, _features, _input_names, _integer, _seed, _unpack


def _map_input(X, width=None):
    x = X if hasattr(X, "shape") else np.asarray(X)
    if x.ndim != 2 or (width is not None and x.shape[1] != width):
        raise ValueError("Expected a matrix with matching feature count")
    return _features(x)


class _Map(_Transformer):
    _single = False

    def fit(self, X, y=None):
        if not hasattr(X, "shape"):
            X = np.asarray(X)
        model, attrs, single = self._fit_attributes(X)
        self.__dict__.update(attrs)
        self._single = single
        self._n_features_out = getattr(self, "n_components", X.shape[1])
        return self._store(model, X)

    def _fit_attributes(self, X):
        model = self._fit_map(_features(X))
        return model, model.attributes(), False

    def transform(self, X):
        model = self._fitted()
        if self._single and not hasattr(X, "dtype"):
            X = np.asarray(X)
        result = model.transform(_map_input(X, self.n_features_in_))
        return result.astype(np.float32) if self._single and X.dtype == np.float32 else result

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

    def fit(self, X, y=None):
        x = X.tocsr() if hasattr(X, "tocsr") else np.asarray(X, dtype=np.float64)
        super().fit(x)
        self.component_indices_ = self.component_indices_.view(np.intp)
        self.components_ = x[self.component_indices_]
        self._n_features_out = len(self.component_indices_)
        if self._n_features_out < self.n_components:
            warnings.warn("n_components exceeds training size; using all rows", stacklevel=2)
        return self

    def _fit_map(self, x):
        m = _integer(self.n_components, "n_components", 1)
        degree = 3 if self.degree is None else _integer(self.degree, "degree", 0)
        opts = (self.kernel, self.gamma, degree, 1. if self.coef0 is None else self.coef0)
        return _native.Landmarks(x, m, _seed(self.random_state), opts)


class _Fourier(_Map):
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def _fit_attributes(self, X):
        single = getattr(X, "dtype", None) == np.float32
        model = self._fit_map(_features(X), single)
        attrs = model.attributes()
        if single:
            for key in ("random_weights_", "random_offset_"):
                attrs[key] = attrs[key].astype(np.float32)
        return model, attrs, single


class RBFSampler(_Fourier):
    """Random Fourier features for exp(-gamma * squared_distance)."""
    _sparse_input = True
    _params = ("gamma", "n_components", "random_state")

    def __init__(self, *, gamma=1., n_components=100, random_state=None):
        self.gamma = gamma
        self.n_components = n_components
        self.random_state = random_state

    def _fit_map(self, x, single):
        m = _integer(self.n_components, "n_components", 1)
        if self.gamma is None or (isinstance(self.gamma, str) and self.gamma != "scale"):
            raise ValueError("Expected gamma='scale' or nonnegative gamma")
        gamma = None if self.gamma == "scale" else self.gamma
        return _native.FeatureMap.sample(x, m, _seed(self.random_state), gamma, None, single)


class SkewedChi2Sampler(_Fourier):
    """Random Fourier features in log(X + skewedness) coordinates."""
    _params = ("skewedness", "n_components", "random_state")

    def __init__(self, *, skewedness=1., n_components=100, random_state=None):
        self.skewedness = skewedness
        self.n_components = n_components
        self.random_state = random_state

    def _fit_map(self, x, single):
        m = _integer(self.n_components, "n_components", 1)
        if self.skewedness is None:
            raise ValueError("Expected a numeric skewedness")
        return _native.FeatureMap.sample(x, m, _seed(self.random_state), None, self.skewedness, single)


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
        return _native.FeatureMap.polynomial(x, m, _seed(self.random_state), d, self.gamma, self.coef0)


class AdditiveChi2Sampler(_Transformer):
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
        x = _map_input(X)
        self._map(x)
        return self._store(True, x)

    def transform(self, X):
        x = _map_input(X, getattr(self, "n_features_in_", None))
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
