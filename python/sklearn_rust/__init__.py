"""NumPy interface to the Rust core. No scikit-learn runtime dependency."""

import numpy as np

from . import _native, metrics
from ._base import _array, _features, _unpack
from ._sparse import numeric_entries as _numeric_entries
from .calibration import CalibratedClassifierCV
from .cluster import (
    AffinityPropagation, AgglomerativeClustering, Birch, BisectingKMeans, DBSCAN,
    FeatureAgglomeration, HDBSCAN, KMeans, MeanShift, MiniBatchKMeans, OPTICS,
    SpectralBiclustering, SpectralClustering, SpectralCoclustering,
)
from .compose import ColumnTransformer, TransformedTargetRegressor
from .covariance import (
    EllipticEnvelope, EmpiricalCovariance, GraphicalLasso, GraphicalLassoCV, LedoitWolf,
    MinCovDet, OAS, ShrunkCovariance,
)
from .cross_decomposition import CCA, PLSCanonical, PLSRegression, PLSSVD
from .decomposition import (
    DictionaryLearning, FactorAnalysis, FastICA, IncrementalPCA, KernelPCA, LatentDirichletAllocation,
    MiniBatchDictionaryLearning, MiniBatchNMF, MiniBatchSparsePCA, NMF, PCA, SparseCoder, SparsePCA,
    TruncatedSVD,
)
from .discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from .dummy import DummyClassifier, DummyRegressor
from .ensemble import (
    AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    IsolationForest, RandomForestClassifier, RandomForestRegressor, RandomTreesEmbedding,
    StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor,
)
from .feature_extraction import (
    CountVectorizer, DictVectorizer, FeatureHasher, HashingVectorizer, PatchExtractor,
    TfidfTransformer, TfidfVectorizer,
)
from .feature_selection import (
    GenericUnivariateSelect, RFE, RFECV, SelectFdr, SelectFpr, SelectFromModel, SelectFwe,
    SelectKBest, SelectPercentile, SequentialFeatureSelector, VarianceThreshold,
)
from .frozen import FrozenEstimator
from .gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from .impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer
from .isotonic import IsotonicRegression
from .kernel_approximation import (
    AdditiveChi2Sampler, KernelCenterer, Nystroem, PolynomialCountSketch, RBFSampler, SkewedChi2Sampler,
)
from .kernel_ridge import KernelRidge
from .linear_model import (
    ARDRegression, BayesianRidge, ElasticNet, ElasticNetCV, GammaRegressor, HuberRegressor, Lars, LarsCV,
    Lasso, LassoCV, LassoLars, LassoLarsCV, LassoLarsIC, LinearRegression, LogisticRegression, LogisticRegressionCV,
    MultiTaskElasticNet, MultiTaskElasticNetCV, MultiTaskLasso, MultiTaskLassoCV,
    OrthogonalMatchingPursuit, OrthogonalMatchingPursuitCV, PoissonRegressor, QuantileRegressor, RANSACRegressor, Ridge,
    Perceptron, RidgeCV, RidgeClassifier, RidgeClassifierCV, SGDClassifier, SGDOneClassSVM,
    SGDRegressor, TheilSenRegressor, TweedieRegressor,
)
from .manifold import ClassicalMDS, Isomap, LocallyLinearEmbedding, MDS, SpectralEmbedding, TSNE
from .mixture import BayesianGaussianMixture, GaussianMixture
from .model_selection import (
    FixedThresholdClassifier, GridSearchCV, RandomizedSearchCV, TunedThresholdClassifierCV,
)
from .multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
from .multioutput import (
    ClassifierChain, MultiOutputClassifier, MultiOutputRegressor, RegressorChain,
)
from .naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB
from .neighbors import (
    KernelDensity, KNeighborsClassifier, KNeighborsRegressor, KNeighborsTransformer,
    LocalOutlierFactor, NearestCentroid, NearestNeighbors, NeighborhoodComponentsAnalysis, RadiusNeighborsClassifier,
    RadiusNeighborsRegressor, RadiusNeighborsTransformer,
)
from .neural_network import BernoulliRBM, MLPClassifier, MLPRegressor
from .pipeline import FeatureUnion, Pipeline
from .preprocessing import (
    FunctionTransformer, KBinsDiscretizer, LabelBinarizer, LabelEncoder, MultiLabelBinarizer,
    OneHotEncoder, OrdinalEncoder, PolynomialFeatures, PowerTransformer, QuantileTransformer,
    SplineTransformer, TargetEncoder, _OneToOne,
)
from .random_projection import GaussianRandomProjection, SparseRandomProjection
from .semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier
from .svm import LinearSVC, LinearSVR, NuSVC, NuSVR, OneClassSVM, SVC, SVR
from .tree import DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor

__all__ = [
    "GaussianNB", "AffinityPropagation", "AgglomerativeClustering", "Birch", "BisectingKMeans",
    "DBSCAN", "FeatureAgglomeration", "HDBSCAN", "KMeans", "MeanShift", "MiniBatchKMeans", "OPTICS",
    "SpectralBiclustering", "SpectralClustering", "SpectralCoclustering", "SpectralEmbedding",
    "ClassicalMDS", "Isomap", "LocallyLinearEmbedding", "MDS", "TSNE",
    "KNeighborsClassifier", "KNeighborsRegressor",
    "KernelDensity", "LinearRegression", "NearestCentroid", "Ridge", "StandardScaler",
    "RidgeCV", "RidgeClassifier", "RidgeClassifierCV",
    "MaxAbsScaler", "MinMaxScaler", "RobustScaler", "PowerTransformer", "QuantileTransformer",
    "KBinsDiscretizer", "SplineTransformer", "TargetEncoder",
    "Binarizer", "Normalizer",
    "IterativeImputer", "KNNImputer", "MissingIndicator", "SimpleImputer", "VarianceThreshold",
    "GenericUnivariateSelect", "SelectFdr", "SelectFpr", "SelectFwe", "SelectKBest", "SelectPercentile",
    "DummyClassifier", "DummyRegressor",
    "CountVectorizer", "TfidfTransformer", "TfidfVectorizer",
    "BernoulliNB", "CategoricalNB", "ComplementNB", "MultinomialNB",
    "DictionaryLearning", "FactorAnalysis", "FastICA", "IncrementalPCA", "KernelPCA", "LatentDirichletAllocation",
    "MiniBatchNMF", "NMF", "PCA", "SparseCoder", "SparsePCA", "TruncatedSVD",
    "CCA", "PLSCanonical", "PLSRegression", "PLSSVD",
    "GaussianRandomProjection", "SparseRandomProjection",
    "ARDRegression", "BayesianRidge", "ElasticNet", "Lasso", "LogisticRegression", "LogisticRegressionCV",
    "ElasticNetCV", "LassoCV", "MultiTaskElasticNet", "MultiTaskElasticNetCV",
    "MultiTaskLasso", "MultiTaskLassoCV",
    "Lars", "LarsCV", "LassoLars", "LassoLarsCV", "LassoLarsIC",
    "OrthogonalMatchingPursuit", "OrthogonalMatchingPursuitCV",
    "GammaRegressor", "PoissonRegressor", "TweedieRegressor",
    "HuberRegressor", "QuantileRegressor", "RANSACRegressor", "TheilSenRegressor",
    "Perceptron", "SGDClassifier", "SGDOneClassSVM", "SGDRegressor",
    "DecisionTreeClassifier", "DecisionTreeRegressor", "ExtraTreeClassifier", "ExtraTreeRegressor",
    "RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier", "ExtraTreesRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
    "NearestNeighbors", "RadiusNeighborsClassifier", "RadiusNeighborsRegressor",
    "LocalOutlierFactor", "KNeighborsTransformer", "RadiusNeighborsTransformer",
    "NeighborhoodComponentsAnalysis",
    "EmpiricalCovariance", "LedoitWolf", "OAS", "ShrunkCovariance",
    "GraphicalLasso", "GraphicalLassoCV",
    "MinCovDet", "EllipticEnvelope",
    "LinearDiscriminantAnalysis", "QuadraticDiscriminantAnalysis",
    "AdditiveChi2Sampler", "KernelCenterer", "PolynomialCountSketch", "RBFSampler",
    "SkewedChi2Sampler",
    "Nystroem", "KernelRidge",
    "LabelPropagation", "LabelSpreading", "SelfTrainingClassifier",
    "IsotonicRegression", "PolynomialFeatures", "FunctionTransformer", "FrozenEstimator",
    "LabelEncoder", "LabelBinarizer", "MultiLabelBinarizer", "OrdinalEncoder", "OneHotEncoder",
    "DictVectorizer", "FeatureHasher", "HashingVectorizer", "PatchExtractor",
    "MiniBatchDictionaryLearning", "MiniBatchSparsePCA",
    "StackingClassifier", "StackingRegressor", "VotingClassifier", "VotingRegressor",
    "HistGradientBoostingClassifier", "HistGradientBoostingRegressor", "IsolationForest",
    "RandomTreesEmbedding", "AdaBoostClassifier", "AdaBoostRegressor",
    "BaggingClassifier", "BaggingRegressor",
    "SVC", "SVR", "LinearSVC", "LinearSVR", "NuSVC", "NuSVR", "OneClassSVM",
    "GaussianMixture", "BayesianGaussianMixture",
    "GaussianProcessClassifier", "GaussianProcessRegressor",
    "MLPClassifier", "MLPRegressor", "BernoulliRBM",
    "Pipeline", "FeatureUnion", "ColumnTransformer", "TransformedTargetRegressor",
    "GridSearchCV", "RandomizedSearchCV", "FixedThresholdClassifier", "TunedThresholdClassifierCV",
    "CalibratedClassifierCV", "OneVsOneClassifier", "OneVsRestClassifier", "OutputCodeClassifier",
    "MultiOutputClassifier", "MultiOutputRegressor", "ClassifierChain", "RegressorChain",
    "RFE", "RFECV", "SelectFromModel", "SequentialFeatureSelector",
]


class _Stateless(_OneToOne):
    def fit(self, X, y=None):
        x = _array(X)
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("Expected a nonempty finite feature matrix")
        return self._store(True, x)

    def transform(self, X):
        x = _array(X)
        if x.ndim != 2 or x.shape[1] != getattr(self, "n_features_in_", x.shape[1]):
            raise ValueError("Expected a matrix with matching feature count")
        return _native.row_transform(x, *self._settings())


class Binarizer(_Stateless):
    """Return one for values strictly greater than the threshold."""
    _params = ("threshold",)

    def __init__(self, *, threshold=0.0):
        self.threshold = threshold

    def _settings(self):
        return "binary", self.threshold


class Normalizer(_Stateless):
    """Normalize each row independently; leave zero rows unchanged."""
    _params = ("norm",)

    def __init__(self, norm="l2"):
        self.norm = norm

    def _settings(self):
        if self.norm not in ("l1", "l2", "max"):
            raise ValueError("norm must be 'l1', 'l2' or 'max'")
        return self.norm, 0.0


def _scale_data(x):
    return _features(_numeric_entries(x, allow_nan=True), allow_nan=True)


class StandardScaler(_OneToOne):
    """Center and scale observed readings using mergeable population moments.

    NaNs are skipped per feature and preserved on output. With ``with_mean=False``
    sparse inputs keep implicit zeros and produce CSR. ``copy=False`` permits
    writeback to writable floating arrays and canonical CSR after validation.
    """
    _params = ("copy", "with_mean", "with_std")
    _allow_nan = True
    # Fitted wrappers saved before these settings existed have no instance keys.
    copy = with_mean = with_std = True

    def __init__(self, *, copy=True, with_mean=True, with_std=True):
        self.copy = copy
        self.with_mean = with_mean
        self.with_std = with_std

    @property
    def _sparse_input(self):
        return not self.with_mean

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def _input(self, X, width=None):
        x = self._checked_matrix(X, width)
        if self.with_mean and hasattr(x, "tocsr"):
            raise ValueError("Cannot center sparse matrices: pass with_mean=False instead")
        return x

    def _training_data(self, X, width=None):
        for key in self._params:
            if not isinstance(getattr(self, key), (bool, np.bool_)):
                raise ValueError(f"{key} must be boolean")
        return self._input(X, width)

    def _stats(self, x):
        moments = self.with_mean or self.with_std
        dtype = np.float32 if hasattr(x, "tocsr") and x.dtype == np.float32 else np.float64
        counts = np.asarray(self._model.counts(), dtype=dtype if moments else np.int64)
        self.n_samples_seen_ = counts[0] if np.all(counts == counts[0]) else counts
        self._available = (moments, self.with_std)
        self.mean_ = self._model.mean() if moments else None
        self.scale_ = self._model.scale() if self.with_std else None
        self.var_ = self._model.variance() if self.with_std else None
        return self

    def _undefined_scales(self):
        # After an empty batch, a dense update can supply a valid variance
        # while the mean remains NaN. Only enabled operations matter.
        model = self._fitted()
        lost = ~np.isfinite(model.mean()) if self.with_mean else np.zeros(self.n_features_in_, bool)
        if self.with_std:
            scale = model.scale()
            lost |= ~np.isfinite(scale) | (scale == 0)
        return lost

    def _fit(self, X, *, transform):
        x = self._training_data(X)
        sparse = hasattr(x, "tocsr")
        if transform and not sparse and x.dtype not in (np.float16, np.float32):
            x = _array(x)  # convert object readings only once
        data = _scale_data(x)
        model = _native.Scale(data)
        result = self
        if transform:
            # Reuse the canonical CSR input. Dense rounding or sparse
            # writeback can still fail after the moments have been fitted.
            result = (self._sparse(model, x, data, self.copy, False) if sparse
                      else self._dense(model, x, self.copy, False))
        self._store(model, x)._stats(x)
        return result

    def fit(self, X, y=None):
        return self._fit(X, transform=False)

    def fit_transform(self, X, y=None):
        return self._fit(X, transform=True)

    def partial_fit(self, X, y=None):
        if not hasattr(self, "_model"):
            return self.fit(X)
        x = self._training_data(X, self.n_features_in_)
        self._model.update(_scale_data(x))
        return self._stats(x)

    def _sparse(self, model, x, data, copy, inverse):
        from scipy.sparse import csr_array, sparray

        parts = model.transform_sparse(data, bool(self.with_std), inverse)
        out = _unpack(parts)
        if x.dtype == np.float32:
            try:
                with np.errstate(over="raise"):
                    out.data = out.data.astype(np.float32)
            except FloatingPointError as exc:
                raise ValueError("standardization overflow") from exc
        # Canonicalization can reorder and combine entries. Only write back
        # when output values correspond one-to-one with the original storage.
        if (not copy and x.format == "csr" and x.has_canonical_format
                and x.dtype == out.dtype and x.data.flags.writeable):
            x.data[...] = out.data
            return x
        return csr_array(out) if isinstance(x, sparray) else out

    def _apply(self, X, copy, inverse):
        model = self._fitted()
        available = getattr(self, "_available", None)
        if available is None:  # wrappers saved before availability was recorded
            available = (self.mean_ is not None, self.scale_ is not None)
        if (self.with_mean and not available[0]) or (self.with_std and not available[1]):
            raise ValueError("Refit StandardScaler to enable a missing statistic")
        if copy is None:
            copy = self.copy
        x = self._input(X, self.n_features_in_)
        if hasattr(x, "tocsr"):
            return self._sparse(model, x, _scale_data(x), copy, inverse)
        return self._dense(model, x, copy, inverse)

    def _dense(self, model, x, copy, inverse):
        if x.dtype in (np.float16, np.float32):
            # The reference rounds the fitted vectors and each operation to
            # the query dtype. A final cast of the f64 result is different.
            if np.isinf(x).any():
                raise ValueError("X must not contain infinity")
            out = x.copy(order="K")
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    if inverse and self.with_std:
                        out *= model.scale().astype(x.dtype)
                    if self.with_mean:
                        op = np.add if inverse else np.subtract
                        op(out, model.mean().astype(x.dtype), out=out)
                    if not inverse and self.with_std:
                        out /= model.scale().astype(x.dtype)
            except FloatingPointError as exc:
                raise ValueError("standardization overflow") from exc
        else:
            out = model.transform(_array(x), bool(self.with_mean), bool(self.with_std), inverse)
        if not copy and x.dtype == out.dtype and x.flags.writeable:
            x[...] = out
            return x
        return out

    def transform(self, X, copy=None):
        return self._apply(X, copy, False)

    def inverse_transform(self, X, copy=None):
        return self._apply(X, copy, True)


class _ScaleFeatures(_OneToOne):
    def _undefined_scales(self):
        return self._fitted().undefined()

    def _input(self, X):
        return _scale_data(self._checked_matrix(X))

    def _fit(self, X, *, transform):
        x = self._input(X)
        model = _native.Scaler(x, self._kind)
        result = _unpack(model.transform(x, False)) if transform else self
        self._store(model, x)
        self._stats()
        return result

    def fit(self, X, y=None):
        return self._fit(X, transform=False)

    def fit_transform(self, X, y=None):
        return self._fit(X, transform=True)

    def transform(self, X):
        return _unpack(self._fitted().transform(self._input(X), False))

    def inverse_transform(self, X):
        return _unpack(self._fitted().transform(self._input(X), True))


class _Extrema(_ScaleFeatures):
    def partial_fit(self, X, y=None):
        if not hasattr(self, "_model"):
            return self.fit(X)
        self._model.update(self._input(X))
        self._stats()
        return self


class MinMaxScaler(_Extrema):
    """Scale observed values to [0, 1] without clipping held-out rows."""
    _kind = "range"
    _allow_nan = True

    def _stats(self):
        self.data_min_, self.data_max_, self.scale_ = map(np.asarray, self._model.stats())
        self.data_range_ = self.data_max_ - self.data_min_
        self.min_ = -self.data_min_ * self.scale_


class MaxAbsScaler(_Extrema):
    """Scale observed values without shifting zero. Sparse input returns CSR."""
    _kind = "max_abs"
    _allow_nan = True
    _sparse_input = True

    def _stats(self):
        self.max_abs_, self.scale_ = map(np.asarray, self._model.stats())


class RobustScaler(_ScaleFeatures):
    """Center and scale by the median and interquartile range of observed values."""
    _kind = "robust"
    _allow_nan = True

    def _stats(self):
        self.center_, self.scale_ = map(np.asarray, self._model.stats())
