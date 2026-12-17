"""Exact neighborhoods. Only the graph methods require SciPy."""
import warnings
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (_array, _Classifier, _Estimator, _features, _integer, _label_array, _label_pair,
                    _Regressor, _seed, _Transformer)
from ._row_types import _Rows, _SparseRows

_Count = int | np.integer[Any]
_Radius = float | np.floating[Any] | np.integer[Any]
_Indices = NDArray[np.intp]
_Nearest = tuple[NDArray[np.float64], _Indices]
_Ragged = NDArray[np.object_]
_Within = tuple[_Ragged, _Ragged]
_Index = TypeVar("_Index", bound="NearestNeighbors")
_KGraph = TypeVar("_KGraph", bound="KNeighborsTransformer")
_RadiusGraph = TypeVar("_RadiusGraph", bound="RadiusNeighborsTransformer")
_Centroid = TypeVar("_Centroid", bound="NearestCentroid")
_Mode = Literal["connectivity", "distance"]
_Algorithm = Literal["auto", "brute", "kd_tree"]
_Offsets = NDArray[np.int32] | NDArray[np.int64]


class _CSRGraph(_SparseRows, Protocol):
    """Graph buffers, including explicit zero distances, without importing SciPy."""
    @property
    def format(self) -> Literal["csr"]: ...

    @property
    def shape(self) -> tuple[int, int]: ...

    @property
    def dtype(self) -> np.dtype[np.float64]: ...

    @property
    def data(self) -> NDArray[np.float64]: ...

    @property
    def indices(self) -> _Offsets: ...

    @property
    def indptr(self) -> _Offsets: ...

    @property
    def nnz(self) -> int: ...

    def toarray(self) -> NDArray[np.float64]: ...


def _check_mode(mode: str) -> None:
    if mode not in ("connectivity", "distance"):
        raise ValueError("Expected mode='connectivity' or 'distance'")


def _rows(values, ptr):
    result = np.empty(len(ptr) - 1, dtype=object)
    result[:] = np.split(values, ptr[1:-1])
    return result


def _search_rows(X, allow_sparse):
    sparse = hasattr(X, "tocsr")
    if sparse and not allow_sparse:
        raise ValueError("Sparse input is not supported for neighbor search")
    x = X if sparse else np.asarray(X)
    if np.iscomplexobj(x):
        raise ValueError("Complex data not supported")
    if x.ndim != 2:
        raise ValueError("Reshape your data into a matrix of samples by features")
    if not x.shape[1]:
        raise ValueError(f"Found 0 feature(s) (shape={x.shape}) while a minimum of 1 is required.")
    return _features(x) if sparse else _array(x)


class _Neighbors(_Estimator):
    n_samples_fit_: int
    effective_metric_: str

    def _store(self, model, x, metric="euclidean"):
        self.n_samples_fit_ = x.shape[0]
        self.effective_metric_ = metric
        return super()._store(model, x)

    def _query(self, X, *, k=None, radius=None, sort=True):
        x = None if X is None else _search_rows(X, self._sparse_input)
        d, j, ptr = self._fitted().query(x, k, radius, sort)
        return d, j.view(np.intp), ptr.view(np.intp)

    def _graph(self, X: _Rows | None, mode: _Mode, **kwargs: Any) -> _CSRGraph:
        from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
        _check_mode(mode)
        d, j, ptr = self._query(X, **kwargs)
        if mode == "connectivity":
            d.fill(1.)
        return csr_matrix((d, j, ptr), shape=(len(ptr)-1, self.n_samples_fit_))


class _KQuery(_Neighbors):
    def _k(self, k=None):
        return _integer(self.n_neighbors if k is None else k, "n_neighbors", 1)

    @overload
    def kneighbors(self, X: _Rows | None = ..., n_neighbors: _Count | None = ...,
                   return_distance: Literal[True] = ...) -> _Nearest: ...

    @overload
    def kneighbors(self, X: _Rows | None, n_neighbors: _Count | None,
                   return_distance: Literal[False]) -> _Indices: ...

    @overload
    def kneighbors(self, X: _Rows | None = ..., n_neighbors: _Count | None = ...,
                   *, return_distance: Literal[False]) -> _Indices: ...

    @overload
    def kneighbors(self, X: _Rows | None = ..., n_neighbors: _Count | None = ...,
                   return_distance: bool | np.bool_ = ...) -> _Nearest | _Indices: ...

    def kneighbors(self, X: _Rows | None = None, n_neighbors: _Count | None = None,
                   return_distance: bool | np.bool_ = True) -> _Nearest | _Indices:
        """Omit X to exclude each training row from its own neighborhood."""
        k = self._k(n_neighbors)
        d, j, _ = self._query(X, k=k)
        ids = j.reshape(-1, k)
        return (d.reshape(-1, k), ids) if return_distance else ids

    def kneighbors_graph(self, X: _Rows | None = None, n_neighbors: _Count | None = None,
                         mode: _Mode = "connectivity") -> _CSRGraph:
        return self._graph(X, mode, k=self._k(n_neighbors))


class _RadiusQuery(_Neighbors):
    @overload
    def radius_neighbors(self, X: _Rows | None = ..., radius: _Radius | None = ...,
                         return_distance: Literal[True] = ..., sort_results: bool = ...) -> _Within: ...

    @overload
    def radius_neighbors(self, X: _Rows | None, radius: _Radius | None,
                         return_distance: Literal[False], sort_results: bool = ...) -> _Ragged: ...

    @overload
    def radius_neighbors(self, X: _Rows | None = ..., radius: _Radius | None = ...,
                         *, return_distance: Literal[False], sort_results: bool = ...) -> _Ragged: ...

    @overload
    def radius_neighbors(self, X: _Rows | None = ..., radius: _Radius | None = ...,
                         return_distance: bool | np.bool_ = ..., sort_results: bool = ...) -> _Within | _Ragged: ...

    def radius_neighbors(self, X: _Rows | None = None, radius: _Radius | None = None,
                         return_distance: bool | np.bool_ = True, sort_results: bool = False) -> _Within | _Ragged:
        if sort_results and not return_distance:
            raise ValueError("sort_results requires return_distance=True")
        d, j, ptr = self._query(X, radius=radius, sort=sort_results)
        ids = _rows(j, ptr)
        return (_rows(d, ptr), ids) if return_distance else ids

    def radius_neighbors_graph(self, X: _Rows | None = None, radius: _Radius | None = None,
                               mode: _Mode = "connectivity", sort_results: bool = False) -> _CSRGraph:
        # Connectivity has no distances to sort. Like brute-force search,
        # keep training-column order even if sort_results was requested.
        return self._graph(X, mode, radius=radius, sort=sort_results and mode == "distance")


class _Search(_Neighbors):
    """Shared fitted distance and owned row index for unsupervised queries."""
    _sparse_input = True
    effective_metric_params_: dict[str, Any]

    def __init__(self, algorithm, metric, p, metric_params):
        self.algorithm = algorithm
        self.metric = metric
        self.p = p
        self.metric_params = metric_params

    def __setstate__(self, state):
        # Pickles from the Euclidean-only wrapper predate these constructor keys.
        self.__dict__.update(state)
        self.__dict__.setdefault("algorithm", "auto")
        self.__dict__.setdefault("metric", "minkowski")
        self.__dict__.setdefault("p", 2)
        self.__dict__.setdefault("metric_params", None)
        if "_model" in state:
            self.__dict__.setdefault("effective_metric_params_", {})

    def _distance(self):
        params = {} if self.metric_params is None else self.metric_params
        if not isinstance(params, dict):
            raise ValueError("metric_params must be a dict or None")
        if self.p is not None and (
                not isinstance(self.p, Real) or isinstance(self.p, bool) or not self.p > 0):
            raise ValueError("p must be a positive number or None")
        if not isinstance(self.metric, str) or self.metric not in (
                "euclidean", "l2", "sqeuclidean", "manhattan", "cityblock", "l1", "minkowski"):
            raise ValueError("Expected metric='euclidean', 'sqeuclidean', 'manhattan' "
                             "or 'minkowski' with p=1 or 2")
        if self.metric != "minkowski":
            if params:
                raise ValueError("Only Minkowski distance accepts metric_params")
            return self.metric
        if params.keys() - {"p", "w"} or params.get("w") is not None:
            raise ValueError("Only unweighted Minkowski metric_params with p=1 or 2 are supported")
        if "p" in params and self.p is not None:
            warnings.warn("Parameter p is found in metric_params. The corresponding parameter "
                          "from __init__ is ignored.", SyntaxWarning, stacklevel=4)
        p = params.get("p", self.p)
        if not isinstance(p, Real) or isinstance(p, bool) or p not in (1, 2):
            raise ValueError("Minkowski distance requires p=1 or p=2")
        return "manhattan" if p == 1 else "euclidean"

    def _fit_index(self, X, *, k=5, radius=1.):
        metric = self._distance()
        algorithm = self.algorithm
        if not isinstance(algorithm, str) or algorithm not in ("auto", "brute", "kd_tree"):
            raise ValueError("Expected algorithm='auto', 'brute' or 'kd_tree'")
        if algorithm == "kd_tree" and hasattr(X, "tocsr"):
            warnings.warn("cannot use tree with sparse input: using brute force", stacklevel=3)
            algorithm = "brute"
        x = _search_rows(X, self._sparse_input)
        model = _native.NeighborIndex(x, k, radius, metric, algorithm)
        self.effective_metric_params_ = {}
        return self._store(model, x, metric)


class NearestNeighbors(_KQuery, _RadiusQuery, _Search):
    """Exact k or closed-radius search on dense or sparse rows.

    Minkowski powers 1 and 2 give Manhattan and Euclidean distance.
    A power in metric_params takes precedence over the constructor's p.
    A sparse operand selects a scan without expanding compressed rows.
    Dense sqeuclidean uses squared units for both results and radius.
    Choose brute for a scan, kd_tree for a dense Euclidean or Manhattan
    tree, or auto to let Rust choose based on the training shape.
    """

    def __init__(self, *, n_neighbors=5, radius=1., algorithm: _Algorithm = "auto",
                 metric="minkowski", p=2, metric_params=None):
        super().__init__(algorithm, metric, p, metric_params)
        self.n_neighbors = n_neighbors
        self.radius = radius

    def fit(self: _Index, X: _Rows, y: Any = None) -> _Index:
        return self._fit_index(X, k=self._k(), radius=self.radius)


class _GraphTransformer(_Search):
    if TYPE_CHECKING:
        def transform(self, X: _Rows) -> _CSRGraph: ...

    def fit_transform(self, X: _Rows, y: Any = None) -> _CSRGraph:
        """Query X explicitly so each row is eligible for its own graph."""
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Label the graph columns in training row order."""
        self._fitted()
        return self._prefixed_names(input_features, self.n_samples_fit_)


class KNeighborsTransformer(_KQuery, _GraphTransformer):
    """Build a CSR graph from dense or sparse rows.

    Distance mode requests k + 1 entries even for held-out queries.
    Connectivity mode requests k. Ties favor earlier training rows.
    """

    def __init__(self, *, mode: _Mode = "distance", n_neighbors: _Count = 5,
                 algorithm: _Algorithm = "auto", metric: str = "minkowski", p: _Radius | None = 2,
                 metric_params: dict[str, Any] | None = None):
        super().__init__(algorithm, metric, p, metric_params)
        self.n_neighbors = n_neighbors
        self.mode = mode

    def fit(self: _KGraph, X: _Rows, y: Any = None) -> _KGraph:
        _check_mode(self.mode)
        return self._fit_index(X, k=self._k())

    def transform(self, X: _Rows) -> _CSRGraph:
        return self.kneighbors_graph(X, self._k() + (self.mode == "distance"), self.mode)


class RadiusNeighborsTransformer(_RadiusQuery, _GraphTransformer):
    """Build a closed-radius CSR graph. Stored zero distances are edges."""

    def __init__(self, *, mode: _Mode = "distance", radius: _Radius = 1.,
                 algorithm: _Algorithm = "auto", metric: str = "minkowski", p: _Radius | None = 2,
                 metric_params: dict[str, Any] | None = None):
        super().__init__(algorithm, metric, p, metric_params)
        self.radius = radius
        self.mode = mode

    def fit(self: _RadiusGraph, X: _Rows, y: Any = None) -> _RadiusGraph:
        _check_mode(self.mode)
        return self._fit_index(X, radius=self.radius)

    def transform(self, X: _Rows) -> _CSRGraph:
        return self.radius_neighbors_graph(X, mode=self.mode, sort_results=True)


class _KNeighbors(_KQuery):
    _params = ("n_neighbors", "weights")

    def __init__(self, n_neighbors=5, *, weights="uniform"):
        self.n_neighbors = n_neighbors
        self.weights = weights

    def _settings(self):
        return self._k(), 1.


class _RadiusNeighbors(_RadiusQuery):
    _params: tuple[str, ...] = ("radius", "weights")

    def __init__(self, radius=1., *, weights="uniform"):
        self.radius = radius
        self.weights = weights

    def _settings(self):
        return None, self.radius


class _Votes(_Classifier):
    outlier_label = None

    def fit(self, X, y):
        x = _array(X)
        classes, encoded = self._labels(y)
        labels = classes
        outlier = self.outlier_label
        fallback = None
        if isinstance(outlier, str) and outlier == "most_frequent" and len(classes):
            fallback = int(np.bincount(encoded.view(np.intp)).argmax())
            outlier = classes[fallback]
        elif outlier is not None:
            if not np.isscalar(outlier):
                raise ValueError("Expected a scalar outlier label")
            # An extra prediction slot must not cast the training vocabulary
            # to float or text. Probability columns still cover only classes.
            keys, extra = _label_pair(classes, _label_array([outlier]))
            matches = np.flatnonzero(keys == extra[0])
            if matches.size:
                fallback = int(matches[0])
            else:
                fallback = len(classes)
                labels = np.concatenate((keys, extra))
        model = _native.NeighborIndex.classifier(x, encoded, self._settings(), self.weights, fallback)
        self.classes_, self._labels_with_outlier = classes, labels
        if isinstance(self, _RadiusQuery):
            self.outlier_label_ = None if outlier is None else [outlier]
        return self._store(model, x)

    def predict(self, X):
        codes = self._fitted().predict(_array(X))
        return self._labels_with_outlier[codes]

    def predict_proba(self, X):
        p = self._fitted().probabilities(_array(X))
        if len(self._labels_with_outlier) > len(self.classes_) and np.any(p.sum(axis=1) == 0):
            warnings.warn("Outlier label is not in training classes; assigning zero probabilities",
                          stacklevel=2)
        return p


class _Mean(_Regressor):
    def fit(self, X, y):
        x = _array(X)
        model = _native.NeighborIndex.regressor(x, _array(y), self._settings(), self.weights)
        return self._store(model, x)


class KNeighborsClassifier(_Votes, _KNeighbors):
    """Euclidean k-NN. Equal-distance neighbors are ordered by training row."""


class KNeighborsRegressor(_Mean, _KNeighbors):
    """Euclidean k-NN regression with uniform or inverse-distance weights."""


class RadiusNeighborsClassifier(_Votes, _RadiusNeighbors):
    """For empty balls, raise or use an explicit label or 'most_frequent'."""
    _params = _RadiusNeighbors._params + ("outlier_label",)

    def __init__(self, radius=1., *, weights="uniform", outlier_label=None):
        super().__init__(radius, weights=weights)
        self.outlier_label = outlier_label


class RadiusNeighborsRegressor(_Mean, _RadiusNeighbors):
    """An empty neighborhood produces a NaN prediction."""

    def predict(self, X):
        values = super().predict(X)
        if np.isnan(values).any():
            warnings.warn("No neighbors within specified radius; predicting NaN", stacklevel=2)
        return values


class LocalOutlierFactor(_KQuery):
    """Detect outliers in training data or score new observations with novelty=True."""
    _estimator_type = "outlier_detector"
    _params = ("n_neighbors", "contamination", "novelty")

    def __init__(self, n_neighbors=20, *, contamination="auto", novelty=False):
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.novelty = novelty

    def fit(self, X, y=None):
        x = _array(X)
        fraction = None if self.contamination == "auto" else self.contamination
        if self.contamination is None:
            raise ValueError("Expected contamination='auto' or a fraction in (0, .5]")
        k = self._k()
        model = _native.NeighborIndex.outlier(x, k, fraction)
        if k > len(x):
            warnings.warn("n_neighbors exceeds training size; using n_samples - 1", stacklevel=2)
        self.n_neighbors_, self.offset_, self.negative_outlier_factor_ = model.outlier_stats()
        return self._store(model, x)

    def fit_predict(self, X, y=None):
        if self.novelty:
            raise AttributeError("fit_predict requires novelty=False")
        self.fit(X)
        return np.where(self.negative_outlier_factor_ < self.offset_, -1, 1)

    def score_samples(self, X):
        if not self.novelty:
            raise AttributeError("Set novelty=True to score new observations")
        return self._fitted().score_samples(_array(X))

    def decision_function(self, X):
        return self.score_samples(X) - self.offset_

    def predict(self, X):
        return np.where(self.decision_function(X) < 0, -1, 1)


class NeighborhoodComponentsAnalysis(_Transformer):
    """Supervised linear embedding. 'auto' chooses LDA, PCA or identity by rank."""
    _requires_y = True
    components_: NDArray[np.float64]
    _params = ("n_components", "init", "warm_start", "max_iter", "tol", "random_state")

    def __init__(self, n_components=None, *, init="auto", warm_start=False,
                 max_iter=50, tol=1e-5, random_state=None):
        self.n_components = n_components
        self.init = init
        self.warm_start = warm_start
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _initial_map(self, x, classes, labels):
        p = x.shape[1]
        k = p if self.n_components is None else _integer(self.n_components, "n_components", 1)
        if k > p:
            raise ValueError("n_components exceeds the number of features")
        if not isinstance(self.warm_start, (bool, np.bool_)):
            raise ValueError("warm_start must be boolean")
        # Validate even on deterministic starts. Only random initialization
        # draws from the caller's stream, directly in the requested shape.
        rng = np.random if self.random_state is None else self.random_state
        if rng is not np.random and not isinstance(rng, np.random.RandomState):
            rng = np.random.RandomState(_seed(rng))
        init = self.init
        if isinstance(init, str):
            if init not in ("auto", "lda", "identity", "pca", "random"):
                raise ValueError("Expected init='auto', 'lda', 'identity', 'pca', 'random' or a matrix")
        else:
            init = self._checked_dense(init, p)
            if len(init) > p or (self.n_components is not None and len(init) != k):
                raise ValueError("Initial transformation shape does not match X and n_components")
            if not np.isfinite(init).all():
                raise ValueError("Initial transformation must be finite")
        if self.warm_start and hasattr(self, "_model"):
            # The same fitted map determines inference and the next start,
            # including its rank. components_ is an editable report.
            previous = self._model.stats()[0]
            if previous.shape[1] != p:
                raise ValueError("Initial transformation shape does not match X")
            return previous
        if not isinstance(init, str):
            return init
        if init == "auto":
            if k < len(classes):
                init = "lda"
            else:
                init = "pca" if k < min(x.shape) else "identity"
        if init == "identity":
            return np.eye(k, p)
        if init == "lda":
            from .discriminant_analysis import LinearDiscriminantAnalysis
            return LinearDiscriminantAnalysis(n_components=k).fit(x, labels).scalings_.T[:k]
        if init == "pca":
            from .decomposition import PCA
            return PCA(k).fit(x).components_
        return rng.standard_normal((k, p))

    def _train(self, X, y, *, project):
        from .linear_model import _linear_labels

        x = self._checked_dense(X).copy(order="C")
        if len(x) < 2 or not np.isfinite(x).all():
            raise ValueError("Expected at least two finite training rows")
        classes, labels = _linear_labels(y)
        if len(labels) != len(x):
            raise ValueError("Expected one label per row")
        iterations = _integer(self.max_iter, "max_iter", 1)
        if iterations > np.iinfo(np.uintp).max:
            raise ValueError("max_iter exceeds the native iteration limit")
        if not isinstance(self.tol, Real) or not 0 <= self.tol <= np.finfo(float).max:
            raise ValueError("tol must be finite and nonnegative")
        tol = float(self.tol)
        init = self._initial_map(x, classes, labels)
        model = _native.Nca(x, labels, init, iterations, tol)
        output = model.transform(x) if project else self
        self.components_, self.n_iter_, self.objective_, self.gradient_norm_ = model.stats()
        self._store(model, x)
        return output

    def fit(self, X, y):
        return self._train(X, y, project=False)

    def fit_transform(self, X, y=None):
        return self._train(X, y, project=True)

    def transform(self, X):
        return self._fitted().transform(self._checked_dense(X, self.n_features_in_))

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Label the coordinates of the fitted linear projection."""
        return self._prefixed_names(input_features, self._fitted().output_width())


class NearestCentroid(_Classifier, _Estimator):
    """Euclidean class means, uniform priors and no shrinkage.

    Dense and sparse inputs can be mixed. An absent coordinate counts as
    zero in the class mean. Only the class-by-feature centers are dense.
    Equal distances favor the first class in sorted order.
    """
    _sparse_input = True
    classes_: NDArray[Any]
    centroids_: NDArray[np.float64]

    def fit(self: _Centroid, X: _Rows, y: ArrayLike) -> _Centroid:
        from .linear_model import _linear_labels

        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None")
        x = _features(self._checked_matrix(X))
        classes, codes = _linear_labels(y)
        model = _native.ClassMeans(x, codes)
        self.classes_, self.centroids_ = classes, model.centroids()
        return self._store(model, x)

    def predict(self, X: _Rows) -> NDArray[Any]:
        codes = self._fitted().predict(_features(self._checked_matrix(X, self.n_features_in_)))
        return self.classes_[codes]

    if TYPE_CHECKING:
        # The inherited accuracy scorer sends X directly to this sparse-aware predict.
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...


class KernelDensity(_Estimator):
    """Gaussian kernel density with a scalar bandwidth."""
    _params = ("bandwidth",)

    def __init__(self, bandwidth=1.0):
        self.bandwidth = bandwidth

    def fit(self, X, y=None):
        x = self._checked_dense(X)
        return self._store(_native.Density(x, self.bandwidth), x)

    def score_samples(self, X):
        return self._fitted().score_samples(self._checked_dense(X, self.n_features_in_))
