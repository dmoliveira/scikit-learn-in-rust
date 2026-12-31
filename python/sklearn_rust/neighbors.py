"""Exact neighborhoods. Only the graph methods require SciPy."""
import warnings
from numbers import Real
from typing import TYPE_CHECKING, Any, Callable, Literal, Protocol, TypeVar, cast, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (_array, _check_real, _Classifier, _Estimator, _features, _integer, _label_array,
                    _label_pair, _real_array, _Regressor, _seed, _Transformer, _weight_vector)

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
_Density = TypeVar("_Density", bound="KernelDensity")
_Bandwidth = _Radius | Literal["scott", "silverman"]
_VoteModel = TypeVar("_VoteModel", bound="_Votes")
_MeanModel = TypeVar("_MeanModel", bound="_Mean")
_OutlierModel = TypeVar("_OutlierModel", bound="LocalOutlierFactor")
_OutlierMethod = TypeVar("_OutlierMethod", bound=Callable[..., Any])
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
    _target_multi_output = True
    n_samples_fit_: int
    effective_metric_: str
    effective_metric_params_: dict[str, Any]

    def _store(self, model, x, metric="euclidean"):
        self.n_samples_fit_ = x.shape[0]
        self.effective_metric_ = metric
        self.effective_metric_params_ = {}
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
    """Choose the distance and search algorithm once for a fitted index."""
    _sparse_input = True

    def __init__(self, algorithm: _Algorithm, metric: str, p: _Radius | None,
                 metric_params: dict[str, Any] | None, leaf_size: _Count) -> None:
        self.algorithm = algorithm
        self.leaf_size = leaf_size
        self.metric = metric
        self.p = p
        self.metric_params = metric_params

    def __setstate__(self, state):
        # Pickles from the Euclidean-only wrapper predate these constructor keys.
        self.__dict__.update(state)
        self.__dict__.setdefault("algorithm", "auto")
        self.__dict__.setdefault("leaf_size", 30)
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

    def _search_options(self, X):
        metric = self._distance()
        leaf_size = _integer(self.leaf_size, "leaf_size", 1)
        algorithm = self.algorithm
        if not isinstance(algorithm, str) or algorithm not in ("auto", "brute", "kd_tree"):
            raise ValueError("Expected algorithm='auto', 'brute' or 'kd_tree'")
        if algorithm == "kd_tree" and hasattr(X, "tocsr"):
            warnings.warn("cannot use tree with sparse input: using brute force", stacklevel=3)
            algorithm = "brute"
        return metric, algorithm, leaf_size

    def _fit_index(self, X, *, k=5, radius=1.):
        metric, algorithm, leaf_size = self._search_options(X)
        x = _search_rows(X, self._sparse_input)
        model = _native.NeighborIndex(x, k, radius, metric, algorithm, leaf_size)
        return self._store(model, x, metric)


class NearestNeighbors(_KQuery, _RadiusQuery, _Search):
    """Exact k or closed-radius search on dense or sparse rows.

    Minkowski powers 1 and 2 give Manhattan and Euclidean distance.
    A power in metric_params takes precedence over the constructor's p.
    A sparse operand selects a scan without expanding compressed rows.
    Dense sqeuclidean uses squared units for both results and radius.
    Choose brute for a scan, kd_tree for a dense Euclidean or Manhattan
    tree, or auto to let Rust choose based on the training shape.
    A KD-tree leaf contains at most leaf_size rows. Brute force ignores this limit.
    """

    def __init__(self, *, n_neighbors: _Count = 5, radius: _Radius = 1.,
                 algorithm: _Algorithm = "auto", leaf_size: _Count = 30,
                 metric: str = "minkowski", p: _Radius | None = 2,
                 metric_params: dict[str, Any] | None = None) -> None:
        super().__init__(algorithm, metric, p, metric_params, leaf_size)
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
                 algorithm: _Algorithm = "auto", leaf_size: _Count = 30,
                 metric: str = "minkowski", p: _Radius | None = 2,
                 metric_params: dict[str, Any] | None = None) -> None:
        super().__init__(algorithm, metric, p, metric_params, leaf_size)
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
                 algorithm: _Algorithm = "auto", leaf_size: _Count = 30,
                 metric: str = "minkowski", p: _Radius | None = 2,
                 metric_params: dict[str, Any] | None = None) -> None:
        super().__init__(algorithm, metric, p, metric_params, leaf_size)
        self.radius = radius
        self.mode = mode

    def fit(self: _RadiusGraph, X: _Rows, y: Any = None) -> _RadiusGraph:
        _check_mode(self.mode)
        return self._fit_index(X, radius=self.radius)

    def transform(self, X: _Rows) -> _CSRGraph:
        return self.radius_neighbors_graph(X, mode=self.mode, sort_results=True)


class _KNeighbors(_KQuery, _Search):
    def __init__(self, n_neighbors: _Count = 5, *, weights: str = "uniform",
                 algorithm: _Algorithm = "auto", leaf_size: _Count = 30, p: _Radius | None = 2,
                 metric: str = "minkowski", metric_params: dict[str, Any] | None = None) -> None:
        super().__init__(algorithm, metric, p, metric_params, leaf_size)
        self.n_neighbors = n_neighbors
        self.weights = weights

    def _settings(self):
        return self._k(), 1.


class _RadiusNeighbors(_RadiusQuery, _Search):
    def __init__(self, radius: _Radius = 1., *, weights: str = "uniform",
                 algorithm: _Algorithm = "auto", leaf_size: _Count = 30, p: _Radius | None = 2,
                 metric: str = "minkowski", metric_params: dict[str, Any] | None = None) -> None:
        super().__init__(algorithm, metric, p, metric_params, leaf_size)
        self.radius = radius
        self.weights = weights

    def _settings(self):
        return None, self.radius


def _outliers(label: Any, n_outputs: int) -> list[Any]:
    if label is None or np.isscalar(label):
        return [label] * n_outputs
    if (not isinstance(label, (list, tuple, np.ndarray)) or np.ndim(label) != 1
            or len(label) != n_outputs or not all(np.isscalar(v) for v in label)):
        raise ValueError("Expected one scalar outlier_label per output")
    return list(label)


def _vocabulary(column: NDArray[Any], outlier: Any, most_frequent: bool):
    classes, encoded = _Classifier._labels(column)
    labels = classes
    fallback = None
    if most_frequent and len(classes):
        fallback = int(np.bincount(encoded.view(np.intp)).argmax())
        outlier = classes[fallback]
    elif outlier is not None:
        lookup = {v: i for i, v in enumerate(classes)}
        fallback = lookup.get(outlier, len(classes))
        if fallback == len(classes):
            # A negative fallback and uint64 IDs have no common integer dtype.
            labels = np.concatenate(_label_pair(classes, _label_array([outlier])))
    return classes, labels, encoded, fallback, outlier


class _Votes(_Classifier, _Search):
    outlier_label: Any = None
    classes_: NDArray[Any] | list[NDArray[Any]]
    _labels_with_outlier: NDArray[Any] | list[NDArray[Any]]
    outputs_2d_: bool

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_label = True
        return tags

    def fit(self: _VoteModel, X: _Rows, y: ArrayLike) -> _VoteModel:
        search = self._search_options(X)
        x = _search_rows(X, self._sparse_input)
        targets = _label_array(y)
        if targets.ndim == 1:
            targets = targets[:, None]
        elif targets.ndim == 2 and targets.shape[1] == 1:
            try:
                from sklearn.exceptions import DataConversionWarning  # type: ignore[import-untyped]
            except ImportError:
                DataConversionWarning = UserWarning
            warnings.warn("A column-vector y was passed when a 1d array was expected; "
                          "use y.ravel() for a single target.", DataConversionWarning, stacklevel=2)
        if targets.ndim != 2 or not targets.shape[1] or targets.shape[0] != x.shape[0]:
            raise ValueError("Expected one nonempty label row per sample")
        requested = _outliers(self.outlier_label, targets.shape[1])
        frequent = isinstance(self.outlier_label, str) and self.outlier_label == "most_frequent"
        columns = [_vocabulary(column, label, frequent) for column, label in zip(targets.T, requested)]
        if len(columns) == 1:
            classes, labels, encoded, fallback, _ = columns[0]
            model = _native.NeighborIndex.classifier(x, encoded, self._settings(), self.weights, fallback, search)
        else:
            classes = [c[0] for c in columns]
            labels = [c[1] for c in columns]
            codes = np.column_stack([c[2] for c in columns])
            fallbacks = None if self.outlier_label is None else [c[3] for c in columns]
            model = _native.NeighborIndex.multi_classifier(x, codes, self._settings(), self.weights,
                                                           fallbacks, search)
        self.classes_, self._labels_with_outlier = classes, labels
        self.outputs_2d_ = len(columns) > 1
        if isinstance(self, _RadiusQuery):
            self.outlier_label_ = None if self.outlier_label is None else [c[4] for c in columns]
        return self._store(model, x, search[0])

    def predict(self, X: _Rows) -> NDArray[Any]:
        model = self._fitted()
        codes = model.predict(_search_rows(X, self._sparse_input))
        labels = self._labels_with_outlier
        if isinstance(labels, list):
            return np.column_stack([v[codes[:, j]] for j, v in enumerate(labels)])
        return labels[codes]

    def predict_proba(self, X: _Rows) -> NDArray[np.float64] | list[NDArray[np.float64]]:
        """A single matrix or one matrix per output, in each column's own class order."""
        model = self._fitted()
        x = _search_rows(X, self._sparse_input)
        if isinstance(self.classes_, list):
            p = model.multi_probabilities(x)
            missing = any(len(labels) > len(classes) and np.any(proba.sum(axis=1) == 0)
                          for labels, classes, proba in zip(self._labels_with_outlier, self.classes_, p))
        else:
            p = model.probabilities(x)
            missing = len(self._labels_with_outlier) > len(self.classes_) and bool(np.any(p.sum(axis=1) == 0))
        if missing:
            warnings.warn("Outlier label is not in training classes; assigning zero probabilities",
                          stacklevel=2)
        return p

    def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        """Accuracy for one target or exact row matches for multilabel indicators."""
        return self._score_outputs(y, self.predict(X), sample_weight)

    if TYPE_CHECKING:
        weights: str
        def _settings(self) -> tuple[int | None, float]: ...


class _Mean(_Regressor, _Search):
    def fit(self: _MeanModel, X: _Rows, y: ArrayLike) -> _MeanModel:
        search = self._search_options(X)
        x = _search_rows(X, self._sparse_input)
        targets = _real_array(y)
        if targets.ndim == 1:
            model = _native.NeighborIndex.regressor(x, targets, self._settings(), self.weights, search)
        elif targets.ndim == 2 and targets.shape[1]:
            model = _native.NeighborIndex.multi_regressor(x, targets, self._settings(), self.weights, search)
        else:
            raise ValueError("Expected a target vector or nonempty matrix")
        return self._store(model, x, search[0])

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        model = self._fitted()
        return model.predict(_search_rows(X, self._sparse_input))

    if TYPE_CHECKING:
        weights: str
        def _settings(self) -> tuple[int | None, float]: ...
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...


class KNeighborsClassifier(_Votes, _KNeighbors):
    """Exact k-NN on dense or CSR rows, breaking distance ties by training row."""


class KNeighborsRegressor(_Mean, _KNeighbors):
    """Exact k-NN regression with uniform or inverse-distance weights."""


class RadiusNeighborsClassifier(_Votes, _RadiusNeighbors):
    """For empty balls, raise or use a label, one label per output or 'most_frequent'."""

    def __init__(self, radius: _Radius = 1., *, weights: str = "uniform",
                 algorithm: _Algorithm = "auto", leaf_size: _Count = 30, p: _Radius | None = 2,
                 metric: str = "minkowski", metric_params: dict[str, Any] | None = None,
                 outlier_label: Any = None) -> None:
        super().__init__(radius, weights=weights, algorithm=algorithm, leaf_size=leaf_size, p=p,
                         metric=metric, metric_params=metric_params)
        self.outlier_label = outlier_label


class RadiusNeighborsRegressor(_Mean, _RadiusNeighbors):
    """An empty neighborhood produces a NaN prediction."""

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        values = super().predict(X)
        if np.isnan(values).any():
            warnings.warn("No neighbors within specified radius; predicting NaN", stacklevel=2)
        return values


def _outlier_response(method: _OutlierMethod) -> _OutlierMethod:
    """Expose each response only in its configured outlier or novelty mode."""
    novelty = method.__name__ != "fit_predict"

    class Available:
        def __get__(self, model, owner=None):
            if model is None:
                return method
            if bool(model.novelty) != novelty:
                raise AttributeError(f"{method.__name__} requires novelty={novelty}")
            return method.__get__(model, owner)

    return cast(_OutlierMethod, Available())


class LocalOutlierFactor(_KQuery, _Search):
    """Detect outliers in training data or score new observations with novelty=True."""
    _estimator_type = "outlier_detector"
    n_neighbors_: int
    offset_: float
    negative_outlier_factor_: NDArray[np.float64]

    def __init__(self, n_neighbors: _Count = 20, *, algorithm: _Algorithm = "auto",
                 leaf_size: _Count = 30, metric: str = "minkowski", p: _Radius | None = 2,
                 metric_params: dict[str, Any] | None = None,
                 contamination: _Radius | Literal["auto"] = "auto", novelty: bool | np.bool_ = False) -> None:
        super().__init__(algorithm, metric, p, metric_params, leaf_size)
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.novelty = novelty

    def fit(self: _OutlierModel, X: _Rows, y: ArrayLike | None = None) -> _OutlierModel:
        search = self._search_options(X)
        x = _search_rows(X, self._sparse_input)
        fraction = None if self.contamination == "auto" else self.contamination
        if self.contamination is None:
            raise ValueError("Expected contamination='auto' or a fraction in (0, .5]")
        k = self._k()
        model = _native.NeighborIndex.outlier(x, k, fraction, search)
        if k > x.shape[0]:
            warnings.warn("n_neighbors exceeds training size; using n_samples - 1", stacklevel=2)
        self.n_neighbors_, self.offset_, self.negative_outlier_factor_ = model.outlier_stats()
        return self._store(model, x, search[0])

    @_outlier_response
    def fit_predict(self, X: _Rows, y: ArrayLike | None = None) -> NDArray[np.int_]:
        if self.novelty:
            raise AttributeError("fit_predict requires novelty=False")
        self.fit(X)
        return np.where(self.negative_outlier_factor_ < self.offset_, -1, 1)

    @_outlier_response
    def score_samples(self, X: _Rows) -> NDArray[np.float64]:
        if not self.novelty:
            raise AttributeError("Set novelty=True to score new observations")
        model = self._fitted()
        return model.score_samples(_search_rows(X, self._sparse_input))

    @_outlier_response
    def decision_function(self, X: _Rows) -> NDArray[np.float64]:
        return self.score_samples(X) - self.offset_

    @_outlier_response
    def predict(self, X: _Rows) -> NDArray[np.int_]:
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

    def fit(self, X, y):
        x = _array(X)
        if x.ndim != 2 or not x.size:
            raise ValueError("Expected a nonempty feature matrix")
        classes, labels = _Classifier._labels(y)
        p = x.shape[1]
        k = p if self.n_components is None else _integer(self.n_components, "n_components", 1)
        if k > p:
            raise ValueError("n_components exceeds the number of features")
        # Validate even on deterministic starts. Only random initialization
        # draws from the caller's stream, directly in the requested shape.
        rng = np.random if self.random_state is None else self.random_state
        if rng is not np.random and not isinstance(rng, np.random.RandomState):
            rng = np.random.RandomState(_seed(rng))
        init = self.components_ if self.warm_start and hasattr(self, "components_") else self.init
        if isinstance(init, str):
            if init == "auto":
                if k <= len(classes) - 1:
                    init = "lda"
                else:
                    init = "pca" if k < min(x.shape) else "identity"
            if init == "identity":
                init = np.eye(k, p)
            elif init == "lda":
                from .discriminant_analysis import LinearDiscriminantAnalysis
                init = LinearDiscriminantAnalysis(n_components=k).fit(x, labels).scalings_.T[:k]
            elif init == "pca":
                from .decomposition import PCA
                init = PCA(k).fit(x).components_
            elif init == "random":
                init = rng.standard_normal((k, p))
            else:
                raise ValueError("Expected init='auto', 'lda', 'identity', 'pca', 'random' or a matrix")
        else:
            init = _array(init)
            if init.ndim != 2 or init.shape[1] != p or (
                self.n_components is not None and len(init) != k
            ):
                raise ValueError("Initial transformation shape does not match X and n_components")
        model = _native.Nca(x, labels, init, _integer(self.max_iter, "max_iter", 1), self.tol)
        self.components_, self.n_iter_, self.objective_, self.gradient_norm_ = model.stats()
        return self._store(model, x)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Label the coordinates of the fitted linear projection."""
        self._fitted()
        return self._prefixed_names(input_features, len(self.components_))


class NearestCentroid(_Classifier, _Estimator):
    """Euclidean class means or Manhattan class medians.

    Dense and sparse inputs can be mixed. An absent coordinate counts as
    zero in either statistic. A positive shrink_threshold moves each
    centroid toward the global mean. Unequal priors use standardized
    distances. Ties favor the first class in sorted order.
    """
    _params = ("metric", "shrink_threshold", "priors")
    _sparse_input = True
    metric: str = "euclidean"  # Fitted copies predating this parameter.
    shrink_threshold: float | None = None
    priors: ArrayLike = "uniform"
    classes_: NDArray[Any]
    centroids_: NDArray[np.float64]
    class_prior_: NDArray[np.float64]

    def __init__(self, metric: str = "euclidean", *, shrink_threshold: float | None = None,
                 priors: ArrayLike = "uniform") -> None:
        self.metric = metric
        self.shrink_threshold = shrink_threshold
        self.priors = priors

    def fit(self: _Centroid, X: _Rows, y: ArrayLike) -> _Centroid:
        from .linear_model import _linear_labels

        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None")
        x = _features(self._checked_matrix(X))
        classes, codes = _linear_labels(y)
        if not isinstance(self.metric, str):
            raise ValueError("metric must be 'euclidean' or 'manhattan'")
        threshold = self.shrink_threshold
        if threshold is not None and (isinstance(threshold, (bool, np.bool_))
                                      or not isinstance(threshold, Real)):
            raise ValueError("shrink_threshold must be finite and positive")
        values = None
        empirical = False
        if isinstance(self.priors, str):
            if self.priors not in ("uniform", "empirical"):
                raise ValueError("priors must be 'uniform', 'empirical' or a vector of class weights")
            empirical = self.priors == "empirical"
        else:
            values = _real_array(self.priors)
            if values.ndim != 1:
                raise ValueError("expected one prior per class")
        model = _native.ClassMeans(x, codes, self.metric, threshold, empirical, values)
        if values is not None and (np.any(values > 1.) or not np.isclose(values.sum(), 1.)):
            warnings.warn("The priors do not sum to 1. Normalizing to unit mass.", UserWarning, stacklevel=2)
        self.class_prior_ = model.class_prior()
        self.classes_, self.centroids_ = classes, model.centroids()
        return self._store(model, x)

    def predict(self, X: _Rows) -> NDArray[Any]:
        codes = self._fitted().predict(_features(self._checked_matrix(X, self.n_features_in_)))
        return self.classes_[codes]

    if TYPE_CHECKING:
        # The inherited accuracy scorer sends X directly to this sparse-aware predict.
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...


class KernelDensity(_Estimator):
    """Exact Euclidean density on dense rows with nonnegative sample weights.

    Kernels: gaussian, exponential, tophat, epanechnikov, linear and cosine.
    The last four give zero density at and beyond one bandwidth from a
    sample. The 'scott' and 'silverman' bandwidth rules use the original
    row and feature counts, including rows with zero weight.
    """
    _params = ("bandwidth", "kernel")
    kernel: str = "gaussian"  # Fitted copies predating this parameter.
    bandwidth_: float

    def __init__(self, bandwidth: _Bandwidth = 1.0, *, kernel: str = "gaussian") -> None:
        self.bandwidth = bandwidth
        self.kernel = kernel

    def _density_rows(self, X: ArrayLike, width: int | None = None) -> NDArray[np.float64]:
        x = self._checked_matrix(X, width)
        if hasattr(x, "tocsr"):
            raise ValueError("KernelDensity requires dense input")
        return _array(x)

    def fit(self: _Density, X: ArrayLike, y: Any = None,
            sample_weight: ArrayLike | None = None) -> _Density:
        x = self._density_rows(X)
        if isinstance(self.bandwidth, bool) or not isinstance(self.bandwidth, (Real, str)):
            raise ValueError("Expected a positive bandwidth, 'scott' or 'silverman'")
        if not isinstance(self.kernel, str):
            raise ValueError("Expected a density kernel name")
        if sample_weight is not None:
            _check_real(np.asarray(sample_weight))
        weights = _weight_vector(sample_weight, len(x))
        model = _native.Density(x, self.bandwidth, self.kernel, weights)
        self.bandwidth_ = model.bandwidth()
        return self._store(model, x)

    def score_samples(self, X: ArrayLike) -> NDArray[np.float64]:
        """Log density per row, or −inf where no kernel contributes."""
        return self._fitted().score_samples(self._density_rows(X, self.n_features_in_))

    def score(self, X: ArrayLike, y: Any = None) -> float:
        """Total log likelihood of X under the fitted density."""
        return float(self._fitted().score(self._density_rows(X, self.n_features_in_)))
