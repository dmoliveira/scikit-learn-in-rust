"""Clustering, including weighted dense and CSR centroid updates."""
import warnings
from numbers import Real
from typing import Any, Mapping, TypeVar, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _array, _csr_rows, _Estimator, _features, _integer, _seed, _unpack, _weight_vector
from ._row_types import _CSR, _Rows, _SparseRows
from .manifold import _spectral

_Centers = TypeVar("_Centers", bound="_Centroids")
_Batch = TypeVar("_Batch", bound="MiniBatchKMeans")
_Density = TypeVar("_Density", bound="DBSCAN")
_Optics = TypeVar("_Optics", bound="OPTICS")
_Hdbscan = TypeVar("_Hdbscan", bound="HDBSCAN")
_Modes = TypeVar("_Modes", bound="MeanShift")
_Exemplars = TypeVar("_Exemplars", bound="AffinityPropagation")
_HierarchyT = TypeVar("_HierarchyT", bound="_Hierarchy")
_Birch = TypeVar("_Birch", bound="Birch")
_Spectral = TypeVar("_Spectral", bound="SpectralClustering")
_Co = TypeVar("_Co", bound="SpectralCoclustering")
_Bi = TypeVar("_Bi", bound="SpectralBiclustering")
_Scalar = TypeVar("_Scalar", bound=np.generic)
_Count = int | np.integer[Any]
_Number = float | np.floating[Any] | np.integer[Any]
_Seed = _Count | np.random.RandomState | None
_Labels = NDArray[np.intp]
_Values = NDArray[np.float64]
_Distances = NDArray[np.float32] | _Values
_Matrix = np.ndarray[tuple[int, int], np.dtype[np.float64]]


def _clusters(k):
    return None if k is None else _integer(k, "n_clusters", 1)


class _Centroids(_Estimator):
    cluster_centers_: NDArray[np.float64]

    _estimator_type = "clusterer"
    _params: tuple[str, ...] = ("n_clusters", "init", "max_iter", "random_state", "n_init", "tol")

    def _train(self, X, sample_weight, online):
        weights = None if sample_weight is None else _array(sample_weight)
        single = False
        if online and hasattr(self, "_model"):
            x = _features(X)
            model = self._model
            model.update(x, weights)
        else:
            options = self._options(online)
            if options[1] is not None:
                X = X if hasattr(X, "dtype") else np.asarray(X)
                single = X.dtype == np.float32
            # Dense Lloyd fits can strip zero padding while taking ownership.
            dense = (options == (None, None) and isinstance(X, np.ndarray) and X.ndim == 2
                     and X.shape[0] >= 1024 and X.shape[1] >= 256 and X.flags.c_contiguous)
            x = _array(X) if dense else _features(X)
            runs = None if self.n_init == "auto" else _integer(self.n_init, "n_init", 1)
            initial = (self.init, None) if isinstance(self.init, str) else ("centers", _array(self.init))
            settings = (_integer(self.n_clusters, "n_clusters", 1),
                        _integer(self.max_iter, "max_iter", 1), _seed(self.random_state), runs, self.tol)
            model = _native.Centroids(x, settings, initial, weights, *options, single)
        centers = model.centers()
        self.cluster_centers_ = centers.astype(np.float32) if single else centers
        inertia, iterations, steps = model.diagnostics()
        labels = model.labels()
        if labels is not None:
            labels = labels.view(np.intp)
        for name, value in (("inertia_", inertia), ("n_iter_", iterations), ("n_steps_", steps),
                            ("labels_", labels), ("_counts", model.counts())):
            if value is None:
                self.__dict__.pop(name, None)
            else:
                setattr(self, name, value)
        return self._store(model, x)

    def fit(self: _Centers, X: _Rows, y: object = None, sample_weight: ArrayLike | None = None) -> _Centers:
        return self._train(X, sample_weight, False)

    def predict(self, X: _Rows) -> NDArray[np.intp]:
        model = self._fitted()
        # The binding can stream wide float64 rows without an owned copy of
        # the whole query. Keep conversion and layout handling for other inputs.
        wide = (type(X) is np.ndarray and X.ndim == 2 and X.dtype == np.float64
                and X.shape[1] >= 256 and X.flags.c_contiguous and X.flags.aligned
                and X.nbytes >= 16 << 20)
        x = X if wide else _features(X)
        # Keep mixed lists of labels and NumPy argmin results usable as indices.
        return model.predict(x).view(np.intp)

    def transform(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().transform(_features(X))

    def score(self, X: _Rows, y: object = None, sample_weight: ArrayLike | None = None) -> float:
        """Negative weighted sum of squared distances to the closest center."""
        w = None if sample_weight is None else _array(sample_weight)
        return self._fitted().score(_features(X), w)

    def fit_predict(self, X: _Rows, y: object = None,
                    sample_weight: ArrayLike | None = None) -> NDArray[np.intp]:
        self.fit(X, sample_weight=sample_weight)
        return self.labels_ if hasattr(self, "labels_") else self.predict(X)

    def fit_transform(self, X: _Rows, y: object = None,
                      sample_weight: ArrayLike | None = None) -> NDArray[np.float64]:
        return self.fit(X, sample_weight=sample_weight).transform(X)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        self._fitted()
        return self._prefixed_names(input_features, len(self.cluster_centers_))


class KMeans(_Centroids):
    """Weighted Lloyd iterations with greedy k-means++, random or explicit centers."""
    labels_: NDArray[np.intp]
    inertia_: float

    _sparse_input = True
    _params: tuple[str, ...] = _Centroids._params + ("algorithm",)

    def __init__(self, n_clusters: _Count = 8, max_iter: _Count = 300, random_state: _Seed = None,
                 *, init: ArrayLike = "k-means++", n_init: _Count | str = "auto",
                 tol: _Number = 1e-4, algorithm: str = "lloyd") -> None:
        self.n_clusters, self.init, self.max_iter = n_clusters, init, max_iter
        self.random_state, self.n_init, self.tol = random_state, n_init, tol
        self.algorithm = algorithm

    def _options(self, online):
        if self.algorithm != "lloyd":
            raise ValueError("Expected algorithm='lloyd'")
        return None, None


class BisectingKMeans(KMeans):
    """Split one group at a time. Predict along the fitted binary tree."""
    cluster_centers_: _Distances  # type: ignore[assignment]
    _sparse_input = True
    _params = KMeans._params + ("bisecting_strategy",)

    def __init__(self, n_clusters: _Count = 8, *, init: str = "random", n_init: _Count = 1,
                 random_state: _Seed = None, max_iter: _Count = 300, tol: _Number = 1e-4,
                 algorithm: str = "lloyd", bisecting_strategy: str = "biggest_inertia") -> None:
        super().__init__(n_clusters, max_iter, random_state, init=init, n_init=n_init,
                         tol=tol, algorithm=algorithm)
        self.bisecting_strategy = bisecting_strategy

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def transform(self, X: _Rows) -> _Distances:  # type: ignore[override]
        model = self._fitted()
        rows: Any = X if hasattr(X, "dtype") else np.asarray(X)
        result = model.transform(_features(rows))
        single = self.cluster_centers_.dtype == rows.dtype == np.float32
        return result.astype(np.float32) if single else result

    def fit_transform(self, X: _Rows, y: object = None,  # type: ignore[override]
                      sample_weight: ArrayLike | None = None) -> _Distances:
        return self.fit(X, sample_weight=sample_weight).transform(X)

    def _options(self, online):
        super()._options(online)
        if self.bisecting_strategy not in ("biggest_inertia", "largest_cluster"):
            raise ValueError("Expected 'biggest_inertia' or 'largest_cluster'")
        return None, self.bisecting_strategy


class MiniBatchKMeans(_Centroids):
    """Draw weighted batches in fit, or process one supplied batch per partial_fit."""
    _sparse_input = True
    _params = _Centroids._params + ("batch_size", "compute_labels", "max_no_improvement",
                                    "init_size", "reassignment_ratio")
    # A partial fit with compute_labels=False has neither labels_ nor inertia_.
    n_steps_: int

    def __init__(self, n_clusters: _Count = 8, *, init: ArrayLike = "k-means++", max_iter: _Count = 100,
                 batch_size: _Count = 1024, compute_labels: bool = True, random_state: _Seed = None,
                 tol: _Number = 0., max_no_improvement: _Count | None = 10, init_size: _Count | None = None,
                 n_init: _Count | str = "auto", reassignment_ratio: _Number = .01) -> None:
        self.n_clusters, self.init, self.max_iter = n_clusters, init, max_iter
        self.random_state, self.n_init, self.tol = random_state, n_init, tol
        self.batch_size, self.compute_labels = batch_size, compute_labels
        self.init_size, self.max_no_improvement = init_size, max_no_improvement
        self.reassignment_ratio = reassignment_ratio

    def _options(self, online):
        size = None if self.init_size is None else _integer(self.init_size, "init_size", 1)
        limit = self.max_no_improvement
        if limit is not None:
            limit = _integer(limit, "max_no_improvement", 0)
        return (_integer(self.batch_size, "batch_size", 1), size, limit,
                self.reassignment_ratio, self.compute_labels, online), None

    def partial_fit(self: _Batch, X: _Rows, y: object = None,
                    sample_weight: ArrayLike | None = None) -> _Batch:
        return self._train(X, sample_weight, True)


class DBSCAN(_Estimator):
    """Cluster rows within eps, including self. Noise has label -1.

    Dense and sparse features support Euclidean, squared Euclidean, Manhattan,
    Minkowski (explicit p >= 1) and cosine distances. Precomputed distances
    require a dense symmetric matrix with zero diagonal.
    """
    _estimator_type = "clusterer"
    _pairwise_input = property(lambda self: self.metric == "precomputed")
    _sparse_input = property(lambda self: not self._pairwise_input)
    _params = ("eps", "min_samples", "metric", "metric_params", "p")
    # Defaults for saved estimators from the Euclidean-only wrapper.
    metric: str = "euclidean"
    metric_params: Mapping[str, _Number] | None = None
    p: _Number | None = None
    labels_: NDArray[np.intp]
    core_sample_indices_: NDArray[np.intp]
    components_: np.ndarray[tuple[int, int], np.dtype[Any]] | _SparseRows
    n_clusters_: int

    def __init__(self, eps: _Number = 0.5, *, min_samples: _Count = 5,
                 metric: str = "euclidean", metric_params: Mapping[str, _Number] | None = None,
                 p: _Number | None = None) -> None:
        self.eps = eps
        self.min_samples = min_samples
        self.metric, self.metric_params, self.p = metric, metric_params, p

    def _exponent(self) -> float:
        if not isinstance(self.metric, str) or self.metric not in (
                "euclidean", "l2", "sqeuclidean", "manhattan", "l1", "cityblock",
                "minkowski", "cosine", "precomputed"):
            raise ValueError("Unsupported DBSCAN metric")
        params = {} if self.metric_params is None else self.metric_params
        if not isinstance(params, Mapping) or (params and (
                self.metric != "minkowski" or set(params) != {"p"})):
            raise ValueError("Only Minkowski p is supported in metric_params")
        if self.p is not None and (
                not isinstance(self.p, Real) or isinstance(self.p, bool) or not self.p > 0):
            raise ValueError("p must be a positive number or None")
        if self.metric != "minkowski":
            return 2.
        if "p" in params and self.p is not None:
            warnings.warn("Parameter p is found in metric_params. The corresponding parameter "
                          "from __init__ is ignored.", SyntaxWarning, stacklevel=3)
        p = params.get("p", self.p)
        if not isinstance(p, Real) or isinstance(p, bool) or not 1 <= p < float("inf"):
            raise ValueError("Minkowski distance requires finite p >= 1")
        return float(p)

    def fit(self: _Density, X: _Rows, y: object = None, sample_weight: ArrayLike | None = None) -> _Density:
        p = self._exponent()
        x = self._checked_matrix(X)
        if hasattr(x, "tocsr"):
            x = _csr_rows(x)
        elif x.dtype.kind == "O":
            x = _array(x)
        elif x.dtype.kind not in "biuf":
            raise ValueError("DBSCAN requires numeric features")
        weights = _weight_vector(sample_weight, x.shape[0])
        minimum = _integer(self.min_samples, "min_samples", 1)
        labels, core, count = _native.dbscan(_features(x), self.eps, minimum, self.metric, p, weights)
        core = core.view(np.intp)
        # Gather from the rows used for clustering. With no core rows
        # scikit-learn returns an empty dense float64 matrix even for CSR.
        components = x[core] if core.size else np.empty((0, x.shape[1]))
        self.labels_, self.components_, self.n_clusters_ = labels, components, count
        self.core_sample_indices_ = core
        self.n_features_in_ = x.shape[1]
        return self

    def fit_predict(self, X: _Rows, y: object = None,
                    sample_weight: ArrayLike | None = None) -> NDArray[np.intp]:
        return self.fit(X, sample_weight=sample_weight).labels_


def _optics_size(value, n, name):
    if isinstance(value, (float, np.floating)) and 0 <= value <= 1:
        if name == "min_cluster_size" and value == 0:
            raise ValueError("min_cluster_size must be positive")
        return max(2, int(n * value))
    return _integer(value, name, 2)


class OPTICS(_Estimator):
    """Order samples by density and reuse the graph for Xi and radius cuts."""
    _estimator_type = "clusterer"
    _params = ("min_samples", "max_eps", "metric", "p", "cluster_method", "eps",
               "xi", "predecessor_correction", "min_cluster_size")

    ordering_: _Labels
    predecessor_: _Labels
    labels_: _Labels
    core_distances_: _Values
    reachability_: _Values
    cluster_hierarchy_: _Labels  # Xi only

    def __init__(self, *, min_samples: _Number = 5, max_eps: _Number = np.inf,
                 metric: str = "minkowski", p: _Number = 2, cluster_method: str = "xi",
                 eps: _Number | None = None, xi: _Number = .05, predecessor_correction: bool = True,
                 min_cluster_size: _Number | None = None) -> None:
        self.min_samples, self.max_eps, self.metric, self.p = min_samples, max_eps, metric, p
        self.cluster_method, self.eps, self.xi = cluster_method, eps, xi
        self.predecessor_correction, self.min_cluster_size = predecessor_correction, min_cluster_size

    def fit(self: _Optics, X: _Rows, y: object = None) -> _Optics:
        x = _features(X)
        if self.cluster_method not in ("xi", "dbscan"):
            raise ValueError("Expected xi or dbscan")
        count = _optics_size(self.min_samples, x.shape[0], "min_samples")
        size = self.min_cluster_size
        if size is not None:
            size = _optics_size(size, x.shape[0], "min_cluster_size")
        model = _native.Reachability(x, count, self.max_eps, self.metric, self.p)
        attrs = model.attributes()
        attrs["ordering_"] = attrs["ordering_"].view(np.intp)
        if self.cluster_method == "xi":
            labels, spans = model.xi(self.xi, size, self.predecessor_correction)
            attrs["cluster_hierarchy_"] = spans.view(np.intp)
        else:
            labels = model.dbscan(self.max_eps if self.eps is None else self.eps)
        self.__dict__.pop("cluster_hierarchy_", None)
        self.__dict__.update(attrs, labels_=labels)
        return self._store(model, x)

    def fit_predict(self, X: _Rows, y: object = None) -> _Labels:
        return self.fit(X).labels_

    def dbscan_clustering(self, eps: _Number) -> _Labels:
        return self._fitted().dbscan(eps)

    def xi_clustering(self, xi: _Number = .05, min_cluster_size: _Number | None = None,
                      predecessor_correction: bool = True) -> tuple[_Labels, _Labels]:
        model = self._fitted()
        if min_cluster_size is not None:
            min_cluster_size = _optics_size(min_cluster_size, len(self.labels_), "min_cluster_size")
        labels, spans = model.xi(xi, min_cluster_size, predecessor_correction)
        return labels, spans.view(np.intp)


class HDBSCAN(_Estimator):
    """Select stable density branches and optionally compute weighted centers."""
    _estimator_type = "clusterer"
    _sparse_input = True
    _allow_nan = True
    _params = ("min_cluster_size", "min_samples", "cluster_selection_epsilon", "max_cluster_size",
               "metric", "metric_params", "alpha", "cluster_selection_method",
               "allow_single_cluster", "store_centers")

    labels_: _Labels
    probabilities_: _Values
    centroids_: _Values  # present when requested by store_centers
    medoids_: _Values

    def __init__(self, min_cluster_size: _Count = 5, min_samples: _Count | None = None,
                 cluster_selection_epsilon: _Number = 0., max_cluster_size: _Count | None = None,
                 metric: str = "euclidean", metric_params: Mapping[str, _Number] | None = None,
                 alpha: _Number = 1., cluster_selection_method: str = "eom",
                 allow_single_cluster: bool = False, store_centers: str | None = None) -> None:
        self.min_cluster_size, self.min_samples = min_cluster_size, min_samples
        self.cluster_selection_epsilon, self.max_cluster_size = cluster_selection_epsilon, max_cluster_size
        self.metric, self.metric_params, self.alpha = metric, metric_params, alpha
        self.cluster_selection_method = cluster_selection_method
        self.allow_single_cluster, self.store_centers = allow_single_cluster, store_centers

    def fit(self: _Hdbscan, X: _Rows, y: object = None) -> _Hdbscan:
        x = _features(X)
        minimum = _integer(self.min_cluster_size, "min_cluster_size", 2)
        k, limit = self.min_samples, self.max_cluster_size
        if k is not None:
            k = _integer(k, "min_samples", 1)
        if limit is not None:
            limit = _integer(limit, "max_cluster_size", 1)
        params = self.metric_params or {}
        if set(params) - {"p"} or (params and self.metric != "minkowski"):
            raise ValueError("Only Minkowski p is supported in metric_params")
        dist = (self.metric, params.get("p", 2), self.alpha)
        selection = (self.cluster_selection_method, self.cluster_selection_epsilon,
                     self.allow_single_cluster)
        model = _native.DensityTree(x, (minimum, k, limit), dist, selection, self.store_centers)
        self.__dict__.pop("centroids_", None)
        self.__dict__.pop("medoids_", None)
        self.__dict__.update(model.attributes())
        return self._store(model, x)

    def fit_predict(self, X: _Rows, y: object = None) -> _Labels:
        return self.fit(X).labels_

    def dbscan_clustering(self, cut_distance: _Number, min_cluster_size: _Count = 5) -> _Labels:
        return self._fitted().cut(cut_distance, _integer(min_cluster_size, "min_cluster_size", 1))


def estimate_bandwidth(X: ArrayLike, *, quantile: _Number = .3, n_samples: _Count | None = None,
                       random_state: _Seed = 0) -> float:
    """Mean distance to the selected neighbor, including each row itself."""
    n = None if n_samples is None else _integer(n_samples, "n_samples", 1)
    return _native.estimate_bandwidth(_array(X), quantile, n, _seed(random_state))


def get_bin_seeds(X: ArrayLike, bin_size: _Number, min_bin_freq: _Count = 1) -> _Values:
    return _native.bin_seeds(_array(X), bin_size, _integer(min_bin_freq, "min_bin_freq", 1))


class MeanShift(_Estimator):
    """Find density peaks by repeatedly averaging points in a ball."""
    _estimator_type = "clusterer"
    _params = ("bandwidth", "seeds", "bin_seeding", "min_bin_freq", "cluster_all", "max_iter")

    cluster_centers_: _Values
    labels_: _Labels
    bandwidth_: float
    n_iter_: int

    def __init__(self, *, bandwidth: _Number | None = None, seeds: ArrayLike | None = None,
                 bin_seeding: bool = False, min_bin_freq: _Count = 1,
                 cluster_all: bool = True, max_iter: _Count = 300) -> None:
        self.bandwidth, self.seeds = bandwidth, seeds
        self.bin_seeding, self.min_bin_freq = bin_seeding, min_bin_freq
        self.cluster_all, self.max_iter = cluster_all, max_iter

    def fit(self: _Modes, X: ArrayLike, y: object = None) -> _Modes:
        x = _array(X)
        seeds = None if self.seeds is None else _array(self.seeds)
        settings = (self.bandwidth, self.bin_seeding, _integer(self.min_bin_freq, "min_bin_freq", 1),
                    self.cluster_all, _integer(self.max_iter, "max_iter", 0))
        model = _native.Modes(x, seeds, settings)
        self.__dict__.update(model.attributes())
        return self._store(model, x)

    def fit_predict(self, X: ArrayLike, y: object = None) -> _Labels:
        return self.fit(X).labels_

    def predict(self, X: ArrayLike) -> _Labels:
        return self._fitted().predict(_array(X)).view(np.intp)


class AffinityPropagation(_Estimator):
    """Exchange damped messages over the full graph to choose exemplar rows."""
    _estimator_type = "clusterer"
    _sparse_input = True
    _params = ("damping", "max_iter", "convergence_iter", "preference", "affinity", "random_state")

    affinity_matrix_: _Values
    cluster_centers_indices_: _Labels
    cluster_centers_: _Matrix | _CSR
    labels_: _Labels
    converged_: bool
    n_iter_: int

    def __init__(self, *, damping: _Number = .5, max_iter: _Count = 200,
                 convergence_iter: _Count = 15, preference: ArrayLike | None = None,
                 affinity: str = "euclidean", random_state: _Seed = None) -> None:
        self.damping, self.max_iter, self.convergence_iter = damping, max_iter, convergence_iter
        self.preference, self.affinity, self.random_state = preference, affinity, random_state

    def fit(self: _Exemplars, X: _Rows, y: object = None) -> _Exemplars:
        if self.affinity not in ("euclidean", "precomputed"):
            raise ValueError("Expected 'euclidean' or 'precomputed' affinity")
        x = _features(X)
        settings = (self.damping, _integer(self.max_iter, "max_iter", 1),
                    _integer(self.convergence_iter, "convergence_iter", 1),
                    _seed(self.random_state), self.affinity == "precomputed")
        common = values = None
        if self.preference is not None:
            p = _array(self.preference)
            if p.ndim == 0:
                common = p.item()
            else:
                values = p
        model, attrs = _native.Exemplars.fit(x, settings, common, values)
        attrs["cluster_centers_indices_"] = attrs["cluster_centers_indices_"].view(np.intp)
        if "cluster_centers_" in attrs:
            attrs["cluster_centers_"] = _unpack(attrs["cluster_centers_"])
        elif self.affinity == "euclidean":
            if hasattr(X, "tocsr"):
                rows: Any = X.tocsr()
                attrs["cluster_centers_"] = rows[:0]
            else:
                attrs["cluster_centers_"] = _array(X)[:0].copy()
        else:
            self.__dict__.pop("cluster_centers_", None)
        self.__dict__.update(attrs)
        return self._store(model, x)

    def fit_predict(self, X: _Rows, y: object = None) -> _Labels:
        return self.fit(X).labels_

    def predict(self, X: _Rows) -> _Labels:
        return self._fitted().predict(_features(X))


class _Hierarchy(_Estimator):
    _estimator_type = "clusterer"
    _params = ("n_clusters", "metric", "linkage", "distance_threshold", "compute_distances")
    _columns = False

    n_clusters_: int
    n_leaves_: int
    n_connected_components_: int
    labels_: _Labels
    children_: _Labels
    distances_: _Values  # when computing distances or cutting at a threshold

    def __init__(self, n_clusters: _Count | None = 2, *, metric: str = "euclidean",
                 linkage: str = "ward", distance_threshold: _Number | None = None,
                 compute_distances: bool = False) -> None:
        self.n_clusters, self.metric, self.linkage = n_clusters, metric, linkage
        self.distance_threshold, self.compute_distances = distance_threshold, compute_distances

    def fit(self: _HierarchyT, X: _Rows, y: object = None) -> _HierarchyT:
        x = _features(X)
        model = _native.Hierarchy(x, self._columns, self.linkage, self.metric,
                                  _clusters(self.n_clusters), self.distance_threshold)
        attrs = model.attributes(self.compute_distances or self.distance_threshold is not None)
        self.__dict__.pop("distances_", None)
        for attr in ("labels_", "children_"):
            attrs[attr] = attrs[attr].view(np.intp)
        self.__dict__.update(attrs)
        return self._store(model, x)

    def cut(self, n_clusters: _Count | None = None, *, distance_threshold: _Number | None = None) -> _Labels:
        """Get another partition from this dendrogram without refitting."""
        return self._fitted().cut(_clusters(n_clusters), distance_threshold).view(np.intp)


class AgglomerativeClustering(_Hierarchy):
    """Build a full dendrogram with Ward, complete, average or single linkage."""

    def fit_predict(self, X: _Rows, y: object = None) -> _Labels:
        return self.fit(X).labels_


class FeatureAgglomeration(_Hierarchy):
    """Group columns by linkage and average each group on new samples."""
    _columns = True

    def fit_transform(self, X: _Rows, y: object = None) -> _Values:
        return self.fit(X).transform(X)

    def transform(self, X: _Rows) -> _Values:
        return self._fitted().transform(_features(X))

    def inverse_transform(self, X: ArrayLike) -> _Values:
        x = _array(X)
        if x.ndim == 1:
            return self._fitted().inverse_transform(x[None, :])[0]
        return self._fitted().inverse_transform(x)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        self._fitted()
        return self._prefixed_names(input_features, self.n_clusters_)


class Birch(_Estimator):
    """Grow a tree of subclusters and optionally group its centers with Ward."""
    _estimator_type = "clusterer"
    _sparse_input = True
    _params = ("threshold", "branching_factor", "n_clusters", "compute_labels")

    _single = False
    subcluster_centers_: _Distances
    subcluster_labels_: _Labels
    subcluster_sizes_: _Labels
    subcluster_radii_: _Values
    n_samples_seen_: int
    labels_: _Labels  # only for batches fitted with compute_labels

    def __init__(self, *, threshold: _Number = .5, branching_factor: _Count = 50,
                 n_clusters: _Count | None = 3, compute_labels: bool = True) -> None:
        self.threshold, self.branching_factor = threshold, branching_factor
        self.n_clusters, self.compute_labels = n_clusters, compute_labels

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def _train(self, X, online):
        k = _clusters(self.n_clusters)
        limit = _integer(self.branching_factor, "branching_factor", 2)
        rows = X if X is None or hasattr(X, "dtype") else np.asarray(X)
        x = None if rows is None else _features(rows)
        if online and hasattr(self, "_model"):
            model = self._model
            single = self._single
            model.update(x, self.threshold, limit, k, self.compute_labels)
        else:
            if x is None:
                raise ValueError("An initial batch is required")
            single = rows.dtype == np.float32
            model = _native.SummaryTree(x, self.threshold, limit, k, self.compute_labels, single)
        attrs = model.attributes()
        if single:
            attrs["subcluster_centers_"] = attrs["subcluster_centers_"].astype(np.float32)
        self._single = single
        self.__dict__.pop("labels_", None)
        for attr in ("labels_", "subcluster_labels_", "subcluster_sizes_"):
            if attr in attrs:
                attrs[attr] = attrs[attr].view(np.intp)
        self.__dict__.update(attrs)
        return self if x is None else self._store(model, x)

    def fit(self: _Birch, X: _Rows, y: object = None) -> _Birch:
        return self._train(X, False)

    def partial_fit(self: _Birch, X: _Rows | None = None, y: object = None) -> _Birch:
        """With no batch, perform only the final clustering of the summaries."""
        return self._train(X, True)

    def predict(self, X: _Rows) -> _Labels:
        return self._fitted().predict(_features(X)).view(np.intp)

    def transform(self, X: _Rows) -> _Distances:
        model = self._fitted()
        rows: Any = X if hasattr(X, "dtype") else np.asarray(X)
        result = model.transform(_features(rows))
        return result.astype(np.float32) if self._single and rows.dtype == np.float32 else result

    def fit_predict(self, X: _Rows, y: object = None) -> _Labels:
        self.fit(X)
        return self.labels_ if self.compute_labels else self.predict(X)

    def fit_transform(self, X: _Rows, y: object = None) -> _Distances:
        return self.fit(X).transform(X)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        self._fitted()
        return self._prefixed_names(input_features, len(self.subcluster_centers_))


class SpectralClustering(_Estimator):
    """Partition a normalized affinity graph using K-means, QR or discretization."""
    _estimator_type = "clusterer"
    _sparse_input = True
    _params = ("n_clusters", "n_components", "random_state", "n_init", "gamma", "affinity",
               "n_neighbors", "assign_labels", "degree", "coef0")

    labels_: _Labels
    affinity_matrix_: _Matrix | _CSR
    embedding_: _Values
    eigenvalues_: _Values

    def __init__(self, n_clusters: _Count = 8, *, n_components: _Count | None = None,
                 random_state: _Seed = None, n_init: _Count = 10, gamma: _Number | None = 1.,
                 affinity: str = "rbf", n_neighbors: _Count | None = 10,
                 assign_labels: str = "kmeans", degree: _Count = 3, coef0: _Number = 1.) -> None:
        self.n_clusters, self.n_components = n_clusters, n_components
        self.random_state, self.n_init = random_state, n_init
        self.gamma, self.affinity, self.n_neighbors = gamma, affinity, n_neighbors
        self.assign_labels, self.degree, self.coef0 = assign_labels, degree, coef0

    def fit(self: _Spectral, X: _Rows, y: object = None) -> _Spectral:
        x = _features(X)
        k = _integer(self.n_clusters, "n_clusters", 1)
        components = k if self.n_components is None else self.n_components
        options = (self.affinity, self.gamma, _integer(self.degree, "degree", 0), self.coef0)
        mode = (k, _integer(self.n_init, "n_init", 1), self.assign_labels)
        attrs = _spectral(x, options, self.n_neighbors, components, self.random_state, mode)
        attrs["labels_"] = attrs["labels_"].view(np.intp)
        self.__dict__.update(attrs)
        self.n_features_in_ = x.shape[1]
        return self

    def fit_predict(self, X: _Rows, y: object = None) -> _Labels:
        return self.fit(X).labels_


class _Biclusters(_Estimator):
    _params: tuple[str, ...] = ("n_clusters", "mini_batch", "init", "n_init", "random_state")

    row_labels_: _Labels
    column_labels_: _Labels
    rows_: NDArray[np.bool_]
    columns_: NDArray[np.bool_]

    def __init__(self, n_clusters: _Count | tuple[_Count, _Count], *, mini_batch: bool,
                 init: str, n_init: _Count, random_state: _Seed) -> None:
        self.n_clusters, self.mini_batch = n_clusters, mini_batch
        self.init, self.n_init, self.random_state = init, n_init, random_state

    def _fit(self, X, rows, columns, selection):
        x = _features(X)
        settings = (self.init, _integer(self.n_init, "n_init", 1), self.mini_batch, _seed(self.random_state))
        attrs = _native.bicluster(x, (rows, columns), selection, settings)
        self.row_labels_ = attrs["row_labels_"].view(np.intp)
        self.column_labels_ = attrs["column_labels_"].view(np.intp)
        row_ids = col_ids = np.arange(rows)
        if columns is not None:
            row_ids, col_ids = row_ids.repeat(columns), np.tile(np.arange(columns), rows)
        self.rows_ = row_ids[:, None] == self.row_labels_
        self.columns_ = col_ids[:, None] == self.column_labels_
        self.n_features_in_ = x.shape[1]
        return self

    @property
    def biclusters_(self) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
        return self.rows_, self.columns_

    def get_indices(self, i: _Count) -> tuple[_Labels, _Labels]:
        return np.flatnonzero(self.rows_[i]), np.flatnonzero(self.columns_[i])

    def get_shape(self, i: _Count) -> tuple[int, int]:
        rows, columns = self.get_indices(i)
        return len(rows), len(columns)

    @overload
    def get_submatrix(self, i: _Count, data: NDArray[_Scalar]) -> NDArray[_Scalar]: ...
    @overload
    def get_submatrix(self, i: _Count, data: _Rows) -> NDArray[np.generic] | _SparseRows: ...
    def get_submatrix(self, i: _Count, data: _Rows) -> NDArray[np.generic] | _SparseRows:
        rows, columns = self.get_indices(i)
        source: Any = data if hasattr(data, "shape") else np.asarray(data)
        return source[rows][:, columns]


class SpectralCoclustering(_Biclusters):
    """Partition rows and columns jointly, pairing each row group with a column group."""
    _sparse_input = True

    def __init__(self, n_clusters: _Count = 3, *, mini_batch: bool = False, init: str = "k-means++",
                 n_init: _Count = 10, random_state: _Seed = None) -> None:
        super().__init__(n_clusters, mini_batch=mini_batch, init=init, n_init=n_init, random_state=random_state)

    def fit(self: _Co, X: _Rows, y: object = None) -> _Co:
        return self._fit(X, _integer(self.n_clusters, "n_clusters", 2), None, ("scale", 1, 1))


class SpectralBiclustering(_Biclusters):
    """Learn a checkerboard of row and column groups."""
    _sparse_input = True
    _params = _Biclusters._params + ("method", "n_components", "n_best")

    def __init__(self, n_clusters: _Count | tuple[_Count, _Count] = 3, *, method: str = "bistochastic",
                 n_components: _Count = 6, n_best: _Count = 3, mini_batch: bool = False,
                 init: str = "k-means++", n_init: _Count = 10, random_state: _Seed = None) -> None:
        super().__init__(n_clusters, mini_batch=mini_batch, init=init, n_init=n_init, random_state=random_state)
        self.method, self.n_components, self.n_best = method, n_components, n_best

    def fit(self: _Bi, X: _Rows, y: object = None) -> _Bi:
        groups = self.n_clusters
        if isinstance(groups, (int, np.integer)):
            groups = (groups, groups)
        rows, cols = (_integer(k, "n_clusters", 1) for k in groups)
        selection = (self.method, _integer(self.n_components, "n_components", 1),
                     _integer(self.n_best, "n_best", 1))
        return self._fit(X, rows, cols, selection)
