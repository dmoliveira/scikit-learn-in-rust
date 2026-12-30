"""Weighted trees. Dense NaNs follow learned branches; absent sparse values are zero."""
import math
import warnings
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (_array, _class_multipliers, _Classifier, _Estimator, _features, _integer, _label_array,
                    _real_array, _Regressor, _seed, _weight_vector)
from ._row_types import _Rows

_Count = int | np.integer[Any]
_CountOrFraction = _Count | float | np.floating[Any]
_Features = _CountOrFraction | str | None
_Seed = _Count | np.random.RandomState | None
_TreeClassT = TypeVar("_TreeClassT", bound="_TreeClassification")
_TreeRegT = TypeVar("_TreeRegT", bound="_TreeRegression")
_Probabilities = NDArray[np.float64] | list[NDArray[np.float64]]


def _feature_count(value, p):
    if value is None:
        return p
    if value == "sqrt":
        return max(1, math.isqrt(p))
    if value == "log2":
        return max(1, p.bit_length() - 1)
    if isinstance(value, (float, np.floating)) and 0 < value <= 1:
        return max(1, int(p * value))
    return _integer(value, "max_features", 1)


def _minimum(value, name, minimum, n):
    if isinstance(value, (float, np.floating)) and 0 < value <= 1:
        return max(minimum, math.ceil(n * value))
    return _integer(value, name, minimum)


def _weight_fraction(value: float) -> float:
    if not isinstance(value, (int, float, np.integer, np.floating)) or not 0 <= value <= .5:
        raise ValueError("min_weight_fraction_leaf must be a number in [0, 0.5]")
    return value


def _class_weights(classes, codes, class_weight, sample_weight):
    weights = _weight_vector(sample_weight, len(codes))
    if weights is not None and weights.shape != (len(codes),):
        raise ValueError("Expected one weight per training row")
    if class_weight is None:
        return weights
    if isinstance(classes, list):
        if isinstance(class_weight, str) and class_weight == "balanced":
            by_column = [class_weight] * len(classes)
        elif (isinstance(class_weight, list) and len(class_weight) == len(classes)
              and all(isinstance(c, dict) for c in class_weight)):
            by_column = class_weight
        else:
            raise ValueError("Multi-output class_weight needs one dictionary per output or 'balanced'")
        product = np.ones(len(codes))
        for names, column, factor in zip(classes, codes.T, by_column):
            product *= _class_multipliers(names, column, factor)[column]
        return product if weights is None else weights * product
    factors = _class_multipliers(classes, codes, class_weight)
    return factors[codes] if weights is None else weights * factors[codes]


def _targets(values: NDArray[Any], rows: int, warn_column: bool) -> NDArray[Any]:
    if values.ndim not in (1, 2) or not values.size or len(values) != rows:
        raise ValueError("Expected one nonempty target row per sample")
    if values.ndim == 2 and values.shape[1] == 1:
        if warn_column:
            try:
                from sklearn.exceptions import DataConversionWarning  # type: ignore[import-untyped]
            except ImportError:
                DataConversionWarning = UserWarning
            warnings.warn("A column-vector y was passed when a 1d array was expected; "
                          "use y.ravel() for a single target.", DataConversionWarning, stacklevel=3)
        return values[:, 0]
    return values


class _TreeSettings(_Estimator):
    _allow_nan = True
    _sparse_input = True
    # Defaults for models saved before the corresponding setting was added.
    min_weight_fraction_leaf: float = 0.
    ccp_alpha: float = 0.
    max_leaf_nodes: _Count | None = None
    _criterion: str
    _params: tuple[str, ...] = (
        "criterion", "splitter", "max_depth", "min_samples_split", "min_samples_leaf",
        "min_weight_fraction_leaf", "max_features", "random_state", "max_leaf_nodes",
        "min_impurity_decrease", "ccp_alpha",
    )
    _splitter = "best"
    _features: str | float | None = None
    feature_importances_: NDArray[np.float64]

    def __init__(self, *, criterion: str | None = "squared_error", splitter: str | None = "best",
                 max_depth: _Count | None = None, min_samples_split: _CountOrFraction = 2,
                 min_samples_leaf: _CountOrFraction = 1, min_weight_fraction_leaf: float = 0.,
                 max_features: _Features = None, max_leaf_nodes: _Count | None = None,
                 random_state: _Seed = None, min_impurity_decrease: float = 0.0,
                 ccp_alpha: float = 0.) -> None:
        self.criterion = self._criterion if criterion is None else criterion
        self.splitter = self._splitter if splitter is None else splitter
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = self._features if max_features is ... else max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.random_state = random_state
        self.min_impurity_decrease = min_impurity_decrease
        self.ccp_alpha = ccp_alpha

    def _training_matrix(self, X):
        return _features(self._checked_matrix(X))

    def _settings(self, x):
        if self.splitter not in ("best", "random"):
            raise ValueError("splitter must be 'best' or 'random'")
        fraction = _weight_fraction(self.min_weight_fraction_leaf)
        if not isinstance(self.ccp_alpha, (int, float, np.integer, np.floating)):
            raise ValueError("ccp_alpha must be finite and nonnegative")
        depth = None if self.max_depth is None else _integer(self.max_depth, "max_depth", 1)
        leaves = None if self.max_leaf_nodes is None else _integer(self.max_leaf_nodes, "max_leaf_nodes", 2)
        return (depth, _minimum(self.min_samples_split, "min_samples_split", 2, x.shape[0]),
                _minimum(self.min_samples_leaf, "min_samples_leaf", 1, x.shape[0]),
                self.min_impurity_decrease, _feature_count(self.max_features, x.shape[1]),
                _seed(self.random_state), fraction, self.ccp_alpha, leaves)

    def _query(self, X: _Rows) -> Any:
        return _features(self._checked_matrix(X, self.n_features_in_))

    def apply(self, X: _Rows) -> NDArray[np.intp]:
        return self._fitted().apply(self._query(X)).view(np.intp)


class _Tree(_TreeSettings):
    _factory = _native.Branches
    _depth: int
    _leaves: int
    max_features_: int
    n_outputs_: int

    def _finish(self, model, x, settings, outputs):
        self._depth, self._leaves, importance = model.stats()
        self.feature_importances_ = np.asarray(importance)
        self.max_features_, self.n_outputs_ = settings[4], outputs
        return self._store(model, x)

    def get_depth(self) -> int:
        self._fitted()
        return self._depth

    def get_n_leaves(self) -> int:
        self._fitted()
        return self._leaves


class _TreeClassification(_Classifier):
    _criterion = "gini"
    _target_multi_output = True
    classes_: NDArray[Any] | list[NDArray[Any]]
    n_classes_: int | NDArray[np.intp] | list[int]

    if TYPE_CHECKING:
        class_weight: Any
        splitter: str
        criterion: str
        _factory: Any
        def _training_matrix(self, X: _Rows) -> Any: ...
        def _settings(self, x: Any) -> Any: ...
        def _finish(self, model: Any, x: Any, settings: Any, outputs: int) -> Any: ...

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_label = True
        return tags

    def _training_settings(self, x, classes, codes, sample_weight):
        w = _class_weights(classes, codes, self.class_weight, sample_weight)
        return self._settings(x), w

    def fit(self: _TreeClassT, X: _Rows, y: ArrayLike,
            sample_weight: ArrayLike | None = None) -> _TreeClassT:
        x = self._training_matrix(X)
        target = _targets(_label_array(y), x.shape[0], getattr(self, "_warn_column", False))
        classes: NDArray[Any] | list[NDArray[Any]]
        if target.ndim == 1:
            classes, codes = self._labels(target)
        else:
            columns = [self._labels(column) for column in target.T]
            classes = [names for names, _ in columns]
            codes = np.column_stack([column for _, column in columns])
        settings, w = self._training_settings(x, classes, codes, sample_weight)
        model = self._factory.classifier(x, codes, settings, self.splitter == "random",
                                         self.criterion, w)
        self._finish(model, x, settings, len(classes) if isinstance(classes, list) else 1)
        self.classes_ = classes
        if isinstance(classes, list):
            counts = [len(c) for c in classes]
            self.n_classes_ = np.asarray(counts, dtype=np.intp) if isinstance(self, _Tree) else counts
        else:
            self.n_classes_ = len(classes)
        return self

    def predict(self, X: _Rows) -> NDArray[Any]:
        codes = self._fitted().predict(_features(self._checked_matrix(X, self.n_features_in_)))
        if isinstance(self.classes_, list):
            return np.column_stack([names[codes[:, j]] for j, names in enumerate(self.classes_)])
        return self.classes_[codes]

    def predict_proba(self, X: _Rows) -> _Probabilities:
        """One probability matrix per output, or a matrix for a single output."""
        return self._fitted().probabilities(_features(self._checked_matrix(X, self.n_features_in_)), False)

    def predict_log_proba(self, X: _Rows) -> _Probabilities:
        return self._fitted().probabilities(_features(self._checked_matrix(X, self.n_features_in_)), True)

    def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        return self._score_outputs(y, self.predict(X), sample_weight)


class _TreeRegression(_Regressor):
    _criterion = "squared_error"
    _target_multi_output = True

    if TYPE_CHECKING:
        criterion: str
        splitter: str
        _factory: Any
        def _training_matrix(self, X: _Rows) -> Any: ...
        def _settings(self, x: Any) -> Any: ...
        def _finish(self, model: Any, x: Any, settings: Any, outputs: int) -> Any: ...
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...

    def fit(self: _TreeRegT, X: _Rows, y: ArrayLike,
            sample_weight: ArrayLike | None = None) -> _TreeRegT:
        if self.criterion != "squared_error":
            raise ValueError("Expected criterion='squared_error'")
        x = self._training_matrix(X)
        target = _targets(_real_array(y), x.shape[0], getattr(self, "_warn_column", False))
        w = _weight_vector(sample_weight, x.shape[0])
        settings = self._settings(x)
        model = self._factory.regressor(x, target, settings, self.splitter == "random", w)
        outputs = 1 if target.ndim == 1 else target.shape[1]
        return cast(_TreeRegT, self._finish(model, x, settings, outputs))

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().predict(_features(self._checked_matrix(X, self.n_features_in_)))


class DecisionTreeClassifier(_TreeClassification, _Tree):
    """Class probabilities from weighted leaf frequencies. Ties favor the smallest label."""
    _params = _Tree._params + ("class_weight",)

    def __init__(self, *, criterion: str | None = "gini", splitter: str | None = "best",
                 max_depth: _Count | None = None, min_samples_split: _CountOrFraction = 2,
                 min_samples_leaf: _CountOrFraction = 1, min_weight_fraction_leaf: float = 0.,
                 max_features: _Features = None, max_leaf_nodes: _Count | None = None,
                 random_state: _Seed = None, min_impurity_decrease: float = 0.0,
                 class_weight: Any = None, ccp_alpha: float = 0.) -> None:
        super().__init__(criterion=criterion, splitter=splitter, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         min_weight_fraction_leaf=min_weight_fraction_leaf,
                         max_features=max_features, random_state=random_state, max_leaf_nodes=max_leaf_nodes,
                         min_impurity_decrease=min_impurity_decrease, ccp_alpha=ccp_alpha)
        self.class_weight = class_weight


class DecisionTreeRegressor(_TreeRegression, _Tree):
    """Fit a constant response per leaf by minimizing squared error."""


class ExtraTreeClassifier(DecisionTreeClassifier):
    """Random thresholds with square-root feature sampling by default."""
    _splitter = "random"
    _features = "sqrt"

    def __init__(self, *, criterion: str | None = "gini", splitter: str | None = "random",
                 max_depth: _Count | None = None, min_samples_split: _CountOrFraction = 2,
                 min_samples_leaf: _CountOrFraction = 1, min_weight_fraction_leaf: float = 0.,
                 max_features: _Features = "sqrt", max_leaf_nodes: _Count | None = None,
                 random_state: _Seed = None, min_impurity_decrease: float = 0.0,
                 class_weight: Any = None, ccp_alpha: float = 0.) -> None:
        super().__init__(criterion=criterion, splitter=splitter, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         min_weight_fraction_leaf=min_weight_fraction_leaf,
                         max_features=max_features, random_state=random_state, max_leaf_nodes=max_leaf_nodes,
                         min_impurity_decrease=min_impurity_decrease, class_weight=class_weight,
                         ccp_alpha=ccp_alpha)


class ExtraTreeRegressor(DecisionTreeRegressor):
    """Draw one threshold per candidate feature using a seeded Rust RNG."""
    _splitter = "random"
    _features = 1.0

    def __init__(self, *, criterion: str | None = "squared_error", splitter: str | None = "random",
                 max_depth: _Count | None = None, min_samples_split: _CountOrFraction = 2,
                 min_samples_leaf: _CountOrFraction = 1, min_weight_fraction_leaf: float = 0.,
                 max_features: _Features = 1.0, max_leaf_nodes: _Count | None = None,
                 random_state: _Seed = None, min_impurity_decrease: float = 0.0,
                 ccp_alpha: float = 0.) -> None:
        super().__init__(criterion=criterion, splitter=splitter, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         min_weight_fraction_leaf=min_weight_fraction_leaf,
                         max_features=max_features, random_state=random_state, max_leaf_nodes=max_leaf_nodes,
                         min_impurity_decrease=min_impurity_decrease, ccp_alpha=ccp_alpha)
