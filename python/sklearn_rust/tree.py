"""Weighted trees. Dense NaNs follow learned branches; absent sparse values are zero."""
import math
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (_array, _class_multipliers, _Classifier, _Estimator, _features, _integer, _Regressor,
                    _seed, _weight_vector)
from ._row_types import _Rows

_Count = int | np.integer[Any]
_CountOrFraction = _Count | float | np.floating[Any]
_Features = _CountOrFraction | str | None
_Seed = _Count | np.random.RandomState | None
_TreeClassT = TypeVar("_TreeClassT", bound="_TreeClassification")
_TreeRegT = TypeVar("_TreeRegT", bound="_TreeRegression")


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


def _class_weights(classes, codes, class_weight, sample_weight):
    weights = _weight_vector(sample_weight, len(codes))
    if weights is not None and weights.shape != codes.shape:
        raise ValueError("Expected one weight per training row")
    if class_weight is None:
        return weights
    factors = _class_multipliers(classes, codes, class_weight)
    return factors[codes] if weights is None else weights * factors[codes]


class _TreeSettings(_Estimator):
    _criterion: str
    _params: tuple[str, ...] = (
        "criterion", "splitter", "max_depth", "min_samples_split", "min_samples_leaf",
        "max_features", "random_state", "min_impurity_decrease",
    )
    _splitter = "best"
    _features: str | float | None = None
    feature_importances_: NDArray[np.float64]

    def __init__(self, *, criterion: str | None = "squared_error", splitter: str | None = "best",
                 max_depth: _Count | None = None, min_samples_split: _CountOrFraction = 2,
                 min_samples_leaf: _CountOrFraction = 1, max_features: _Features = None,
                 random_state: _Seed = None, min_impurity_decrease: float = 0.0) -> None:
        self.criterion = self._criterion if criterion is None else criterion
        self.splitter = self._splitter if splitter is None else splitter
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = self._features if max_features is ... else max_features
        self.random_state = random_state
        self.min_impurity_decrease = min_impurity_decrease

    @staticmethod
    def _training_matrix(X):
        x = _array(X)
        if x.ndim != 2 or not x.size:
            raise ValueError("Expected a nonempty dense matrix")
        return x

    def _settings(self, x):
        if self.splitter not in ("best", "random"):
            raise ValueError("splitter must be 'best' or 'random'")
        depth = None if self.max_depth is None else _integer(self.max_depth, "max_depth", 1)
        return (depth, _minimum(self.min_samples_split, "min_samples_split", 2, x.shape[0]),
                _minimum(self.min_samples_leaf, "min_samples_leaf", 1, x.shape[0]),
                self.min_impurity_decrease, _feature_count(self.max_features, x.shape[1]),
                _seed(self.random_state))

    def apply(self, X: ArrayLike) -> NDArray[np.intp]:
        return self._fitted().apply(_array(X)).astype(np.intp, copy=False)


class _TreeRows(_TreeSettings):
    _allow_nan = True
    _sparse_input = True

    def _training_matrix(self, X):
        return _features(self._checked_matrix(X))

    def apply(self, X: _Rows) -> NDArray[np.intp]:
        return self._fitted().apply(_features(self._checked_matrix(X, self.n_features_in_))).view(np.intp)


class _Tree(_TreeRows):
    _factory = _native.Branches
    _depth: int
    _leaves: int
    max_features_: int
    n_outputs_: int

    def _finish(self, model, x, settings):
        self._depth, self._leaves, importance = model.stats()
        self.feature_importances_ = np.asarray(importance)
        self.max_features_, self.n_outputs_ = settings[4], 1
        return self._store(model, x)

    def get_depth(self) -> int:
        self._fitted()
        return self._depth

    def get_n_leaves(self) -> int:
        self._fitted()
        return self._leaves


class _TreeClassification(_Classifier):
    _criterion = "gini"
    classes_: NDArray[Any]
    n_classes_: int

    if TYPE_CHECKING:
        class_weight: Any
        splitter: str
        criterion: str
        _factory: Any
        def _training_matrix(self, X: _Rows) -> Any: ...
        def _settings(self, x: Any) -> Any: ...
        def _finish(self, model: Any, x: Any, settings: Any) -> Any: ...
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...

    def _training_settings(self, x, classes, codes, sample_weight):
        w = _class_weights(classes, codes, self.class_weight, sample_weight)
        return self._settings(x), w

    def fit(self: _TreeClassT, X: _Rows, y: ArrayLike,
            sample_weight: ArrayLike | None = None) -> _TreeClassT:
        x = self._training_matrix(X)
        classes, codes = self._labels(y)
        settings, w = self._training_settings(x, classes, codes, sample_weight)
        model = self._factory.classifier(x, codes, settings, self.splitter == "random",
                                         self.criterion, w)
        self._finish(model, x, settings)
        self.classes_, self.n_classes_ = classes, len(classes)
        return self

    def predict(self, X: _Rows) -> NDArray[Any]:
        codes = self._fitted().predict(_features(self._checked_matrix(X, self.n_features_in_)))
        return self.classes_[codes]

    def predict_proba(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().probabilities(_features(self._checked_matrix(X, self.n_features_in_)), False)

    def predict_log_proba(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().probabilities(_features(self._checked_matrix(X, self.n_features_in_)), True)


class _TreeRegression(_Regressor):
    _criterion = "squared_error"

    if TYPE_CHECKING:
        criterion: str
        splitter: str
        _factory: Any
        def _training_matrix(self, X: _Rows) -> Any: ...
        def _settings(self, x: Any) -> Any: ...
        def _finish(self, model: Any, x: Any, settings: Any) -> Any: ...
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...

    def fit(self: _TreeRegT, X: _Rows, y: ArrayLike,
            sample_weight: ArrayLike | None = None) -> _TreeRegT:
        if self.criterion != "squared_error":
            raise ValueError("Expected criterion='squared_error'")
        x = self._training_matrix(X)
        w = _weight_vector(sample_weight, x.shape[0])
        settings = self._settings(x)
        model = self._factory.regressor(x, _array(y), settings, self.splitter == "random", w)
        return cast(_TreeRegT, self._finish(model, x, settings))

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().predict(_features(self._checked_matrix(X, self.n_features_in_)))


class DecisionTreeClassifier(_TreeClassification, _Tree):
    """Class probabilities from weighted leaf frequencies. Ties favor the smallest label."""
    _params = _Tree._params + ("class_weight",)

    def __init__(self, *, criterion: str | None = "gini", splitter: str | None = "best",
                 max_depth: _Count | None = None, min_samples_split: _CountOrFraction = 2,
                 min_samples_leaf: _CountOrFraction = 1, max_features: _Features = None,
                 random_state: _Seed = None, min_impurity_decrease: float = 0.0,
                 class_weight: Any = None) -> None:
        super().__init__(criterion=criterion, splitter=splitter, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         max_features=max_features, random_state=random_state,
                         min_impurity_decrease=min_impurity_decrease)
        self.class_weight = class_weight


class DecisionTreeRegressor(_TreeRegression, _Tree):
    """Fit a constant response per leaf by minimizing squared error."""


class ExtraTreeClassifier(DecisionTreeClassifier):
    """Random thresholds with square-root feature sampling by default."""
    _splitter = "random"
    _features = "sqrt"

    def __init__(self, *, criterion: str | None = "gini", splitter: str | None = "random",
                 max_depth: _Count | None = None, min_samples_split: _CountOrFraction = 2,
                 min_samples_leaf: _CountOrFraction = 1, max_features: _Features = "sqrt",
                 random_state: _Seed = None, min_impurity_decrease: float = 0.0,
                 class_weight: Any = None) -> None:
        super().__init__(criterion=criterion, splitter=splitter, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         max_features=max_features, random_state=random_state,
                         min_impurity_decrease=min_impurity_decrease, class_weight=class_weight)


class ExtraTreeRegressor(DecisionTreeRegressor):
    """Draw one threshold per candidate feature using a seeded Rust RNG."""
    _splitter = "random"
    _features = 1.0

    def __init__(self, *, criterion: str | None = "squared_error", splitter: str | None = "random",
                 max_depth: _Count | None = None, min_samples_split: _CountOrFraction = 2,
                 min_samples_leaf: _CountOrFraction = 1, max_features: _Features = 1.0,
                 random_state: _Seed = None, min_impurity_decrease: float = 0.0) -> None:
        super().__init__(criterion=criterion, splitter=splitter, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         max_features=max_features, random_state=random_state,
                         min_impurity_decrease=min_impurity_decrease)
