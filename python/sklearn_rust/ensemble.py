"""Parallel forests with deterministic prediction order and optional out-of-bag scores."""
import warnings
from typing import TYPE_CHECKING, Any, Callable, Iterator, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (_array, _check_real, _Classifier, _csr_rows, _Estimator, _estimator_type_of, _features, _fresh_estimator,
                    _input_names, _integer, _label_array, _not_fitted, _real_array, _Regressor, _require_full, _seed,
                    _unpack, _weight_vector, _wrapped_is_fitted)
from ._histogram import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from ._members import _EnsembleMembers
from ._row_types import _DenseOrCSR, _Rows
from ._voting import VotingClassifier, VotingRegressor
from .tree import (_class_weights, _Count, _CountOrFraction, _Features, _minimum, _Seed,
                   _TreeClassification, _TreeRegression, _TreeSettings, _weight_fraction)


class _Forest(_TreeSettings):
    n_outputs_: int
    _warn_column = True
    _factory = _native.Grove
    _params = ("n_estimators", "bootstrap", "oob_score", "max_samples") + tuple(
        p for p in _TreeSettings._params if p != "splitter"
    )

    def __init__(self, n_estimators: _Count = 100, *, criterion: str | None = "squared_error",
                 max_depth: _Count | None = None, min_samples_split: _CountOrFraction = 2,
                 min_samples_leaf: _CountOrFraction = 1, min_weight_fraction_leaf: float = 0.,
                 max_features: _Features = 1.0, max_leaf_nodes: _Count | None = None,
                 min_impurity_decrease: float = 0.0, bootstrap: bool | None = True,
                 oob_score: bool = False, random_state: _Seed = None,
                 max_samples: _CountOrFraction | None = None, ccp_alpha: float = 0.) -> None:
        super().__init__(criterion=criterion, splitter=self._splitter, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         min_weight_fraction_leaf=min_weight_fraction_leaf,
                         max_features=max_features, random_state=random_state, max_leaf_nodes=max_leaf_nodes,
                         min_impurity_decrease=min_impurity_decrease, ccp_alpha=ccp_alpha)
        self.n_estimators = n_estimators
        self.bootstrap = self._splitter == "best" if bootstrap is None else bootstrap
        self.oob_score = oob_score
        self.max_samples = max_samples

    def _training_matrix(self, X):
        if hasattr(X, "tocsr"):
            return super()._training_matrix(X)
        return self._factory.columns(_array(self._checked_matrix(X)))

    def _settings(self, x):
        base = super()._settings(x)
        draws = self.max_samples
        fraction = None
        if isinstance(draws, (float, np.floating)):
            # Rust resolves the count after global class balancing.
            fraction, draws = float(draws), None
        elif draws is not None:
            draws = _integer(draws, "max_samples", 1)
        return (base, _integer(self.n_estimators, "n_estimators", 1), self.bootstrap, draws,
                self.oob_score, fraction)

    def _finish(self, result, x, settings, outputs):
        model, draws = result
        if isinstance(self.max_samples, (float, np.floating)) and draws < max(10, x.shape[0] ** (1 / 3)):
            warnings.warn(f"Using max_samples={self.max_samples} results in a low number "
                          f"({draws}) of bootstrap samples. Consider an integer max_samples.",
                          UserWarning, stacklevel=3)
        oob = model.oob()
        if oob is not None and not oob[1].all():
            warnings.warn("Some rows have no out-of-bag predictions; increase n_estimators",
                          RuntimeWarning, stacklevel=3)
        self._n_samples_bootstrap = draws if self.bootstrap else None
        for name in ("oob_score_", "oob_counts_", "oob_decision_function_", "oob_prediction_"):
            self.__dict__.pop(name, None)
        if oob is not None:
            self.oob_score_, self.oob_counts_, values = oob
            if isinstance(self, _TreeClassification):
                self.oob_decision_function_ = (values if outputs == 1 else
                                               values.reshape(len(values), outputs, -1).transpose(0, 2, 1))
            else:
                self.oob_prediction_ = values[:, 0] if outputs == 1 else values
        self.feature_importances_ = np.asarray(model.importance())
        self.n_outputs_ = outputs
        return self._store(model, x)


class RandomForestClassifier(_TreeClassification, _Forest):
    """Average class probabilities across bootstrapped CART trees.

    ``class_weight="balanced_subsample"`` balances each tree's own draw.
    ``"balanced"`` uses the weighted class frequencies before sampling.
    """
    _features = "sqrt"
    _params = _Forest._params + ("class_weight",)

    def __init__(self, n_estimators: _Count = 100, *, criterion: str | None = "gini",
                 max_depth: _Count | None = None, min_samples_split: _CountOrFraction = 2,
                 min_samples_leaf: _CountOrFraction = 1, min_weight_fraction_leaf: float = 0.,
                 max_features: _Features = "sqrt", max_leaf_nodes: _Count | None = None,
                 min_impurity_decrease: float = 0.0, bootstrap: bool | None = True,
                 oob_score: bool = False, random_state: _Seed = None, class_weight: Any = None,
                 max_samples: _CountOrFraction | None = None, ccp_alpha: float = 0.) -> None:
        super().__init__(n_estimators, criterion=criterion, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         min_weight_fraction_leaf=min_weight_fraction_leaf,
                         max_features=max_features, min_impurity_decrease=min_impurity_decrease,
                         max_leaf_nodes=max_leaf_nodes,
                         bootstrap=bootstrap, oob_score=oob_score, random_state=random_state,
                         max_samples=max_samples, ccp_alpha=ccp_alpha)
        self.class_weight = class_weight

    def _training_settings(self, x, classes, codes, sample_weight):
        # Resolve dictionaries against original labels here. The forest needs
        # the original row weights to balance either before or after sampling.
        if self.oob_score and isinstance(classes, list):
            if classes[0].dtype.kind not in "biuf" or np.unique(np.concatenate(classes)).size > 2:
                raise ValueError("Cannot compute OOB estimates for multiclass-multioutput targets")
            if len({len(c) for c in classes}) != 1:
                raise ValueError("OOB estimates require the same number of classes per output")
        balance = self.class_weight if isinstance(self.class_weight, str) else None
        factors = self.class_weight if balance is None else None
        w = _class_weights(classes, codes, factors, sample_weight)
        return (self._settings(x), balance), w


class RandomForestRegressor(_TreeRegression, _Forest):
    """Average squared-error regression trees fitted on bootstrap draws."""
    _features = 1.0


class ExtraTreesClassifier(RandomForestClassifier):
    """Average randomized classification trees, by default without bootstrapping."""
    _splitter = "random"

    def __init__(self, n_estimators: _Count = 100, *, criterion: str | None = "gini",
                 max_depth: _Count | None = None, min_samples_split: _CountOrFraction = 2,
                 min_samples_leaf: _CountOrFraction = 1, min_weight_fraction_leaf: float = 0.,
                 max_features: _Features = "sqrt", max_leaf_nodes: _Count | None = None,
                 min_impurity_decrease: float = 0.0, bootstrap: bool | None = False,
                 oob_score: bool = False, random_state: _Seed = None, class_weight: Any = None,
                 max_samples: _CountOrFraction | None = None, ccp_alpha: float = 0.) -> None:
        super().__init__(n_estimators, criterion=criterion, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         min_weight_fraction_leaf=min_weight_fraction_leaf,
                         max_features=max_features, min_impurity_decrease=min_impurity_decrease,
                         max_leaf_nodes=max_leaf_nodes,
                         bootstrap=bootstrap, oob_score=oob_score, random_state=random_state,
                         class_weight=class_weight, max_samples=max_samples, ccp_alpha=ccp_alpha)


class ExtraTreesRegressor(RandomForestRegressor):
    """Average randomized regression trees, by default without bootstrapping."""
    _splitter = "random"

    def __init__(self, n_estimators: _Count = 100, *, criterion: str | None = "squared_error",
                 max_depth: _Count | None = None, min_samples_split: _CountOrFraction = 2,
                 min_samples_leaf: _CountOrFraction = 1, min_weight_fraction_leaf: float = 0.,
                 max_features: _Features = 1.0, max_leaf_nodes: _Count | None = None,
                 min_impurity_decrease: float = 0.0, bootstrap: bool | None = False,
                 oob_score: bool = False, random_state: _Seed = None,
                 max_samples: _CountOrFraction | None = None, ccp_alpha: float = 0.) -> None:
        super().__init__(n_estimators, criterion=criterion, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         min_weight_fraction_leaf=min_weight_fraction_leaf,
                         max_features=max_features, min_impurity_decrease=min_impurity_decrease,
                         max_leaf_nodes=max_leaf_nodes,
                         bootstrap=bootstrap, oob_score=oob_score, random_state=random_state,
                         max_samples=max_samples, ccp_alpha=ccp_alpha)


_BoostT = TypeVar("_BoostT", bound="_Boosting")


class _Boosting(_TreeSettings):
    _allow_nan = False
    _criterion = "squared_error"
    _loss: str
    n_trees_per_iteration_: int
    n_estimators_: int
    max_features_: int
    train_score_: NDArray[np.float64]
    oob_score_: float
    oob_scores_: NDArray[np.float64]
    oob_improvement_: NDArray[np.float64]
    _params = ("loss", "learning_rate", "n_estimators", "subsample", "init") + tuple(
        p for p in _TreeSettings._params if p not in ("splitter", "criterion")
    )

    def __init__(self, *, loss: str | None = "squared_error", learning_rate: float = .1,
                 n_estimators: _Count = 100, subsample: float = 1.,
                 min_samples_split: _CountOrFraction = 2, min_samples_leaf: _CountOrFraction = 1,
                 min_weight_fraction_leaf: float = 0., max_depth: _Count | None = 3,
                 min_impurity_decrease: float = 0.0,
                 init: str | None = None, random_state: _Seed = None, max_features: _Features = None,
                 max_leaf_nodes: _Count | None = None, ccp_alpha: float = 0., alpha: float = .9) -> None:
        super().__init__(max_depth=max_depth, min_samples_split=min_samples_split,
                         min_samples_leaf=min_samples_leaf, min_impurity_decrease=min_impurity_decrease,
                         min_weight_fraction_leaf=min_weight_fraction_leaf,
                         random_state=random_state, max_features=max_features,
                         max_leaf_nodes=max_leaf_nodes, ccp_alpha=ccp_alpha)
        self.loss = self._loss if loss is None else loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.init = init
        if isinstance(self, GradientBoostingRegressor):
            self.alpha = alpha

    def fit(self: _BoostT, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _BoostT:
        regression = isinstance(self, GradientBoostingRegressor)
        losses = ("squared_error", "absolute_error", "quantile") if regression else ("log_loss",)
        if self.loss not in losses or self.init not in (None, "zero"):
            raise ValueError(f"Expected loss in {losses} and init=None or 'zero'")
        if isinstance(self, GradientBoostingRegressor) and not 0 < self.alpha < 1:
            raise ValueError("alpha must be strictly between zero and one")
        x = self._training_matrix(X)
        w = _weight_vector(sample_weight, x.shape[0], preserve_unit=regression)
        base = self._settings(x)
        settings = (base, _integer(self.n_estimators, "n_estimators", 1), self.learning_rate,
                    self.subsample, self.init == "zero")
        if isinstance(self, GradientBoostingClassifier):
            classes, codes = self._labels(y)
            model = _native.Boost.classifier(x, codes, settings, w)
            self.classes_, self.n_classes_ = classes, len(classes)
        else:
            model = _native.Boost.regressor(x, _array(y), settings, w, self.loss, getattr(self, "alpha", .9))
        self.n_trees_per_iteration_, importance, train, oob = model.stats()
        self.n_estimators_ = len(train)
        self.max_features_ = base[4]
        self.feature_importances_, self.train_score_ = np.asarray(importance), np.asarray(train)
        if oob is not None:
            self.oob_scores_, self.oob_improvement_ = map(np.asarray, oob)
            self.oob_score_ = self.oob_scores_[-1]
        else:
            for key in ("oob_score_", "oob_scores_", "oob_improvement_"):
                self.__dict__.pop(key, None)
        return self._store(model, x)


class GradientBoostingRegressor(_Regressor, _Boosting):
    """Fit squared, absolute or quantile loss on dense or finite sparse features.

    For ``loss="quantile"``, ``alpha`` selects the target quantile.
    """
    _loss = "squared_error"
    alpha = .9
    _params = _Boosting._params + ("alpha",)

    if TYPE_CHECKING:
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().raw(self._query(X))[:, 0]

    def staged_predict(self, X: _Rows) -> Iterator[NDArray[np.float64]]:
        stages = self._fitted().stages(self._query(X), False)
        return (raw[:, 0] for raw in stages)


class GradientBoostingClassifier(_Classifier, _Boosting):
    """Learn binary or multiclass log odds on dense or finite sparse features."""
    _loss = "log_loss"
    classes_: NDArray[Any]
    n_classes_: int

    if TYPE_CHECKING:
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...

    def __init__(self, *, loss: str | None = "log_loss", learning_rate: float = .1,
                 n_estimators: _Count = 100, subsample: float = 1.,
                 min_samples_split: _CountOrFraction = 2, min_samples_leaf: _CountOrFraction = 1,
                 min_weight_fraction_leaf: float = 0., max_depth: _Count | None = 3,
                 min_impurity_decrease: float = 0.0,
                 init: str | None = None, random_state: _Seed = None, max_features: _Features = None,
                 max_leaf_nodes: _Count | None = None, ccp_alpha: float = 0.) -> None:
        super().__init__(loss=loss, learning_rate=learning_rate, n_estimators=n_estimators,
                         subsample=subsample, min_samples_split=min_samples_split,
                         min_samples_leaf=min_samples_leaf, max_depth=max_depth,
                         min_weight_fraction_leaf=min_weight_fraction_leaf,
                         min_impurity_decrease=min_impurity_decrease, init=init,
                         random_state=random_state, max_features=max_features,
                         max_leaf_nodes=max_leaf_nodes, ccp_alpha=ccp_alpha)

    def apply(self, X: _Rows) -> NDArray[np.intp]:
        leaves = super().apply(X)
        return leaves.reshape(len(leaves), self.n_estimators_, self.n_trees_per_iteration_)

    def decision_function(self, X: _Rows) -> NDArray[np.float64]:
        scores = self._fitted().raw(self._query(X))
        return scores[:, 0] if self.n_classes_ == 2 else scores

    def predict(self, X: _Rows) -> NDArray[Any]:
        scores = self._fitted().raw(self._query(X))
        return self._decode(scores, self.classes_)

    @staticmethod
    def _decode(scores: NDArray[np.float64], classes: NDArray[Any]) -> NDArray[Any]:
        codes = (scores[:, 0] >= 0).astype(np.intp) if len(classes) == 2 else scores.argmax(1)
        return classes[codes]

    def predict_proba(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().probabilities(self._query(X), False)

    def predict_log_proba(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().probabilities(self._query(X), True)

    def staged_decision_function(self, X: _Rows) -> Iterator[NDArray[np.float64]]:
        return self._fitted().stages(self._query(X), False)

    def staged_predict_proba(self, X: _Rows) -> Iterator[NDArray[np.float64]]:
        return self._fitted().stages(self._query(X), True)

    def staged_predict(self, X: _Rows) -> Iterator[NDArray[Any]]:
        stages = self.staged_decision_function(X)
        classes = self.classes_
        return (self._decode(scores, classes) for scores in stages)


def _stack_partition(splits, n):
    """The final estimator needs exactly one held-out prediction per row."""
    if isinstance(splits, _native.PlainFolds):
        return splits  # Already a partition; each member can replay the compact plan.
    fold_of = np.zeros(n, dtype=np.intp)
    visits = 0
    checked = []
    for fold, (train, test) in enumerate(splits, start=1):
        rows = np.asarray(test)
        if rows.dtype == bool and rows.shape == (n,):
            rows = np.flatnonzero(rows)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not rows.size
                or rows.min() < 0 or rows.max() >= n):
            raise ValueError("Expected a partition of valid row indices")
        fold_of[rows] = fold
        visits += len(rows)
        checked.append((np.asarray(train), rows))
    if visits != n or not fold_of.all():
        raise ValueError("Stacking requires validation folds to form a partition")
    # Each position belongs to exactly one validation fold. A training set
    # may omit other rows or reuse them across different folds.
    for fold, (train, rows) in enumerate(checked, start=1):
        overlap = rows[train[rows]] if train.dtype == bool else train[fold_of[train] == fold]
        if overlap.size:
            raise ValueError(f"Stacking fold {fold} uses row {overlap[0]} for both training and validation")
    return checked


def _stack_method(name, model, requested):
    methods = ("predict_proba", "decision_function", "predict")
    for method in methods:
        if requested in ("auto", method) and callable(getattr(model, method, None)):
            return method
    raise ValueError(f"Estimator {name!r} does not support stack_method={requested!r}")


def _stack_predictions(model, x, method, classes, *, fold=False):
    """Use the same column layout for held-out predictions and inference."""
    pred = np.asarray(getattr(model, method)(x))
    if pred.ndim not in (1, 2) or len(pred) != x.shape[0]:
        raise ValueError("Expected one prediction per row")
    if method == "predict":
        # Prefit classifiers can predict labels rather than encoded indices.
        if classes is not None and pred.dtype.kind not in "biuf":
            pred = _Classifier._known_labels(pred, classes)
        return pred[:, None] if pred.ndim == 1 else pred
    if method == "predict_proba" and (pred.ndim != 2 or pred.shape[1] != len(model.classes_)):
        raise ValueError("Expected one probability column per class")
    if len(model.classes_) != len(classes):
        if not fold:
            raise ValueError("Fitted member and stack disagree on the number of classes")
        if pred.ndim != 2 or pred.shape[1] != len(model.classes_):
            raise ValueError("Cannot align decision scores from a fold with missing classes")
        warnings.warn("Training fold is missing classes; padding its prediction columns.",
                      RuntimeWarning, stacklevel=3)
        fill = 0. if method == "predict_proba" else np.finfo(np.float64).min
        aligned = np.full((len(pred), len(classes)), fill)
        # Training class labels are indices into the full sorted vocabulary.
        aligned[:, model.classes_] = pred
        pred = aligned
    if method == "predict_proba" and len(classes) == 2:
        return pred[:, 1:]  # The two probabilities sum to one.
    return pred[:, None] if pred.ndim == 1 else pred


def _stack_columns(blocks, x, passthrough):
    if passthrough:
        if hasattr(x, "tocsr"):
            from scipy.sparse import hstack  # type: ignore[import-untyped]
            return hstack([*blocks, x], format=x.format)
        blocks = [*blocks, x]
    return np.hstack(blocks)


class _Stacking(_EnsembleMembers):
    _params: tuple[str, ...] = ("estimators", "final_estimator", "cv", "n_jobs", "passthrough", "verbose")
    stack_method = "predict"

    def __init__(self, estimators, final_estimator=None, *, cv=None, n_jobs=None,
                 passthrough=False, verbose=0):
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.cv = cv
        self.n_jobs = n_jobs
        self.passthrough = passthrough
        self.verbose = verbose

    def _fit_stack(self, X, y, groups, sample_weight):
        from .model_selection import _cv_splits, _fold_indices
        active = self._validate_members()
        if not isinstance(self.passthrough, (bool, np.bool_)):
            raise ValueError("passthrough must be boolean")
        if not isinstance(self.verbose, (int, np.integer)) or self.verbose < 0:
            raise ValueError("verbose must be a nonnegative integer")
        x = X if hasattr(X, "tocsr") else _array(X)
        n = x.shape[0] if x.ndim == 2 else 0
        if not n or not y.ndim or len(y) != n:
            raise ValueError("Expected a feature matrix with one target per row")
        weight = _weight_vector(sample_weight, n)
        if weight is not None and weight.shape != (n,):
            raise ValueError("Expected one sample weight per row")
        params = {} if weight is None else {"sample_weight": weight}
        classifier = isinstance(self, _Classifier)
        if self.final_estimator is None:
            from .linear_model import LogisticRegression, RidgeCV
            final = LogisticRegression() if classifier else RidgeCV()
        else:
            final = _fresh_estimator(self.final_estimator)
            if _estimator_type_of(final) not in (None, self._estimator_type):
                raise ValueError(f"Expected a {self._estimator_type} as final_estimator")

        prefit = isinstance(self.cv, str) and self.cv == "prefit"
        if prefit:
            if groups is not None:
                raise ValueError("groups requires a cv splitter")
        else:
            splits = _cv_splits(self.cv, x, y, classifier=classifier, groups=groups)
            splits = _stack_partition(splits, n)
            rows = _csr_rows(x) if hasattr(x, "tocsr") else x

        classes = None
        if classifier:
            classes, codes = self._labels(y)
            y = codes.view(np.intp)

        def fit_member(name, est):
            if prefit:
                if not _wrapped_is_fitted(est):
                    raise _not_fitted()
                method = _stack_method(name, est, self.stack_method)
                return est, method, _stack_predictions(est, x, method, classes)
            fitted = _fresh_estimator(est).fit(x, y, **params)
            method = _stack_method(name, fitted, self.stack_method)
            cols = None
            for train, test in splits:
                # One member may use a Gram matrix while another treats the
                # same columns as ordinary features. Targets always follow rows.
                fit_idx, predict_idx = _fold_indices(est, rows, train, test)
                fold_params = {} if weight is None else {"sample_weight": weight[train]}
                m = _fresh_estimator(est).fit(rows[fit_idx], y[train], **fold_params)
                pred = _stack_predictions(m, rows[predict_idx], method, classes, fold=True)
                if cols is None:
                    cols = np.empty((n, pred.shape[1]), dtype=np.float64)
                elif cols.shape[1] != pred.shape[1]:
                    raise ValueError(f"Inconsistent prediction width for {name!r} across folds")
                cols[test] = pred
            return fitted, method, cols

        results = self._map_members(active, fit_member, "Stacking")
        fitted, methods, blocks = zip(*results)
        final.fit(_stack_columns(blocks, x, self.passthrough), y, **params)
        # Publish the complete schema only after every fit has succeeded.
        self._store_members(active, fitted)
        self.stack_method_, self.final_estimator_ = list(methods), final
        self._n_feature_outs = [block.shape[1] for block in blocks]
        self._passthrough = self.passthrough
        if classes is not None:
            self.classes_ = classes
        self.n_features_in_ = x.shape[1]
        return self

    def fit_transform(self, X, y, *, groups=None, sample_weight=None):
        return self.fit(X, y, groups=groups, sample_weight=sample_weight).transform(X)

    def transform(self, X):
        members = self._members()
        x = X if hasattr(X, "tocsr") else _array(X)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("Input width does not match the fitted stack")
        classes = getattr(self, "classes_", None)
        blocks = [_stack_predictions(m, x, method, classes) for m, method in zip(members, self.stack_method_)]
        if [b.shape[1] for b in blocks] != self._n_feature_outs:
            raise ValueError("Prediction widths do not match the fitted stack")
        return _stack_columns(blocks, x, self._passthrough)

    def get_feature_names_out(self, input_features=None):
        self._members()
        if self._passthrough or input_features is not None:
            inputs = self._member_inputs(input_features)
        names = []
        active = (name for name, est in self.named_estimators_.items() if est != "drop")
        for name, width in zip(active, self._n_feature_outs):
            prefix = f"{type(self).__name__.lower()}_{name}"
            if width == 1:
                names.append(prefix)
            else:
                names.extend(f"{prefix}{j}" for j in range(width))
        if self._passthrough:
            names.extend(inputs)
        return np.asarray(names, dtype=object)


class StackingRegressor(_Stacking, _Regressor):
    """Train a regressor on held-out member predictions and optional input columns."""
    def fit(self, X, y, *, groups=None, sample_weight=None):
        return self._fit_stack(X, _array(y), groups, sample_weight)

    def predict(self, X):
        features = self.transform(X)
        return self.final_estimator_.predict(features)


class StackingClassifier(_Stacking, _Classifier):
    """Stack probabilities, decision scores or predictions in declaration order."""
    _params = _Stacking._params + ("stack_method",)

    def __init__(self, estimators, final_estimator=None, *, cv=None, stack_method="auto",
                 n_jobs=None, passthrough=False, verbose=0):
        super().__init__(estimators, final_estimator, cv=cv, n_jobs=n_jobs,
                         passthrough=passthrough, verbose=verbose)
        self.stack_method = stack_method

    def fit(self, X, y, *, groups=None, sample_weight=None):
        return self._fit_stack(X, _label_array(y), groups, sample_weight)

    def predict(self, X):
        features = self.transform(X)
        return self.classes_[self.final_estimator_.predict(features)]

    def _response(self, method):
        final = getattr(self, "final_estimator_", self.final_estimator)
        if final is not None and not hasattr(final, method):
            raise AttributeError(f"The final estimator has no {method}")

        @self._response_name(method)
        def response(X):
            features = self.transform(X)
            return getattr(self.final_estimator_, method)(features)
        return response

    predict_proba = property(lambda self: self._response("predict_proba"))
    decision_function = property(lambda self: self._response("decision_function"))


class IsolationForest(_Estimator):
    """Random partitions of dense or sparse observations.

    ``bootstrap=True`` preserves the historical Rust draws with replacement.
    Choose ``bootstrap=False`` to sample rows without replacement. Stored
    NaNs take a fitted route; unstored entries count as observed zeros.
    A fractional ``max_samples`` selects ``int(max_samples * n_samples)``
    rows per tree and must select at least one row.

    ``max_features`` selects distinct columns once per tree. Pass a count
    or a fraction in (0, 1], rounded down to at least one column.
    """
    _estimator_type = "outlier_detector"
    _allow_nan = True
    _sparse_input = True
    _params = ("n_estimators", "max_samples", "contamination", "random_state", "bootstrap", "max_features")
    # Older pickles have no instance attributes for these parameters.
    bootstrap: bool = True
    max_features: int | float = 1.0

    def __init__(self, *, n_estimators=100, max_samples="auto", contamination="auto",
                 random_state=None, bootstrap=True, max_features=1.0):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state
        self.bootstrap = bootstrap
        self.max_features = max_features

    def _input(self, X, width=None):
        return _features(self._checked_matrix(X, width), allow_nan=True)

    def fit(self, X, y=None):
        if not isinstance(self.bootstrap, (bool, np.bool_)):
            raise ValueError("bootstrap must be a boolean")
        x = self._input(X)
        if isinstance(self.max_samples, float):
            if not 0 < self.max_samples <= 1:
                raise ValueError("Fractional max_samples must be in (0, 1]")
            ms = _integer(int(self.max_samples * x.shape[0]), "max_samples", 1)
        elif self.max_samples == "auto":
            ms = None
        else:
            ms = min(_integer(self.max_samples, "max_samples", 1), x.shape[0])
        if isinstance(self.max_features, (float, np.floating)):
            if not 0 < self.max_features <= 1:
                raise ValueError("Fractional max_features must be in (0, 1]")
            count = max(1, int(self.max_features * x.shape[1]))
        else:
            count = _integer(self.max_features, "max_features", 1)
            if count > x.shape[1]:
                raise ValueError("max_features must be <= n_features")
        cont = None if self.contamination == "auto" else float(self.contamination)
        model = _native.Isolation(
            x, _integer(self.n_estimators, "n_estimators", 1), ms, cont,
            _seed(self.random_state), bool(self.bootstrap), count,
        )
        self.offset_ = model.offset
        self.max_samples_ = model.max_samples
        return self._store(model, x)

    @property
    def estimators_features_(self):
        """Column indices available to each fitted tree, in draw order."""
        model = self._fitted()
        subsets = model.subsets()
        if subsets is None:
            return [np.arange(self.n_features_in_) for _ in range(model.n_estimators)]
        return [ids.view(np.intp) for ids in subsets]

    def fit_predict(self, X, y=None):
        return self.fit(X, y).predict(X)

    def predict(self, X):
        return self._fitted().predict(self._input(X, self.n_features_in_))

    def decision_function(self, X):
        return self._fitted().decision_function(self._input(X, self.n_features_in_))

    def score_samples(self, X):
        return self._fitted().score_samples(self._input(X, self.n_features_in_))


_Embedding = TypeVar("_Embedding", bound="RandomTreesEmbedding")


class RandomTreesEmbedding(_Estimator):
    """One indicator per reached leaf. Set sparse_output=False before fitting
    for dense output. The fitted indicator width is ``n_features_out_``.

    Dense NaNs follow the right branch. Sparse inputs must be finite;
    absent entries are zeros. Training and query layouts may differ.
    As an unsupervised transformer, it ignores both vector and matrix targets.
    With finite nonnegative sample weights, only positive-weight rows
    determine cuts. Both child counts and shares of the total weight must
    reach their respective minima. Every row gets an indicator per tree.
    """
    _allow_nan = True
    _sparse_input = True
    _target_multi_output = True
    _params = ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf",
               "min_weight_fraction_leaf", "sparse_output", "random_state")
    # Pickles from earlier versions lack these two constructor attributes.
    min_samples_leaf: _CountOrFraction = 1
    min_weight_fraction_leaf: float = 0.
    n_outputs_: int
    n_features_out_: int
    sparse_output_: bool

    def __init__(self, n_estimators: _Count = 100, *, max_depth: _Count | None = 5,
                 min_samples_split: _CountOrFraction = 2, min_samples_leaf: _CountOrFraction = 1,
                 min_weight_fraction_leaf: float = 0.,
                 sparse_output: bool | np.bool_ = True, random_state: _Seed = None) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.sparse_output = sparse_output
        self.random_state = random_state

    def fit(self: _Embedding, X: _Rows, y: Any = None, sample_weight: ArrayLike | None = None) -> _Embedding:
        if not isinstance(self.sparse_output, (bool, np.bool_)):
            raise ValueError("sparse_output must be a boolean")
        x = _features(self._checked_matrix(X))
        depth = None if self.max_depth is None else _integer(self.max_depth, "max_depth", 1)
        limits = (_minimum(self.min_samples_split, "min_samples_split", 2, x.shape[0]),
                  _minimum(self.min_samples_leaf, "min_samples_leaf", 1, x.shape[0]),
                  _weight_fraction(self.min_weight_fraction_leaf))
        if sample_weight is not None:
            _check_real(np.asarray(sample_weight))
        weights = _weight_vector(sample_weight, x.shape[0])
        model = _native.TreeEmbedding(
            x, _integer(self.n_estimators, "n_estimators", 1), depth, limits, _seed(self.random_state), weights,
        )
        # The reference uses one random response per row, then encodes leaves.
        self.n_outputs_ = 1
        self.n_features_out_ = model.n_output_features
        self.sparse_output_ = bool(self.sparse_output)
        return self._store(model, x)

    def fit_transform(self, X: _Rows, y: Any = None, sample_weight: ArrayLike | None = None) -> _DenseOrCSR:
        return self.fit(X, y, sample_weight=sample_weight).transform(X)

    def apply(self, X: _Rows) -> NDArray[np.intp]:
        """Return each row's leaf node in each tree, counting split nodes too."""
        return self._fitted().apply(_features(self._checked_matrix(X, self.n_features_in_))).view(np.intp)

    def transform(self, X: _Rows) -> _DenseOrCSR:
        model = self._fitted()
        x = _features(self._checked_matrix(X, self.n_features_in_))
        return _unpack(model.transform(x, self.sparse_output_))

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        model = self._fitted()
        if input_features is not None:
            _input_names(self.n_features_in_, input_features)
        return np.asarray([f"randomtreesembedding_{tree}_{node}" for tree, node in model.columns()],
                          dtype=object)


_AdaT = TypeVar("_AdaT", bound="_AdaBoost")


class _AdaBoost(_Estimator):
    _sparse_input = True
    n_estimators: _Count
    learning_rate: float
    random_state: _Seed
    estimator_weights_: NDArray[np.float64]
    estimator_errors_: NDArray[np.float64]

    def fit(self: _AdaT, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _AdaT:
        """Start with finite nonnegative weights. Rows with zero weight stay excluded."""
        data = self._checked_matrix(X)
        count = _integer(self.n_estimators, "n_estimators", 1)
        if sample_weight is not None and np.iscomplexobj(sample_weight):
            raise ValueError("Expected real sample weights")
        w = _weight_vector(sample_weight, data.shape[0])
        settings = (count, float(self.learning_rate), _seed(self.random_state))
        if isinstance(self, AdaBoostClassifier):
            classes, codes = self._labels(y)
            if self.algorithm in ("SAMME.R", "samme.r"):
                _require_full("SAMME.R")
                if hasattr(data, "tocsr") or sample_weight is not None:
                    raise ValueError("SAMME.R requires dense rows without sample weights")
                model = _native.FerroAdaBoostClassifier(_array(data), codes, *settings)
                self.__dict__.pop("estimator_weights_", None)
                self.__dict__.pop("estimator_errors_", None)
                self.classes_, self.n_classes_ = classes, len(classes)
                return self._store(model, data)
            if self.algorithm not in ("SAMME", "samme"):
                raise ValueError("Expected 'SAMME' or 'SAMME.R'")
            model = _native.Ada.classifier(_features(data), codes, settings, w)
        else:
            assert isinstance(self, AdaBoostRegressor)
            target = _real_array(y)
            if target.ndim != 1:
                raise ValueError("Expected a single target per row")
            model = _native.Ada.regressor(_features(data), target, settings, self.loss, w)
        weights, errors = model.stats()
        padded_weights = np.zeros(count)
        padded_errors = np.ones(count)
        # A rejected first R2 tree still predicts. The reference leaves
        # its diagnostic slot at the unused values (0, 1).
        if weights[0] != 0.:
            padded_weights[:len(weights)] = weights
            padded_errors[:len(errors)] = errors
        if isinstance(self, AdaBoostClassifier):
            self.classes_, self.n_classes_ = classes, len(classes)
        self.estimator_weights_ = padded_weights
        self.estimator_errors_ = padded_errors
        return self._store(model, data)

    def _query(self, X: _Rows) -> Any:
        rows = self._checked_matrix(X, self.n_features_in_)
        if isinstance(self._model, _native.Ada):
            return _features(rows)
        if hasattr(rows, "tocsr"):
            raise ValueError("SAMME.R requires dense rows")
        return _array(rows)


class AdaBoostClassifier(_Classifier, _AdaBoost):
    """Discrete SAMME over weighted CART stumps, with dense SAMME.R available in full builds."""
    _params = ("n_estimators", "learning_rate", "algorithm", "random_state")
    classes_: NDArray[Any]
    n_classes_: int

    def __init__(self, *, n_estimators: _Count = 50, learning_rate: float = 1.,
                 algorithm: str = "SAMME", random_state: _Seed = None) -> None:
        self.n_estimators, self.learning_rate = n_estimators, learning_rate
        self.algorithm, self.random_state = algorithm, random_state

    if TYPE_CHECKING:
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = self.algorithm in ("SAMME", "samme")
        return tags

    def predict(self, X: _Rows) -> NDArray[Any]:
        codes = self._fitted().predict(self._query(X))
        return self.classes_[codes]

    def predict_proba(self, X: _Rows) -> NDArray[np.float64]:
        model = self._fitted()
        x = self._query(X)
        return model.scores(x, True) if isinstance(model, _native.Ada) else model.predict_proba(x)

    def predict_log_proba(self, X: _Rows) -> NDArray[np.float64]:
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))

    @_Classifier._response_name("decision_function")
    def _decision_function(self, X: _Rows) -> NDArray[np.float64]:
        scores = self._fitted().scores(self._query(X), False)
        return scores[:, 0] if self.n_classes_ == 2 else scores

    @property
    def decision_function(self) -> Callable[[_Rows], NDArray[np.float64]]:
        model = getattr(self, "_model", None)
        if (self.algorithm in ("SAMME.R", "samme.r") if model is None
                else not isinstance(model, _native.Ada)):
            raise AttributeError("SAMME.R has no decision_function")
        return self._decision_function


class AdaBoostRegressor(_Regressor, _AdaBoost):
    """AdaBoost.R2 over resampled CART trees with weighted median prediction."""
    loss: str
    _params = ("n_estimators", "learning_rate", "loss", "random_state")

    def __init__(self, *, n_estimators: _Count = 50, learning_rate: float = 1.,
                 loss: str = "linear", random_state: _Seed = None) -> None:
        self.n_estimators, self.learning_rate = n_estimators, learning_rate
        self.loss, self.random_state = loss, random_state

    if TYPE_CHECKING:
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().predict(self._query(X))


_BagT = TypeVar("_BagT", bound="_Bagging")


class _Bagging(_Estimator):
    _sparse_input = True
    _allow_nan = True
    _params = ("n_estimators", "max_samples", "max_features", "bootstrap", "bootstrap_features",
               "oob_score", "random_state")
    oob_score: bool | np.bool_ = False  # Older pickles lack the constructor field.
    oob_score_: float
    oob_counts_: NDArray[np.uintp]

    def __init__(self, n_estimators: _Count = 10, *, max_samples: _CountOrFraction | None = None,
                 max_features: _CountOrFraction = 1.0, bootstrap: bool | np.bool_ = True,
                 bootstrap_features: bool | np.bool_ = False, oob_score: bool | np.bool_ = False,
                 random_state: _Seed = None) -> None:
        self.n_estimators, self.max_samples, self.max_features = n_estimators, max_samples, max_features
        self.bootstrap, self.bootstrap_features, self.random_state = bootstrap, bootstrap_features, random_state
        self.oob_score = oob_score

    @staticmethod
    def _column_count(value: _CountOrFraction, size: int) -> int:
        if isinstance(value, (float, np.floating)):
            if not 0 < value <= 1:
                raise ValueError("Fractional max_features must be in (0, 1]")
            return max(1, int(value * size))
        return _integer(value, "max_features", 1)

    def fit(self: _BagT, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> _BagT:
        """Use sample weights as draw probabilities; train on the resulting row counts."""
        for name in ("bootstrap", "bootstrap_features", "oob_score"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be a boolean")
        x = _features(self._checked_matrix(X))
        n, p = x.shape
        cols = self._column_count(self.max_features, p)
        if cols > p:
            raise ValueError("max_features exceeds width")
        rows, fraction = None, None
        if isinstance(self.max_samples, (float, np.floating)):
            fraction = float(self.max_samples)
        elif self.max_samples is not None:
            rows = _integer(self.max_samples, "max_samples", 1)
        if sample_weight is not None and np.iscomplexobj(sample_weight):
            raise ValueError("Expected real sample weights")
        w = _weight_vector(sample_weight, n, preserve_unit=True)
        settings = (_integer(self.n_estimators, "n_estimators", 1), rows, cols,
                    bool(self.bootstrap), bool(self.bootstrap_features), _seed(self.random_state), fraction)
        if isinstance(self, BaggingClassifier):
            classes, codes = self._labels(y)
            model, draws = _native.Bagging.classifier(x, codes, settings, w, bool(self.oob_score))
        else:
            target = _real_array(y)
            if target.ndim != 1:
                raise ValueError("Expected a single target per row")
            model, draws = _native.Bagging.regressor(x, target, settings, w, bool(self.oob_score))
        if fraction is not None and draws < max(10, n ** (1 / 3)):
            warnings.warn(f"Using max_samples={fraction} results in a low number "
                          f"({draws}) of bootstrap samples. Consider an integer max_samples.",
                          UserWarning, stacklevel=2)
        held = model.oob()
        if held is not None and not held[1].all():
            warnings.warn("Some inputs do not have OOB scores. Increase n_estimators.",
                          UserWarning, stacklevel=2)
        for name in ("oob_score_", "oob_counts_", "oob_decision_function_", "oob_prediction_"):
            self.__dict__.pop(name, None)
        if held is not None:
            self.oob_score_, self.oob_counts_, values = held
            if isinstance(self, BaggingClassifier):
                values[self.oob_counts_ == 0] = np.nan
                self.oob_decision_function_ = values
            else:
                self.oob_prediction_ = values[:, 0]
        if isinstance(self, BaggingClassifier):
            self.classes_, self.n_classes_ = classes, len(classes)
        return self._store(model, x)

    @property
    def estimators_features_(self) -> list[NDArray[np.intp]]:
        """Original column IDs for each tree in draw order, including duplicates."""
        return [np.arange(self.n_features_in_, dtype=np.intp) if ids is None else ids.view(np.intp)
                for ids in self._fitted().subsets()]

    def _query(self, X: _Rows) -> Any:
        return _features(self._checked_matrix(X, self.n_features_in_))


class BaggingClassifier(_Classifier, _Bagging):
    """Average CART leaf probabilities on dense or finite sparse rows.

    With oob_score=True, oob_counts_ counts trees that omitted each row.
    Rows with no votes have NaN probabilities and select the first class for scoring.
    """
    classes_: NDArray[Any]
    n_classes_: int
    oob_decision_function_: NDArray[np.float64]

    if TYPE_CHECKING:
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...

    def predict(self, X: _Rows) -> NDArray[Any]:
        codes = self._fitted().predict(self._query(X))
        return self.classes_[codes]

    def predict_proba(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().predict_proba(self._query(X))

    def predict_log_proba(self, X: _Rows) -> NDArray[np.float64]:
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))


class BaggingRegressor(_Regressor, _Bagging):
    """Average bagged least-squares CART predictions on dense or finite sparse rows.

    With oob_score=True, a zero in oob_counts_ means the row uses zero
    as its prediction in the out-of-bag R².
    """
    oob_prediction_: NDArray[np.float64]

    if TYPE_CHECKING:
        def score(self, X: _Rows, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float: ...

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        return self._fitted().predict(self._query(X))
