"""Parallel forests with deterministic prediction order and optional out-of-bag scores."""
import warnings
import numpy as np

from . import _native
from ._base import (_array, _class_feature, _class_indices, _class_positions, _class_probabilities,
                    _Classifier, _Estimator, _estimator_type_of, _features, _fresh_estimator,
                    _input_names, _integer, _label_array, _not_fitted, _Regressor, _require_full,
                    _seed, _Transformer, _unpack, _weight_vector, _wrapped_is_fitted)
from ._histogram import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from ._members import _EnsembleMembers, _is_drop, _original_labels
from ._voting import VotingClassifier, VotingRegressor
from .tree import _class_weights, _minimum, _TreeClassification, _TreeRegression, _TreeSettings


class _Forest(_TreeSettings):
    _allow_nan = True
    _factory = _native.Grove
    _params = ("n_estimators", "bootstrap", "oob_score", "max_samples") + tuple(
        p for p in _TreeSettings._params if p != "splitter"
    )

    def __init__(self, n_estimators=100, *, criterion="squared_error", max_depth=None,
                 min_samples_split=2, min_samples_leaf=1, max_features=1.0, min_impurity_decrease=0.0,
                 bootstrap=True, oob_score=False, random_state=None, max_samples=None):
        super().__init__(criterion=criterion, splitter=self._splitter, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         max_features=max_features, random_state=random_state,
                         min_impurity_decrease=min_impurity_decrease)
        self.n_estimators = n_estimators
        self.bootstrap = self._splitter == "best" if bootstrap is None else bootstrap
        self.oob_score = oob_score
        self.max_samples = max_samples

    def _settings(self, x, weights):
        base = super()._settings(x, weights)
        draws = self.max_samples
        if isinstance(draws, (float, np.floating)) and 0 < draws <= 1:
            mass = len(x) if weights is None else weights.sum()
            if not np.isfinite(mass):
                raise ValueError("Expected finite total sample weight")
            draws = max(1, int(draws * mass))
        elif draws is not None:
            draws = _integer(draws, "max_samples", 1)
        return (base, _integer(self.n_estimators, "n_estimators", 1), self.bootstrap, draws, self.oob_score)

    def _finish(self, model, x, settings):
        oob = model.oob()
        if oob is not None and not oob[1].all():
            warnings.warn("Some rows have no out-of-bag predictions; increase n_estimators",
                          RuntimeWarning, stacklevel=3)
        for name in ("oob_score_", "oob_counts_", "oob_decision_function_", "oob_prediction_"):
            self.__dict__.pop(name, None)
        if oob is not None:
            self.oob_score_, self.oob_counts_, values = oob
            if isinstance(self, _TreeClassification):
                self.oob_decision_function_ = values
            else:
                self.oob_prediction_ = values[:, 0]
        self.feature_importances_ = np.asarray(model.importance())
        self.n_outputs_ = 1
        return self._store(model, x)


class RandomForestClassifier(_TreeClassification, _Forest):
    """Average class probabilities across bootstrapped CART trees.

    ``class_weight="balanced_subsample"`` balances each tree's own draw.
    ``"balanced"`` uses the weighted class frequencies before sampling.
    """
    _features = "sqrt"
    _params = _Forest._params + ("class_weight",)

    def __init__(self, n_estimators=100, *, criterion="gini", max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features="sqrt", min_impurity_decrease=0.0, bootstrap=True,
                 oob_score=False, random_state=None, class_weight=None, max_samples=None):
        super().__init__(n_estimators, criterion=criterion, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         max_features=max_features, min_impurity_decrease=min_impurity_decrease,
                         bootstrap=bootstrap, oob_score=oob_score, random_state=random_state,
                         max_samples=max_samples)
        self.class_weight = class_weight

    def _training_settings(self, x, classes, codes, sample_weight):
        # Resolve dictionaries against original labels here. The forest needs
        # the original row weights to balance either before or after sampling.
        balance = self.class_weight if isinstance(self.class_weight, str) else None
        factors = self.class_weight if balance is None else None
        w = _class_weights(classes, codes, factors, sample_weight)
        return (self._settings(x, w), balance), w


class RandomForestRegressor(_TreeRegression, _Forest):
    """Average squared-error regression trees fitted on bootstrap draws."""
    _features = 1.0


class ExtraTreesClassifier(RandomForestClassifier):
    """Average randomized classification trees, by default without bootstrapping."""
    _splitter = "random"

    def __init__(self, n_estimators=100, *, criterion="gini", max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features="sqrt", min_impurity_decrease=0.0, bootstrap=False,
                 oob_score=False, random_state=None, class_weight=None, max_samples=None):
        super().__init__(n_estimators, criterion=criterion, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         max_features=max_features, min_impurity_decrease=min_impurity_decrease,
                         bootstrap=bootstrap, oob_score=oob_score, random_state=random_state,
                         class_weight=class_weight, max_samples=max_samples)


class ExtraTreesRegressor(RandomForestRegressor):
    """Average randomized regression trees, by default without bootstrapping."""
    _splitter = "random"

    def __init__(self, n_estimators=100, *, criterion="squared_error", max_depth=None,
                 min_samples_split=2, min_samples_leaf=1, max_features=1.0, min_impurity_decrease=0.0,
                 bootstrap=False, oob_score=False, random_state=None, max_samples=None):
        super().__init__(n_estimators, criterion=criterion, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         max_features=max_features, min_impurity_decrease=min_impurity_decrease,
                         bootstrap=bootstrap, oob_score=oob_score, random_state=random_state,
                         max_samples=max_samples)


class _Boosting(_TreeSettings):
    _criterion = "squared_error"
    _params = ("loss", "learning_rate", "n_estimators", "subsample", "init") + tuple(
        p for p in _TreeSettings._params if p not in ("splitter", "criterion")
    )

    def __init__(self, *, loss="squared_error", learning_rate=.1, n_estimators=100, subsample=1.,
                 min_samples_split=2, min_samples_leaf=1, max_depth=3, min_impurity_decrease=0.0,
                 init=None, random_state=None, max_features=None):
        super().__init__(max_depth=max_depth, min_samples_split=min_samples_split,
                         min_samples_leaf=min_samples_leaf, min_impurity_decrease=min_impurity_decrease,
                         random_state=random_state, max_features=max_features)
        self.loss = self._loss if loss is None else loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.init = init

    def fit(self, X, y, sample_weight=None):
        if self.loss != self._loss or self.init not in (None, "zero"):
            raise ValueError(f"Expected loss='{self._loss}' and init=None or 'zero'")
        x = _array(X)
        w = None if sample_weight is None else _array(sample_weight)
        base = self._settings(x, w)
        settings = (base, _integer(self.n_estimators, "n_estimators", 1), self.learning_rate,
                    self.subsample, self.init == "zero")
        if isinstance(self, _Classifier):
            classes, codes = self._labels(y)
            model = _native.Boost.classifier(x, codes, settings, w)
            self.classes_, self.n_classes_ = classes, len(classes)
        else:
            model = _native.Boost.regressor(x, _array(y), settings, w)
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
    """Fit shallow regression trees to successive residuals."""
    _loss = "squared_error"

    def predict(self, X):
        return self._fitted().raw(_array(X))[:, 0]

    def staged_predict(self, X):
        for raw in self._fitted().stages(_array(X), False):
            yield raw[:, 0]


class GradientBoostingClassifier(_Classifier, _Boosting):
    """Learn binary or multiclass log odds with Newton updates in each leaf."""
    _loss = "log_loss"

    def __init__(self, *, loss="log_loss", learning_rate=.1, n_estimators=100, subsample=1.,
                 min_samples_split=2, min_samples_leaf=1, max_depth=3, min_impurity_decrease=0.0,
                 init=None, random_state=None, max_features=None):
        super().__init__(loss=loss, learning_rate=learning_rate, n_estimators=n_estimators,
                         subsample=subsample, min_samples_split=min_samples_split,
                         min_samples_leaf=min_samples_leaf, max_depth=max_depth,
                         min_impurity_decrease=min_impurity_decrease, init=init,
                         random_state=random_state, max_features=max_features)

    def apply(self, X):
        leaves = super().apply(X)
        return leaves.reshape(len(leaves), self.n_estimators_, self.n_trees_per_iteration_)

    def decision_function(self, X):
        scores = self._fitted().raw(_array(X))
        return scores[:, 0] if self.n_classes_ == 2 else scores

    def predict(self, X):
        scores = self._fitted().raw(_array(X))
        return self._decode(scores, self.classes_)

    @staticmethod
    def _decode(scores, classes):
        codes = (scores[:, 0] >= 0).astype(np.intp) if len(classes) == 2 else scores.argmax(1)
        return classes[codes]

    def predict_proba(self, X):
        return self._fitted().probabilities(_array(X), False)

    def predict_log_proba(self, X):
        return self._fitted().probabilities(_array(X), True)

    def staged_decision_function(self, X):
        return self._fitted().stages(_array(X), False)

    def staged_predict_proba(self, X):
        return self._fitted().stages(_array(X), True)

    def staged_predict(self, X):
        stages = self.staged_decision_function(X)
        classes = self.classes_
        for scores in stages:
            yield self._decode(scores, classes)


def _stack_partition(splits, n):
    """The final estimator needs exactly one held-out prediction per row."""
    if isinstance(splits, _native.PlainFolds):
        return splits  # Already a partition; each member can replay the compact plan.
    # _cv_splits has already checked the row bounds and mask lengths.
    owner = np.full(n, -1, dtype=np.intp)
    count = 0
    checked = []
    for fold, (train, test) in enumerate(splits):
        rows = np.flatnonzero(test) if test.dtype == bool else test
        owner[rows] = fold
        if np.any(owner[train] == fold):
            raise ValueError("Stacking needs disjoint training and validation rows in each fold")
        count += len(rows)
        checked.append((train, rows))
    # Full coverage with exactly n writes excludes repeats, even within a fold.
    if not checked or count != n or np.any(owner < 0):
        raise ValueError("Stacking requires validation folds to form a partition")
    return checked


def _stack_method(name, model, requested):
    methods = ("predict_proba", "decision_function", "predict")
    for method in methods:
        if requested in ("auto", method) and callable(getattr(model, method, None)):
            return method
    raise ValueError(f"Estimator {name!r} does not support stack_method={requested!r}")


def _stack_decision(model, x, classes, train_y=None):
    """Orient a binary margin or place per-class margins in vocabulary order."""
    labels = _label_array(model.classes_)
    positions = _class_positions(labels, classes, allow_missing=train_y is not None)
    pred = np.asarray(model.decision_function(x))
    if pred.ndim not in (1, 2) or len(pred) != x.shape[0]:
        raise ValueError("Expected one decision per row")
    if positions is None:
        return pred
    if len(classes) == 2 and labels.size == 2 and (pred.ndim == 1 or pred.shape[1] == 1):
        return -pred.astype(float, copy=False)
    if pred.ndim != 2 or pred.shape[1] != labels.size:
        raise ValueError("Cannot align decision scores without one column per fitted class")
    if labels.size < len(classes):
        _class_positions(labels, np.unique(train_y))
        warnings.warn("Training fold is missing classes; padding its prediction columns.",
                      RuntimeWarning, stacklevel=3)
    aligned = np.full((len(pred), len(classes)), np.finfo(np.float64).min)
    aligned[:, positions] = pred
    return aligned


def _stack_predictions(model, x, method, classes, train_y=None, *, prefit=False):
    """Use the same column layout for held-out predictions and inference."""
    if method == "predict_proba":
        pred = _class_probabilities(model, x, classes, train_y)
        # Align first: the sole training label could be either binary class.
        return pred[:, 1:] if len(classes) == 2 else pred
    if method == "decision_function":
        pred = _stack_decision(model, x, classes, train_y)
    else:
        values = model.predict(x)
        pred = _label_array(values) if classes is not None else np.asarray(values)
        if pred.ndim not in (1, 2) or len(pred) != x.shape[0]:
            raise ValueError("Expected one prediction per row")
        if classes is not None:
            if pred.shape == (x.shape[0], 1):
                pred = pred[:, 0]
            # In a CV stack all members supply code features, including a
            # frozen member that reports original labels. Explicit prefit
            # stacking preserves the original numeric scale when lossless.
            codes = _Classifier._known_labels(pred, classes)
            pred = _class_feature(classes, codes) if prefit else codes.view(np.intp)
    return pred[:, None] if pred.ndim == 1 else pred


def _positional_stack_predictions(model, x, method, classes):
    """Replay the feature layout learned before stacks saved member vocabularies."""
    pred = np.asarray(getattr(model, method)(x))
    if pred.ndim not in (1, 2) or len(pred) != x.shape[0]:
        raise ValueError("Expected one prediction per row")
    if method == "predict":
        if classes is not None and pred.dtype.kind not in "biuf":
            pred = _Classifier._known_labels(pred, classes)
    elif method == "predict_proba":
        if pred.shape != (x.shape[0], len(classes)):
            raise ValueError("Expected one probability column per class")
        if len(classes) == 2:
            return pred[:, 1:]
    return pred[:, None] if pred.ndim == 1 else pred


def _stack_query(model, x, method, classes, *, prefit):
    # Fold results are written straight to cols[test]. Full batches must
    # survive other members that return views of the same scratch array.
    return _stack_predictions(model, x, method, classes, prefit=prefit).copy()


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

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "estimators_" not in state:
            return
        if "classes_" in state and "_original_final" not in state:
            self._original_final = False
        if "_member_classes" in state and "_prefit" not in state:
            # Shared-vocabulary stacks used the stored keys as numeric
            # features. In CV those keys were already codes; in prefit
            # stacks they could be the original labels. Ignore today's cv.
            self._member_classes = (state["_member_classes"],) * len(self.estimators_)
            self._prefit = True

    def _fit_stack(self, X, y, groups, sample_weight):
        from .model_selection import _cv_splits, _fold_indices
        named, active = self._validate_members()
        # Member and final fit callbacks must see one feature schema.
        requested, passthrough = self.stack_method, self.passthrough
        if not isinstance(passthrough, (bool, np.bool_)):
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
            rows = x.tocsr() if hasattr(x, "tocsr") else x

        classes = encoded = None
        if classifier:
            classes, codes = self._labels(y)
            y = codes.view(np.intp)
            encoded = np.arange(len(classes))

        def fit_member(name, est):
            if prefit:
                if not _wrapped_is_fitted(est):
                    raise _not_fitted()
                method = _stack_method(name, est, requested)
                return est, method, _stack_query(est, x, method, classes, prefit=True), classes
            fitted = _fresh_estimator(est).fit(x, y, **params)
            method = _stack_method(name, fitted, requested)
            keys = classes if _original_labels(fitted, classes) else encoded
            cols = None
            for train, test in splits:
                # One member may use a Gram matrix while another treats the
                # same columns as ordinary features. Targets always follow rows.
                fit_idx, predict_idx = _fold_indices(est, rows, train, test)
                fold_params = {} if weight is None else {"sample_weight": weight[train]}
                train_y = y[train]
                m = _fresh_estimator(est).fit(rows[fit_idx], train_y, **fold_params)
                pred = _stack_predictions(m, rows[predict_idx], method, keys, train_y)
                if cols is None:
                    cols = np.empty((n, pred.shape[1]), dtype=np.float64)
                elif cols.shape[1] != pred.shape[1]:
                    raise ValueError(f"Inconsistent prediction width for {name!r} across folds")
                cols[test] = pred
            return fitted, method, cols, keys

        results = self._map_members(active, fit_member, "Stacking")
        fitted, methods, blocks, member_classes = zip(*results)
        final.fit(_stack_columns(blocks, x, passthrough), y, **params)
        original = _original_labels(final, classes)
        # Publish the complete schema only after every fit has succeeded.
        self._store_members(named, active, fitted)
        self.stack_method_, self.final_estimator_ = list(methods), final
        self._n_feature_outs = [block.shape[1] for block in blocks]
        self._passthrough = passthrough
        self._member_classes = member_classes
        self._prefit = prefit
        if classes is not None:
            self.classes_ = classes
            self._original_final = original
        self.n_features_in_ = x.shape[1]
        return self

    def fit_transform(self, X, y, *, groups=None, sample_weight=None):
        return self.fit(X, y, groups=groups, sample_weight=sample_weight).transform(X)

    def transform(self, X):
        members = self._members()
        x = X if hasattr(X, "tocsr") else _array(X)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("Input width does not match the fitted stack")
        if hasattr(self, "_member_classes"):
            batches = zip(members, self.stack_method_, self._member_classes, strict=True)
            blocks = [_stack_query(m, x, method, keys, prefit=self._prefit) for m, method, keys in batches]
        else:
            # Realigning an older stack would silently permute the inputs
            # to its fitted final estimator. Its current cv may have changed.
            classes = getattr(self, "classes_", None)
            blocks = [_positional_stack_predictions(m, x, method, classes).copy()
                      for m, method in zip(members, self.stack_method_, strict=True)]
        if [b.shape[1] for b in blocks] != self._n_feature_outs:
            raise ValueError("Prediction widths do not match the fitted stack")
        return _stack_columns(blocks, x, self._passthrough)

    def get_feature_names_out(self, input_features=None):
        self._members()
        if self._passthrough or input_features is not None:
            inputs = self._member_inputs(input_features)
        names = []
        active = (name for name, est in self.named_estimators_.items() if not _is_drop(est))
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
        values = _label_array(self.final_estimator_.predict(features))
        if values.shape != (features.shape[0],):
            raise ValueError("Expected one class index or label per row from the final estimator")
        codes = (self._known_labels(values, self.classes_) if self._original_final
                 else _class_indices(values, len(self.classes_)))
        return self.classes_[codes]

    def _response(self, method):
        final = getattr(self, "final_estimator_", self.final_estimator)
        if final is not None and not hasattr(final, method):
            raise AttributeError(f"The final estimator has no {method}")

        @self._response_name(method)
        def response(X):
            features = self.transform(X)
            keys = self.classes_ if self._original_final else np.arange(len(self.classes_))
            if method == "predict_proba":
                return _class_probabilities(self.final_estimator_, features, keys)
            return _stack_decision(self.final_estimator_, features, keys)
        return response

    predict_proba = property(lambda self: self._response("predict_proba"))
    decision_function = property(lambda self: self._response("decision_function"))


class IsolationForest(_Estimator):
    """Random partitions of dense or sparse observations.

    Rows are sampled with replacement. Stored NaNs take a fitted route;
    unstored entries count as observed zeros.
    """
    _estimator_type = "outlier_detector"
    _allow_nan = True
    _sparse_input = True
    _params = ("n_estimators", "max_samples", "contamination", "random_state")

    def __init__(self, *, n_estimators=100, max_samples="auto", contamination="auto", random_state=None):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state

    def _input(self, X, width=None):
        return _features(self._checked_matrix(X, width), allow_nan=True)

    def fit(self, X, y=None):
        x = self._input(X)
        ms = None if self.max_samples == "auto" else _integer(self.max_samples, "max_samples", 1)
        cont = None if self.contamination == "auto" else float(self.contamination)
        model = _native.Isolation(
            x, _integer(self.n_estimators, "n_estimators", 1), ms, cont, _seed(self.random_state)
        )
        self.offset_ = model.offset
        self.max_samples_ = model.max_samples
        return self._store(model, x)

    def fit_predict(self, X, y=None):
        return self.fit(X, y).predict(X)

    def predict(self, X):
        return self._fitted().predict(self._input(X, self.n_features_in_))

    def decision_function(self, X):
        return self._fitted().decision_function(self._input(X, self.n_features_in_))

    def score_samples(self, X):
        return self._fitted().score_samples(self._input(X, self.n_features_in_))


class RandomTreesEmbedding(_Transformer):
    """One indicator per reached leaf. Set sparse_output=False before fitting
    for dense output. The fitted indicator width is ``n_features_out_``.
    """
    _allow_nan = True
    _params = ("n_estimators", "max_depth", "min_samples_split", "sparse_output", "random_state")

    def __init__(self, n_estimators=100, *, max_depth=5, min_samples_split=2,
                 sparse_output=True, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.sparse_output = sparse_output
        self.random_state = random_state

    def fit(self, X, y=None):
        if not isinstance(self.sparse_output, (bool, np.bool_)):
            raise ValueError("sparse_output must be a boolean")
        x = _array(X)
        if x.ndim != 2 or not x.size:
            raise ValueError("Expected a nonempty dense matrix")
        depth = None if self.max_depth is None else _integer(self.max_depth, "max_depth", 1)
        model = _native.TreeEmbedding(
            x, _integer(self.n_estimators, "n_estimators", 1),
            depth, _minimum(self.min_samples_split, "min_samples_split", 2, len(x)),
            _seed(self.random_state),
        )
        # The reference uses one random response per row, then encodes leaves.
        self.n_outputs_ = 1
        self.n_features_out_ = model.n_output_features
        self.sparse_output_ = bool(self.sparse_output)
        return self._store(model, x)

    def apply(self, X):
        """Return each row's leaf node in each tree, counting split nodes too."""
        return self._fitted().apply(_array(X)).view(np.intp)

    def transform(self, X):
        return _unpack(self._fitted().transform(_array(X), self.sparse_output_))

    def get_feature_names_out(self, input_features=None):
        model = self._fitted()
        if input_features is not None:
            _input_names(self.n_features_in_, input_features)
        return np.asarray([f"randomtreesembedding_{tree}_{node}" for tree, node in model.columns()],
                          dtype=object)


class AdaBoostClassifier(_Classifier, _Estimator):
    """An AdaBoost classifier."""
    _params = ("n_estimators", "learning_rate", "algorithm", "random_state")

    def __init__(self, *, n_estimators=50, learning_rate=1.0, algorithm="SAMME", random_state=None):
        self.n_estimators, self.learning_rate, self.algorithm, self.random_state = n_estimators, learning_rate, algorithm, random_state

    def fit(self, X, y):
        _require_full("AdaBoostClassifier")
        x = _array(X)
        classes, codes = self._labels(y)
        model = _native.FerroAdaBoostClassifier(
            x, codes, _integer(self.n_estimators, "n_estimators", 1),
            float(self.learning_rate), self.algorithm, _seed(self.random_state),
        )
        self.classes_ = classes
        return self._store(model, x)

    def predict_proba(self, X):
        return self._fitted().predict_proba(_array(X))


class AdaBoostRegressor(_Regressor, _Estimator):
    """An AdaBoost regressor."""
    _params = ("n_estimators", "learning_rate", "loss", "random_state")

    def __init__(self, *, n_estimators=50, learning_rate=1.0, loss="linear", random_state=None):
        self.n_estimators, self.learning_rate, self.loss, self.random_state = n_estimators, learning_rate, loss, random_state

    def fit(self, X, y):
        _require_full("AdaBoostRegressor")
        x = _array(X)
        model = _native.FerroAdaBoostRegressor(
            x, _array(y), _integer(self.n_estimators, "n_estimators", 1),
            float(self.learning_rate), self.loss, _seed(self.random_state),
        )
        return self._store(model, x)


class BaggingClassifier(_Classifier, _Estimator):
    """A Bagging classifier."""
    _params = ("n_estimators", "max_samples", "max_features", "bootstrap", "bootstrap_features", "random_state")

    def __init__(self, *, n_estimators=10, max_samples=None, max_features=1.0,
                 bootstrap=True, bootstrap_features=False, random_state=None):
        self.n_estimators, self.max_samples, self.max_features = n_estimators, max_samples, max_features
        self.bootstrap, self.bootstrap_features, self.random_state = bootstrap, bootstrap_features, random_state

    def fit(self, X, y):
        _require_full("BaggingClassifier")
        x = _array(X)
        classes, codes = self._labels(y)
        model = _native.FerroBaggingClassifier(
            x, codes, _integer(self.n_estimators, "n_estimators", 1),
            1.0 if self.max_samples is None else float(self.max_samples), float(self.max_features),
            bool(self.bootstrap), bool(self.bootstrap_features), _seed(self.random_state),
        )
        self.classes_ = classes
        return self._store(model, x)


class BaggingRegressor(_Regressor, _Estimator):
    """A Bagging regressor."""
    _params = ("n_estimators", "max_samples", "max_features", "bootstrap", "bootstrap_features", "random_state")

    def __init__(self, *, n_estimators=10, max_samples=None, max_features=1.0,
                 bootstrap=True, bootstrap_features=False, random_state=None):
        self.n_estimators, self.max_samples, self.max_features = n_estimators, max_samples, max_features
        self.bootstrap, self.bootstrap_features, self.random_state = bootstrap, bootstrap_features, random_state

    def fit(self, X, y):
        _require_full("BaggingRegressor")
        x = _array(X)
        model = _native.FerroBaggingRegressor(
            x, _array(y), _integer(self.n_estimators, "n_estimators", 1),
            1.0 if self.max_samples is None else float(self.max_samples), float(self.max_features),
            bool(self.bootstrap), bool(self.bootstrap_features), _seed(self.random_state),
        )
        return self._store(model, x)
