"""Dense and sparse feature scoring and selection."""
import warnings
from numbers import Integral, Real

import numpy as np

from . import _native
from ._base import (_array, _estimator_type_of, _features, _fresh_estimator, _input_names, _integer,
                    _tags_of, _unpack, _Classifier, _Estimator, _Transformer)


def f_classif(X, y):
    return _native.class_scores(_features(X), _Classifier._labels(y)[1], False)


def chi2(X, y):
    return _native.class_scores(_features(X), _Classifier._labels(y)[1], True)


def f_regression(X, y):
    return _native.regression_scores(_features(X), _array(y), False)


def r_regression(X, y):
    return _native.regression_scores(_features(X), _array(y), True)


def _matrix(X):
    x = X.tocsr() if hasattr(X, "tocsr") else _array(X)
    if x.ndim != 2:
        raise ValueError("Expected a feature matrix")
    return x


class _Selector(_Transformer):
    def get_feature_names_out(self, input_features=None):
        """Return the names of the retained columns in transform order."""
        columns = self.get_support(indices=True)
        if input_features is None:
            # A wide sparse input can have very few retained columns.
            return np.asarray([f"x{i}" for i in columns], dtype=object)
        return _input_names(self.n_features_in_, input_features)[columns]


class VarianceThreshold(_Selector):
    """Ignore missing observations while counting implicit sparse zeros."""
    _sparse_input = True
    _allow_nan = True
    _params = ("threshold",)

    def __init__(self, threshold=0.0):
        self.threshold = threshold

    def _fit(self, x):
        model = _native.Variance(x, self.threshold)
        self.variances_ = model.variances()
        return self._store(model, x)

    def fit(self, X, y=None):
        return self._fit(_features(X, allow_nan=True))

    def fit_transform(self, X, y=None):
        x = _features(X, allow_nan=True)
        self._fit(x)
        return _unpack(self._model.transform(x, False))

    def get_support(self, indices=False):
        kept = self._fitted().indices().view(np.intp)
        if indices:
            return kept
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[kept] = True
        return mask

    def transform(self, X):
        return _unpack(self._fitted().transform(_features(X, allow_nan=True), False))

    def inverse_transform(self, X):
        """Restore the training width with zeros in discarded columns."""
        return _unpack(self._fitted().transform(_features(X, allow_nan=True), True))


class GenericUnivariateSelect(_Selector):
    """Rank or test columns once, then reuse the learned mask on held-out rows."""
    _sparse_input = True
    _requires_y = True
    _params = ("score_func", "mode", "param")
    _parameter = "param"

    def __init__(self, score_func=f_classif, *, mode="percentile", param=1e-5):
        self.score_func = score_func
        self.mode = mode
        self.param = param

    def fit(self, X, y=None):
        x = _matrix(X)
        result = self.score_func(x, y)
        # A flat list is still a score vector, even with exactly two features.
        paired_list = isinstance(result, list) and len(result) == 2 and not np.isscalar(result[0])
        if isinstance(result, tuple) or paired_list:
            scores, p = map(_array, result)
        elif self.mode in ("percentile", "k_best"):
            scores, p = _array(result), None
        else:
            raise ValueError("This rule requires p-values")
        if scores.shape != (x.shape[1],) or (p is not None and p.shape != scores.shape):
            raise ValueError("Expected one score and p-value per feature")
        param = getattr(self, self._parameter)
        if self.mode == "k_best":
            param = len(scores) if param == "all" else _integer(param, "k", 0)
        indices = _native.select_columns(self.mode, param, scores, np.ones_like(scores) if p is None else p)
        self.scores_, self.pvalues_ = scores, p
        return self._store(indices.view(np.intp), x)

    def get_support(self, indices=False):
        columns = self._fitted()
        if indices:
            return columns.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[columns] = True
        return mask

    def transform(self, X):
        columns = self._fitted()
        x = _matrix(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature count changed")
        return x[:, columns]

    def inverse_transform(self, X):
        columns = self._fitted()
        x = _matrix(X)
        if x.shape[1] != len(columns):
            raise ValueError("Expected one column per selected feature")
        shape = x.shape[0], self.n_features_in_
        if hasattr(x, "tocoo"):
            from scipy.sparse import csr_matrix
            z = x.tocoo()
            return csr_matrix((z.data, (z.row, columns[z.col])), shape=shape)
        result = np.zeros(shape)
        result[:, columns] = x
        return result


class SelectKBest(GenericUnivariateSelect):
    _requires_y = False
    _params = ("score_func", "k")
    _parameter, mode = "k", "k_best"

    def __init__(self, score_func=f_classif, *, k=10):
        self.score_func, self.k = score_func, k


class SelectPercentile(GenericUnivariateSelect):
    _requires_y = False
    _params = ("score_func", "percentile")
    _parameter = mode = "percentile"

    def __init__(self, score_func=f_classif, *, percentile=10):
        self.score_func, self.percentile = score_func, percentile


class SelectFpr(GenericUnivariateSelect):
    _params = ("score_func", "alpha")
    _parameter, mode = "alpha", "fpr"

    def __init__(self, score_func=f_classif, *, alpha=.05):
        self.score_func, self.alpha = score_func, alpha


class SelectFwe(SelectFpr):
    mode = "fwe"


class SelectFdr(SelectFpr):
    mode = "fdr"


def _feature_importance(est, *, square=False):
    if hasattr(est, "coef_"):
        values = np.asarray(est.coef_)
    elif hasattr(est, "feature_importances_"):
        values = np.asarray(est.feature_importances_)
    else:
        raise ValueError("Estimator must expose coef_ or feature_importances_")
    # RFE ranks by squared magnitude across outputs. SelectFromModel uses L1.
    weights = np.square(values) if square else np.abs(values)
    return weights.sum(axis=0) if weights.ndim > 1 else weights


def _rfe_widths(x, y, target, step, *, cv=False):
    if x.shape[1] < 2:
        raise ValueError("Recursive elimination requires at least two features")
    if y.ndim == 0 or x.shape[0] != len(y):
        raise ValueError("Expected one target per row")
    width = x.shape[1]
    name = "min_features_to_select" if cv else "n_features_to_select"
    if not cv:
        if target is None:
            target = width // 2
        elif isinstance(target, (float, np.floating)) and 0 < target <= 1:
            target = int(target * width)
    target = _integer(target, name, 1)
    if target > width:
        warnings.warn(f"{name} exceeds the input width; keeping all features.", stacklevel=3)
        target = width
    if isinstance(step, (float, np.floating)) and 0 < step < 1:
        step = max(1, int(step * width))
    step = _integer(step, "step", 1)
    # The last removal can be shorter. Report widths from smallest to largest.
    return np.array([*range(width, target, -step), target][::-1], dtype=np.intp)


def _eliminate(estimator, x, y, widths, record=None):
    support = np.ones(x.shape[1], dtype=bool)
    ranking = np.ones(x.shape[1], dtype=np.intp)
    for i in reversed(range(len(widths))):
        columns = np.flatnonzero(support)
        model = _fresh_estimator(estimator).fit(x[:, columns], y)
        if record is not None:
            record(i, model, columns, support, ranking)
        if i == 0:
            return model, support, ranking
        importance = _feature_importance(model, square=True)
        drop = widths[i] - widths[i - 1]
        worst = np.argsort(importance, kind="stable")[:drop]
        support[columns[worst]] = False
        ranking[~support] += 1


def _rfe_fold(estimator, x, y, widths, train, test):
    held_x, held_y = x[test], y[test]
    scores = np.empty(len(widths))
    masks = np.empty((len(widths), x.shape[1]), dtype=bool)
    ranks = np.empty(masks.shape, dtype=np.intp)

    def record(i, model, columns, support, ranking):
        scores[i] = model.score(held_x[:, columns], held_y)
        masks[i] = support
        ranks[i] = ranking

    _eliminate(estimator, x[train], y[train], widths, record)
    return scores, masks, ranks


class _MaskSelector(_Selector):
    _sparse_input = property(lambda self: _tags_of(self.estimator).input_tags.sparse)

    def get_support(self, indices=False):
        mask = self._fitted()
        return np.flatnonzero(mask) if indices else mask.copy()

    def transform(self, X):
        mask = self._fitted()
        x = _matrix(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature count changed")
        return x[:, mask]


class RFE(_MaskSelector):
    """Feature ranking with recursive feature elimination."""
    _estimator_type = property(lambda self: _estimator_type_of(self.estimator))
    _requires_y = True
    _params = ("estimator", "n_features_to_select", "step")

    def __init__(self, estimator, *, n_features_to_select=None, step=1):
        self.estimator = estimator
        self.n_features_to_select = n_features_to_select
        self.step = step

    def fit(self, X, y):
        x, y = _matrix(X), np.asarray(y)
        widths = _rfe_widths(x, y, self.n_features_to_select, self.step)
        return self._refit(x, y, widths)

    def _refit(self, x, y, widths):
        self.estimator_, self.support_, self.ranking_ = _eliminate(self.estimator, x, y, widths)
        self.n_features_ = int(widths[0])
        return self._store(self.support_, x)

    @property
    def classes_(self):
        return self.estimator_.classes_

    def predict(self, X):
        selected = self.transform(X)
        return self.estimator_.predict(selected)

    def score(self, X, y):
        selected = self.transform(X)
        return self.estimator_.score(selected, y)


class RFECV(RFE):
    """Score one elimination path per fold and refit at the best width."""
    _params = ("estimator", "step", "min_features_to_select", "cv")

    def __init__(self, estimator, *, step=1, min_features_to_select=1, cv=None):
        self.estimator = estimator
        self.step = step
        self.min_features_to_select = min_features_to_select
        self.cv = cv

    def fit(self, X, y, *, groups=None):
        from .model_selection import _cv_splits
        x, y = _matrix(X), np.asarray(y)
        widths = _rfe_widths(x, y, self.min_features_to_select, self.step, cv=True)
        splits = _cv_splits(self.cv, x, y, classifier=self._estimator_type == "classifier", groups=groups)
        if not splits:
            raise ValueError("Expected at least one validation split")
        scores = np.empty((len(splits), len(widths)))
        results = {"n_features": widths}
        for i, (train, test) in enumerate(splits):
            scores[i], masks, ranks = _rfe_fold(self.estimator, x, y, widths, train, test)
            results[f"split{i}_test_score"] = scores[i]
            results[f"split{i}_support"] = masks
            results[f"split{i}_ranking"] = ranks
        results["mean_test_score"] = scores.mean(axis=0)
        results["std_test_score"] = scores.std(axis=0)
        # First maximum in ascending width order keeps the smaller subset on ties.
        best = np.argmax(scores.sum(axis=0))
        self._refit(x, y, widths[best:])
        self.cv_results_ = results
        return self


def _selection_threshold(estimator, scores, threshold):
    if threshold is None:
        # L1 solvers can leave tiny nonzero coefficients at convergence.
        name = type(estimator).__name__
        if "Lasso" in name or getattr(estimator, "penalty", None) == "l1":
            return 1e-5
        if name in ("ElasticNet", "LogisticRegression", "ElasticNetCV", "LogisticRegressionCV"):
            ratio = "l1_ratio_" if name.endswith("CV") else "l1_ratio"
            if np.all(np.isclose(getattr(estimator, ratio, 0.), 1.)):
                return 1e-5
        threshold = "mean"
    if isinstance(threshold, Real) and not np.isnan(float(threshold)):
        return float(threshold)
    if isinstance(threshold, str):
        scale = 1.
        if "*" in threshold:
            factor, reference = threshold.split("*")
            scale, threshold = float(factor), reference.strip()
        if threshold == "mean":
            return scale * float(np.mean(scores))
        if threshold == "median":
            return scale * float(np.median(scores))
    raise ValueError("Expected a numeric threshold or a scaled mean or median")


class SelectFromModel(_MaskSelector):
    """Select by importance, favoring earlier columns when a feature cap breaks ties.

    ``threshold_`` records the cutoff used for the mask, including when a
    cross-validated estimator selected a pure L1 penalty. A multiplier such
    as ``"1.5 * median"`` scales the corresponding importance statistic.
    """
    _params = ("estimator", "threshold", "max_features")

    def __init__(self, estimator, *, threshold=None, max_features=None):
        self.estimator = estimator
        self.threshold = threshold
        self.max_features = max_features

    def fit(self, X, y=None):
        limit = self.max_features
        if callable(limit):
            limit = limit(X)
            if not isinstance(limit, Integral):
                raise TypeError("max_features must return an integer")
        if limit is not None and (not isinstance(limit, Integral) or limit < 0):
            raise ValueError("max_features must be a nonnegative integer or callable")
        x = _matrix(X)
        model = _fresh_estimator(self.estimator)
        model = model.fit(x, y) if y is not None else model.fit(x)
        imp = _feature_importance(model)
        if imp.shape != (x.shape[1],):
            raise ValueError("Expected one importance per input feature")
        thresh = _selection_threshold(model, imp, self.threshold)
        mask = imp >= thresh
        if limit is not None:
            if mask.sum() > limit:
                mask[np.argsort(-imp, kind="stable")[limit:]] = False
            self.max_features_ = limit
        else:
            self.__dict__.pop("max_features_", None)
        self.estimator_, self.threshold_ = model, thresh
        return self._store(mask, x)


class SequentialFeatureSelector(_MaskSelector):
    """Add or remove one feature per step. 'auto' takes half the input width in steps."""
    _params = ("estimator", "n_features_to_select", "direction", "cv")

    def __init__(self, estimator, *, n_features_to_select="auto", direction="forward", cv=5):
        self.estimator = estimator
        self.n_features_to_select = n_features_to_select
        self.direction = direction
        self.cv = cv

    def _steps(self, width):
        if self.direction not in ("forward", "backward"):
            raise ValueError("Expected direction='forward' or 'backward'")
        count = self.n_features_to_select
        if isinstance(count, str) and count == "auto":
            return width // 2
        if isinstance(count, float):
            if not 0 < count <= 1:
                raise ValueError("Fractional n_features_to_select must be in (0, 1]")
            count = int(count * width)
        else:
            count = _integer(count, "n_features_to_select", 1)
            if count >= width:
                raise ValueError("n_features_to_select must be less than the input width")
        return width - count if self.direction == "backward" else count

    def fit(self, X, y=None, *, groups=None):
        from .model_selection import _cv_splits, _with_target
        x = _matrix(X)
        if x.shape[1] < 2:
            raise ValueError("Sequential selection requires at least two features")
        y_arr = None if y is None else np.asarray(y)
        if y_arr is not None and (y_arr.ndim == 0 or len(y_arr) != x.shape[0]):
            raise ValueError("Expected one target per row")
        n_features = x.shape[1]
        steps = self._steps(n_features)
        splits = _cv_splits(self.cv, x, y_arr, classifier=_estimator_type_of(self.estimator) == "classifier",
                            groups=groups)
        forward = self.direction == "forward"
        selected = np.full(n_features, not forward, dtype=bool)
        for _ in range(steps):
            candidates = np.flatnonzero(~selected if forward else selected)
            best_score, best_idx = -np.inf, candidates[0]
            for c in candidates:
                trial = selected.copy()
                trial[c] = forward
                cols = np.flatnonzero(trial)
                scores = []
                for train, test in splits:
                    est = _fresh_estimator(self.estimator)
                    _with_target(est.fit, x[train][:, cols], None if y_arr is None else y_arr[train])
                    score = _with_target(est.score, x[test][:, cols], None if y_arr is None else y_arr[test])
                    scores.append(float(score))
                m = float(np.mean(scores))
                if m > best_score:
                    best_score, best_idx = m, c
            selected[best_idx] = forward
        self.support_ = selected
        self.n_features_to_select_ = int(selected.sum())
        return self._store(selected, x)
