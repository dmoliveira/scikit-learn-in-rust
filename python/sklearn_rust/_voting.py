"""Fit member clones and expose their outputs in declaration order."""
import numpy as np

from . import _native
from ._base import (_array, _class_indices, _class_probabilities, _Classifier, _estimator_type_of,
                    _fresh_estimator, _label_array, _Regressor)
from ._members import _EnsembleMembers, _is_drop, _original_labels
from .preprocessing import LabelEncoder


class _Voting(_EnsembleMembers):
    _params: tuple[str, ...] = ("estimators", "weights", "n_jobs", "verbose")

    def __init__(self, estimators, *, weights=None, n_jobs=None, verbose=False):
        self.estimators = estimators
        self.weights = weights
        self.n_jobs = n_jobs
        self.verbose = verbose

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "estimators_" in state and "_original_labels" not in state:
            # Older voters counted codes from each active fitted member.
            self._original_labels = (False,) * len(self.estimators_)

    @property
    def n_features_in_(self):
        return self.estimators_[0].n_features_in_

    def _active_weights(self, members):
        if self.weights is None:
            return None
        weights = _array(self.weights)
        if weights.shape != (len(members),):
            raise ValueError("Expected one weight per estimator, including dropped estimators")
        weights = weights[[not _is_drop(est) for est in members.values()]]
        if not np.isfinite(weights).all():
            raise ValueError("Expected finite voting weights")
        return weights

    def _fit_members(self, X, y, sample_weight, classes=None):
        named, active = self._validate_members()
        for name, est in active:
            kind = _estimator_type_of(est)
            if (kind not in (None, self._estimator_type) or not callable(getattr(est, "fit", None))
                    or not callable(getattr(est, "predict", None))):
                raise ValueError(f"Expected a {self._estimator_type} for {name!r}")
        self._active_weights(named)
        params = {} if sample_weight is None else {"sample_weight": sample_weight}

        def train(name, est):
            return _fresh_estimator(est).fit(X, y, **params)

        fitted = self._map_members(active, train, "Voting")
        original = tuple(_original_labels(est, classes) for est in fitted)
        self._store_members(named, active, fitted)
        self._original_labels = original

    def fit_transform(self, X, y=None, *, sample_weight=None):
        return self.fit(X, y, sample_weight=sample_weight).transform(X)

    def transform(self, X):
        """One unweighted prediction column per active estimator."""
        members = self._members()
        rows = X.shape[0] if hasattr(X, "shape") else len(X)
        classifier = self._estimator_type == "classifier"
        if classifier:
            votes = np.empty((rows, len(members)), dtype=np.intp)
        columns = []
        for j, (est, original) in enumerate(zip(members, self._original_labels, strict=True)):
            values = est.predict(X)
            column = _label_array(values) if classifier else np.asarray(values)
            if column.shape not in ((rows,), (rows, 1)):
                raise ValueError("Expected one prediction per sample from each voter")
            # Capture before another predictor reuses the same output buffer.
            if classifier:
                # Mixing int64 and uint64 in column_stack would produce floats.
                column = column.reshape(-1)
                if original:
                    votes[:, j] = self._known_labels(column, self.classes_)
                else:
                    votes[:, j] = _class_indices(column, len(self.classes_))
            else:
                columns.append(column.copy())
        return votes if classifier else np.column_stack(columns)

    def get_feature_names_out(self, input_features=None):
        self._members()
        if input_features is not None:
            self._member_inputs(input_features)
        prefix = type(self).__name__.lower()
        return np.asarray([f"{prefix}_{name}" for name, est in self.named_estimators_.items()
                           if not _is_drop(est)], dtype=object)


class VotingClassifier(_Classifier, _Voting):
    """Hard votes in encoded class space or a weighted mean of probabilities.

    n_jobs limits simultaneous member fits. None and 1 fit one at a time.
    https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/bounded-folds.md#python-job-limits
    """
    _params = _Voting._params + ("voting", "flatten_transform")

    def __init__(self, estimators, *, voting="hard", weights=None, n_jobs=None,
                 flatten_transform=True, verbose=False):
        super().__init__(estimators, weights=weights, n_jobs=n_jobs, verbose=verbose)
        self.voting = voting
        self.flatten_transform = flatten_transform

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = []
        return tags

    def fit(self, X, y, *, sample_weight=None):
        if self.voting not in ("hard", "soft"):
            raise ValueError("voting must be 'hard' or 'soft'")
        if not isinstance(self.flatten_transform, (bool, np.bool_)):
            raise ValueError("flatten_transform must be boolean")
        y = _label_array(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.ndim > 1:
            raise NotImplementedError("Voting requires a single target")
        classes, codes = self._labels(y)
        # Only the vocabulary crosses the Python-object encoder boundary.
        encoder = LabelEncoder().fit(classes)
        self._fit_members(X, codes.view(np.intp), sample_weight, classes)
        self.classes_, self.le_ = classes, encoder
        return self

    def _probabilities(self, X):
        members = self._members()
        codes = np.arange(len(self.classes_))
        return [_class_probabilities(est, X, self.classes_ if original else codes).copy()
                for est, original in zip(members, self._original_labels, strict=True)]

    @property
    def predict_proba(self):
        if self.voting != "soft":
            raise AttributeError("predict_proba requires soft voting")
        return self._predict_proba

    @_Classifier._response_name("predict_proba")
    def _predict_proba(self, X):
        return np.average(self._probabilities(X), axis=0, weights=self._active_weights(self.named_estimators_))

    def predict(self, X):
        if self.voting == "soft":
            indices = self.predict_proba(X).argmax(axis=1)
        else:
            votes = self.transform(X)
            weights = self._active_weights(self.named_estimators_)
            if weights is None:
                weights = np.ones(len(self.estimators_))
            indices = _native.hard_vote_indices(votes.view(np.uintp), len(self.classes_), weights)
        return self.classes_[indices]

    def transform(self, X):
        """Return encoded hard votes, flat probability blocks or a member-first tensor."""
        if self.voting == "hard":
            return super().transform(X)
        blocks = self._probabilities(X)
        return np.hstack(blocks) if self.flatten_transform else np.stack(blocks)

    def get_feature_names_out(self, input_features=None):
        names = super().get_feature_names_out(input_features)
        if self.voting == "hard":
            return names
        if not self.flatten_transform:
            raise ValueError("Feature names are unavailable with flatten_transform=False")
        return np.asarray([f"{name}{j}" for name in names for j in range(len(self.classes_))], dtype=object)


class VotingRegressor(_Regressor, _Voting):
    """Average the predictions of independently fitted regressors.

    n_jobs limits simultaneous member fits. None and 1 fit one at a time.
    https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/bounded-folds.md#python-job-limits
    """

    def fit(self, X, y, *, sample_weight=None):
        target = _array(y)
        if target.ndim == 2 and target.shape[1] == 1:
            target = target[:, 0]
        if target.ndim != 1:
            raise ValueError("Expected one response per sample")
        self._fit_members(X, target, sample_weight)
        return self

    def predict(self, X):
        return np.average(self.transform(X), axis=1, weights=self._active_weights(self.named_estimators_))
