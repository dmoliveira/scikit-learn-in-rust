"""Target-only baselines. Sparse feature values never need to be materialized."""
import numpy as np

from . import _native
from ._base import _Classifier, _label_array, _label_pair, _Regressor, _responses, _seed, _weight_vector


def _shape(X):
    return X.shape if hasattr(X, "shape") else np.shape(X)


def _stream(seed):
    if seed is None:
        return np.random
    return seed if isinstance(seed, np.random.RandomState) else np.random.RandomState(_seed(seed))


class _Dummy:
    _sparse_input = True

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.no_validation = True
        tags.target_tags.multi_output = True
        (tags.classifier_tags or tags.regressor_tags).poor_score = True
        return tags

    def _training(self, X, targets, sample_weight):
        shape = _shape(X)
        if not shape or shape[0] != targets.shape[0] or not targets.shape[1]:
            raise ValueError("Expected one target per sample")
        weights = _weight_vector(sample_weight, shape[0], preserve_unit=True)
        constants = [None] * targets.shape[1]
        if self.strategy == "constant":
            if self.constant is None:
                raise ValueError("Specify a constant target")
            # A text constant for one output must not stringify another's integer key.
            dtype = object if self._estimator_type == "classifier" else None
            constants = np.asarray(self.constant, dtype=dtype).ravel()
            if len(constants) != targets.shape[1]:
                raise ValueError("Expected one constant per output")
        return shape, weights, constants

    def _finish(self, shape, outputs, model):
        self.n_outputs_ = outputs
        if len(shape) > 1:
            self.n_features_in_ = shape[1]
        else:
            self.__dict__.pop("n_features_in_", None)
        self._model = model
        return self


class DummyClassifier(_Dummy, _Classifier):
    """Predict a fixed label or sample labels uniformly or from training priors."""
    _params = ("strategy", "random_state", "constant")

    def __init__(self, *, strategy="prior", random_state=None, constant=None):
        self.strategy, self.random_state, self.constant = strategy, random_state, constant

    def fit(self, X, y, sample_weight=None):
        if self.strategy not in ("prior", "most_frequent", "constant", "stratified", "uniform"):
            raise ValueError("Unknown DummyClassifier strategy")
        if self.random_state is not None and not isinstance(self.random_state, np.random.RandomState):
            _seed(self.random_state)
        sparse = hasattr(y, "tocsc")
        targets = y.tocsc() if sparse else _label_array(y)
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)
        if targets.ndim != 2:
            raise ValueError("Expected a target vector or matrix")
        shape, weights, constants = self._training(X, targets, sample_weight)
        fitted = []
        for j, constant in enumerate(constants):
            column = targets[:, j:j+1].toarray().ravel() if sparse else targets[:, j]
            labels, codes = self._labels(column)
            prior = _native.dummy_priors(codes, weights)
            if self.strategy == "constant":
                key, known = _label_pair(_label_array([constant]), labels)
                index = self._known_labels(key, known)[0]
            else:
                index = prior.argmax()
            fitted.append((labels, prior, index))
        classes, priors, _ = zip(*fitted)
        self.classes_ = classes[0] if len(fitted) == 1 else list(classes)
        self.class_prior_ = priors[0] if len(fitted) == 1 else list(priors)
        self.n_classes_ = len(classes[0]) if len(fitted) == 1 else list(map(len, classes))
        self.sparse_output_ = sparse and self.strategy != "uniform"
        self._strategy = self.strategy
        return self._finish(shape, len(fitted), fitted)

    def _outputs(self, X, probabilities):
        fitted = self._fitted()
        n = _shape(X)[0]
        # Integer seeds restart per call; a supplied RandomState advances
        # across calls, with one stream shared by all target columns.
        rng = _stream(self.random_state)
        for labels, prior, index in fitted:
            size = (n, len(labels))
            if self._strategy == "stratified":
                draws = rng.multinomial(1, prior, size=n)
                yield draws.astype(float) if probabilities else labels[draws.argmax(axis=1)]
            elif self._strategy == "uniform":
                if probabilities:
                    yield np.full(size, 1. / len(labels))
                else:
                    yield labels[rng.randint(len(labels), size=n)]
            elif not probabilities:
                yield np.full(n, labels[index], dtype=labels.dtype)
            elif self._strategy == "prior":
                yield np.broadcast_to(prior, size).copy()
            else:
                result = np.zeros(size)
                result[:, index] = 1.
                yield result

    def _sparse_predictions(self, X):
        from scipy.sparse import csc_matrix
        from .model_selection import _sample_positions

        n = _shape(X)[0]
        if self._strategy == "stratified" and not isinstance(self.random_state, (int, np.integer)):
            # The reference draws probabilities before allocating sparse
            # positions. These draws matter only for a shared stream.
            for _ in self._outputs(X, True):
                pass
        indices, data, offsets = [], [], [0]
        for labels, prior, index in self._model:
            if self._strategy == "stratified":
                mask = labels != 0
                nonzero = labels[mask]
                probabilities = prior[mask]
                count = int(n * (1. - prior[~mask].sum()))
            else:
                nonzero = labels[[index]]
                probabilities = np.ones(1)
                count = n if nonzero[0] != 0 else 0
            if count:
                rows = _sample_positions(n, count, self.random_state)
                indices.append(np.fromiter(rows, dtype=np.intp, count=count))
                cdf = np.cumsum(probabilities / probabilities.sum())
                cdf[-1] = 1.
                data.append(nonzero[np.searchsorted(cdf, _stream(self.random_state).uniform(size=count))])
            offsets.append(offsets[-1] + count)
        shape = (n, self.n_outputs_)
        if not data:
            return csc_matrix(shape, dtype=int)
        return csc_matrix((np.concatenate(data), np.concatenate(indices), offsets), shape=shape)

    def predict(self, X):
        self._fitted()
        if self.sparse_output_:
            return self._sparse_predictions(X)
        columns = list(self._outputs(X, False))
        return columns[0] if self.n_outputs_ == 1 else np.column_stack(columns)

    def predict_proba(self, X):
        outputs = list(self._outputs(X, True))
        return outputs[0] if self.n_outputs_ == 1 else outputs

    def predict_log_proba(self, X):
        with np.errstate(divide="ignore"):
            outputs = [np.log(p) for p in self._outputs(X, True)]
        return outputs[0] if self.n_outputs_ == 1 else outputs

    def score(self, X, y, sample_weight=None):
        self._fitted()
        expected = y.toarray() if hasattr(y, "toarray") else _label_array(y)
        if expected.ndim == 1:
            expected = expected[:, None]
        # Check both axes before drawing random predictions. Equal element
        # counts do not imply that the same labels belong to each sample.
        if (expected.ndim != 2 or not expected.size or expected.shape[1] != self.n_outputs_
                or (X is not None and _shape(X)[:1] != expected.shape[:1])):
            raise ValueError("Expected matching prediction and target shapes")
        actual = self.predict(np.empty((len(expected), 0)) if X is None else X)
        actual = actual.toarray() if hasattr(actual, "toarray") else actual
        if actual.ndim == 1:
            actual = actual[:, None]
        if actual.shape != expected.shape:
            raise ValueError("Expected matching prediction and target shapes")
        correct = np.equal(*_label_pair(actual, expected)).all(axis=1)
        return float(np.average(correct, weights=sample_weight))


class DummyRegressor(_Dummy, _Regressor):
    """Predict a mean, median, quantile or fixed value for each target."""
    _params = ("strategy", "constant", "quantile")

    def __init__(self, *, strategy="mean", constant=None, quantile=None):
        self.strategy, self.constant, self.quantile = strategy, constant, quantile

    def fit(self, X, y, sample_weight=None):
        targets, _ = _responses(y)
        shape, weights, constants = self._training(X, targets, sample_weight)
        values = [_native.dummy_constant(column, self.strategy, self.quantile, constant, weights)
                  for column, constant in zip(targets.T, constants)]
        self.constant_ = np.asarray(values)[None, :]
        return self._finish(shape, len(values), self.constant_)

    def predict(self, X, return_std=False):
        values = self._fitted()
        out = np.broadcast_to(values, (_shape(X)[0], self.n_outputs_)).copy()
        if self.n_outputs_ == 1:
            out = out.ravel()
        return (out, np.zeros_like(out)) if return_std else out

    def score(self, X, y, sample_weight=None):
        if X is None:
            X = np.empty((_shape(y)[0], 0))
        return super().score(X, y, sample_weight=sample_weight)
