"""Pairwise similarities, distances, classification and regression scores."""
import numpy as np
from . import _native


def nan_euclidean_distances(X, Y=None):
    """Rescale squared distances by total columns divided by shared columns."""
    from ._base import _array
    return _native.nan_distances(_array(X), None if Y is None else _array(Y))


def pairwise_kernels(X, Y=None, metric="linear", *, gamma=None, degree=3, coef0=1.):
    """Compute a dense Gram matrix for two dense or CSR feature matrices."""
    from ._base import _features, _integer
    opts = (metric, gamma, _integer(degree, "degree", 0), coef0)
    return _native.pairwise(_features(X), None if Y is None else _features(Y), opts)


def _vectors(a, b):
    if a.ndim != 1 or a.shape != b.shape or not a.size:
        raise ValueError("Expected two nonempty vectors of equal length")
    return a, b


def _classification(metric, y_true, y_pred, pos_label=None):
    from ._base import _label_array, _label_pair, _valid_label_numbers
    a, b = _vectors(_label_array(y_true), _label_array(y_pred))
    if (a.dtype.kind in "US") != (b.dtype.kind in "US"):
        raise ValueError("Incompatible label types")
    if not all(_valid_label_numbers(v, discrete=False) for v in (a, b)):
        raise ValueError("Labels must be finite")
    # Joining int64 and uint64 first can turn distinct labels into a hit.
    labels = np.concatenate(_label_pair(a, b))
    if metric == "f1":
        labels, positive = _label_pair(labels, _label_array(pos_label))
        if positive.ndim:
            raise ValueError("Expected a single positive label")
        codes = (labels == positive).astype(np.uintp)
    else:
        _, codes = np.unique(labels, return_inverse=True)
        codes = codes.astype(np.uintp, copy=False)
    return metric, codes[:len(a)], codes[len(a):]


def _accuracy_codes(y_true, y_pred):
    from .preprocessing import _as_csr, _binarizer_input, _indicator_matrix
    a, b = _binarizer_input(y_true), _binarizer_input(y_pred)
    sparse = hasattr(a, "tocsr") or hasattr(b, "tocsr")
    if not sparse and all(getattr(y, "ndim", None) != 2 for y in (a, b)):
        return _classification("accuracy", a, b)
    a, b = _indicator_matrix(a), _indicator_matrix(b)
    if a.shape != b.shape:
        raise ValueError("Expected multilabel indicators with matching shapes")
    if sparse:
        # A correct row has no stored differences, even when both rows are empty.
        correct = np.diff((_as_csr(a) != _as_csr(b)).indptr) == 0
    else:
        correct = np.all(a == b, axis=1)
    # Reuse the native accuracy reduction and its checks on evaluation mass.
    return "accuracy", np.ones(a.shape[0], dtype=np.uintp), correct.astype(np.uintp)


def accuracy_score(y_true, y_pred, *, sample_weight=None):
    """Fraction of correct rows by weight. Multilabel rows must match exactly."""
    args = _accuracy_codes(y_true, y_pred)
    if sample_weight is None:
        return _native.classification_score(*args)
    weights = np.asarray(sample_weight)
    if np.iscomplexobj(weights) or weights.shape != args[1].shape:
        raise ValueError("Expected one real weight per observation")
    return _native.classification_score(*args, weights.astype(np.float64, copy=False))


def balanced_accuracy_score(y_true, y_pred):
    return _native.classification_score(*_classification("balanced_accuracy", y_true, y_pred))


def f1_score(y_true, y_pred, *, pos_label=1):
    """F1 for one label versus all remaining labels."""
    return _native.classification_score(*_classification("f1", y_true, y_pred, pos_label))


def _regression(metric, y_true, y_pred, sample_weight, multioutput, force_finite=True, quantile=.5):
    from ._base import _array
    def matrix(values):
        values = _array(values)
        if values.ndim not in (1, 2):
            raise ValueError("Expected vector or matrix targets")
        return values[:, None] if values.ndim == 1 else values

    a, b = matrix(y_true), matrix(y_pred)
    w = None if sample_weight is None else _array(sample_weight)
    if w is not None and w.ndim != 1:
        raise ValueError("Expected one weight per observation")
    outputs = None
    if not isinstance(multioutput, str):
        outputs = _array(multioutput)
        if outputs.ndim != 1 or a.shape[1] == 1:
            raise ValueError("Output weights require multiple targets")
        multioutput = "weighted"
    return _native.regression_score(metric, a, b, (multioutput, force_finite, quantile), w, outputs)


def mean_absolute_error(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average"):
    return _regression("mae", y_true, y_pred, sample_weight, multioutput)


def mean_pinball_loss(y_true, y_pred, *, sample_weight=None, alpha=.5, multioutput="uniform_average"):
    """Mean loss with underestimates weighted by alpha and overestimates by 1 - alpha."""
    return _regression("pinball", y_true, y_pred, sample_weight, multioutput, quantile=alpha)


def mean_squared_error(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average"):
    return _regression("mse", y_true, y_pred, sample_weight, multioutput)


def root_mean_squared_error(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average"):
    return _regression("rmse", y_true, y_pred, sample_weight, multioutput)


def mean_absolute_percentage_error(y_true, y_pred, *, sample_weight=None,
                                   multioutput="uniform_average"):
    return _regression("mape", y_true, y_pred, sample_weight, multioutput)


def r2_score(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average", force_finite=True):
    """Fraction of target scatter explained by the predictions.

    Both inputs are converted to float64 before accumulating squared errors
    and scatter. For 100,000 alternating targets -1 and 1, the scatter is
    100,000, too large for float16 even if every prediction fits exactly.
    Predicting half each target gives R² = 1 - 25,000 / 100,000 = 0.75.
    """
    return _regression("r2", y_true, y_pred, sample_weight, multioutput, force_finite)


def explained_variance_score(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average",
                             force_finite=True):
    return _regression("explained_variance", y_true, y_pred, sample_weight, multioutput, force_finite)


def _tweedie(y_true, y_pred, power, score, sample_weight):
    from ._base import _array
    a, b = _vectors(_array(y_true), _array(y_pred))
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    return _native.tweedie(a, b, power, score, w)


def mean_tweedie_deviance(y_true, y_pred, *, sample_weight=None, power=0):
    return _tweedie(y_true, y_pred, power, False, sample_weight)


def mean_poisson_deviance(y_true, y_pred, *, sample_weight=None):
    return _tweedie(y_true, y_pred, 1, False, sample_weight)


def mean_gamma_deviance(y_true, y_pred, *, sample_weight=None):
    return _tweedie(y_true, y_pred, 2, False, sample_weight)


def d2_tweedie_score(y_true, y_pred, *, sample_weight=None, power=0):
    """Fraction of deviance explained relative to predicting the weighted mean."""
    return _tweedie(y_true, y_pred, power, True, sample_weight)
