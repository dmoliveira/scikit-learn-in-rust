"""Pairwise similarities, distances, classification and regression scores."""
from numbers import Real
import warnings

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


def _vector(a):
    return a[:, 0] if a.ndim == 2 and a.shape[1] == 1 else a


def _classification(y_true, y_pred, sample_weight, *, allow_column=True):
    from ._base import _Classifier, _label_array, _label_pair, _real_array
    a, b = _label_array(y_true), _label_array(y_pred)
    if allow_column:
        a, b = _vector(a), _vector(b)
    _vectors(a, b)
    if (a.dtype.kind in "US") != (b.dtype.kind in "US"):
        raise ValueError("Incompatible label types")
    # Joining int64 and uint64 first can turn distinct labels into a hit.
    classes, codes = _Classifier._labels(np.concatenate(_label_pair(a, b)))
    weights = None if sample_weight is None else _real_array(sample_weight)
    if weights is not None and weights.shape != a.shape:
        raise ValueError("Expected one real weight per observation")
    return classes, codes[:len(a)], codes[len(a):], weights


def _mass(weights):
    if (weights < 0).any() or not np.isfinite(weights).all():
        raise ValueError("Expected finite nonnegative sample weights")
    with np.errstate(over="ignore"):
        total = weights.sum()
    if not np.isfinite(total):
        raise ValueError("Expected finite total weight")
    return total


def _classification_mass(y_true, y_pred, normalize, sample_weight, *, mistakes):
    if not isinstance(normalize, (bool, np.bool_)):
        raise ValueError("normalize must be a boolean")
    # Classifier.score requires vectors even for a single output column.
    _, a, b, weights = _classification(y_true, y_pred, sample_weight, allow_column=False)
    if normalize and not mistakes:
        return _native.accuracy(a, b, weights)
    selected = a != b if mistakes else a == b
    if weights is None:
        count = np.count_nonzero(selected)
        return count / len(a) if normalize else count
    total = _mass(weights)
    if not total:
        raise ValueError("Expected positive total weight")
    # Subtracting the correct mass from the total can erase a small mistake.
    count = float(weights[selected].sum())
    return count / total if normalize else count


def accuracy_score(y_true, y_pred, *, normalize=True, sample_weight=None):
    """Fraction correct, or the count or weight of correct predictions."""
    return _classification_mass(y_true, y_pred, normalize, sample_weight, mistakes=False)


def zero_one_loss(y_true, y_pred, *, normalize=True, sample_weight=None):
    """Fraction incorrect, or the count or weight of mistakes, summed directly."""
    return _classification_mass(y_true, y_pred, normalize, sample_weight, mistakes=True)


def confusion_matrix(y_true, y_pred, *, labels=None, sample_weight=None, normalize=None):
    """True labels by predicted labels, in the requested order.

    Keep only observations where both labels are selected. Normalize by row
    ('true'), column ('pred') or the whole matrix ('all'); empty cells stay zero.
    Weights must be finite and nonnegative.
    """
    if normalize not in (None, "true", "pred", "all"):
        raise ValueError("normalize must be None, 'true', 'pred' or 'all'")
    classes, a, b, w = _classification(y_true, y_pred, sample_weight)
    codes = _label_codes(classes, labels)
    size = len(codes)
    if not size:
        raise ValueError("Expected at least one label")
    # Use one extra slot for all absent labels. A repeated label maps to
    # its last requested position, as in the reference's dictionary.
    order = np.full(len(classes) + 1, -1, dtype=np.intp)
    order[codes] = np.arange(size)
    rows, cols = order[a], order[b]
    if not (rows >= 0).any():
        raise ValueError("At least one label must be in y_true")
    keep = (rows >= 0) & (cols >= 0)
    integer = w is None or np.asarray(sample_weight).dtype.kind in "biu"
    values = 1
    if w is not None:
        if not _mass(w):
            raise ValueError("Expected positive total weight")
        values = np.asarray(sample_weight)[keep] if integer else w[keep]
        if integer and values.size and int(values.max()) > np.iinfo(np.int64).max // len(values):
            if sum(map(int, values)) > np.iinfo(np.int64).max:
                raise ValueError("Total integer count exceeds int64")
    matrix = np.zeros((size, size), dtype=np.int64 if integer else np.float64)
    np.add.at(matrix, (rows[keep], cols[keep]), np.asarray(values, dtype=matrix.dtype))
    if size == 1:
        warnings.warn("A single label was found in 'y_true' and 'y_pred'.", UserWarning, stacklevel=2)
    if normalize is None:
        return matrix
    axis = {"true": 1, "pred": 0, "all": None}[normalize]
    totals = matrix.sum(axis=axis, keepdims=True, dtype=np.float64)
    return np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals != 0)


def matthews_corrcoef(y_true, y_pred, *, sample_weight=None):
    """Correlation of binary or multiclass labels, with nonnegative weights.

    A constant target or prediction scores zero. The score is invariant
    to relabeling the classes and needs no designated positive class.
    """
    classes, a, b, weights = _classification(y_true, y_pred, sample_weight)
    score = _native.matthews(a, b, weights)
    if len(classes) == 1:
        warnings.warn("A single label was found in 'y_true' and 'y_pred'.", UserWarning, stacklevel=2)
    return score


def balanced_accuracy_score(y_true, y_pred, *, sample_weight=None, adjusted=False):
    """Mean recall over classes with positive support, optionally adjusted for chance."""
    if not isinstance(adjusted, (bool, np.bool_)):
        raise ValueError("adjusted must be a boolean")
    classes, a, b, weights = _classification(y_true, y_pred, sample_weight)
    recall = _native.class_prf(a, b, np.arange(len(classes), dtype=np.uintp), 1., False, weights)[1]
    if np.isnan(recall).any():
        warnings.warn("y_pred contains classes not in y_true", UserWarning, stacklevel=2)
        recall = recall[~np.isnan(recall)]
    if not recall.size:
        return float("nan")
    score = recall.mean()
    if adjusted:
        chance = 1. / len(recall)
        score = (score - chance) / (1. - chance)
    return float(score)


def _undefined(message, *, stacklevel=4):
    try:
        from sklearn.exceptions import UndefinedMetricWarning  # type: ignore[import-untyped]
    except ImportError:
        UndefinedMetricWarning = UserWarning
    warnings.warn(message, UndefinedMetricWarning, stacklevel=stacklevel)


def _selected_labels(classes, labels, pos_label, average):
    if average == "binary":
        if len(classes) > 2:
            raise ValueError("Target is multiclass but average='binary'")
        code = _positive_index(classes, pos_label)
        return np.array([code if code >= 0 else len(classes)], dtype=np.uintp)
    if average not in (None, "micro", "macro", "weighted"):
        raise ValueError("Expected average=None, 'binary', 'micro', 'macro' or 'weighted'")
    if pos_label not in (None, 1):
        warnings.warn(f"pos_label={pos_label!r} is ignored when average={average!r}",
                      UserWarning, stacklevel=3)
    return _label_codes(classes, labels)


def _label_codes(classes, labels):
    from ._base import _label_array
    if labels is None:
        return np.arange(len(classes), dtype=np.uintp)
    selected = _label_array(labels)
    if selected.ndim != 1:
        raise ValueError("Expected a vector of class labels")
    # Use Python keys to preserve wide integer labels. One extra code stands
    # for all absent classes, each with zero true and predicted mass.
    keys = {label: i for i, label in enumerate(classes.tolist())}
    return np.array([keys.get(v, len(keys)) for v in selected.tolist()], dtype=np.uintp)


def cohen_kappa_score(y1, y2, *, labels=None, weights=None, sample_weight=None,
                      replace_undefined_by=np.nan):
    """Chance-corrected agreement between two sets of single-label ratings.

    With weights="linear" or "quadratic", use the distance or squared
    distance in label order. By default all mismatches cost one. Keep
    a sample only when both ratings are selected. Sample weights must
    be finite and nonnegative. Undefined scores warn and default to NaN.
    """
    if weights is not None and not isinstance(weights, str):
        raise ValueError("weights must be None, 'linear' or 'quadratic'")
    value = replace_undefined_by
    if not isinstance(value, Real) or not (-1 <= value <= 1 or value != value):
        raise ValueError("replace_undefined_by must be NaN or a number in [-1, 1]")
    classes, a, b, w = _classification(y1, y2, sample_weight)
    codes = _label_codes(classes, labels)
    score = _native.kappa(a, b, codes, weights, w)
    if len(codes) == 1:
        warnings.warn("A single label was found in 'y_true' and 'y_pred'.", UserWarning, stacklevel=2)
    if np.isnan(score):
        _undefined(f"cohen_kappa_score is undefined and set to {value}.", stacklevel=3)
        return float(value)
    return score


def _mean_score(values, weights):
    valid = ~np.isnan(values)
    if not valid.any():
        return float("nan")
    if weights is not None:
        weights = weights[valid]
        if not weights.any():
            weights = None
    return float(np.average(values[valid], weights=weights))


def precision_recall_fscore_support(y_true, y_pred, *, beta=1., labels=None, pos_label=1,
                                    average="warn", warn_for=("precision", "recall", "f-score"),
                                    sample_weight=None, zero_division="warn"):
    """Return precision, recall, F-beta and support for single-label predictions.

    Use average=None for one row per requested label, or pool counts with
    'micro'. 'macro' and 'weighted' average class scores, with equal weights
    or true support respectively. With zero_division=np.nan, omit undefined
    classes separately for each score.
    """
    if average == "warn":
        warnings.warn("The default value of `average` will change from None to 'binary' in 1.12.",
                      FutureWarning, stacklevel=2)
        average = None
    if not isinstance(beta, Real) or not beta >= 0:
        raise ValueError("beta must be nonnegative")
    if zero_division == "warn":
        fill = 0.
    elif isinstance(zero_division, Real) and (zero_division in (0, 1) or np.isnan(zero_division)):
        fill = float(zero_division)
    else:
        raise ValueError("Expected zero_division='warn', 0, 1 or np.nan")
    classes, a, b, weights = _classification(y_true, y_pred, sample_weight)
    codes = _selected_labels(classes, labels, pos_label, average)
    scores = _native.class_prf(a, b, codes, beta, average == "micro", weights)
    for row, name, reason in zip(scores, ("precision", "recall", "f-score"),
                                 ("predicted", "true", "true nor predicted")):
        missing = np.isnan(row)
        if missing.any():
            if zero_division == "warn" and name in warn_for and not (
                    name == "f-score" and beta in (0, np.inf)):
                _undefined(f"{name.capitalize()} is ill-defined and being set to 0.0 "
                           f"due to no {reason} samples. Use `zero_division` to control this behavior.")
            row[missing] = fill
    support = scores[3]
    if average is None:
        return scores[0], scores[1], scores[2], support if weights is not None else support.astype(np.int64)
    if average in ("binary", "micro"):
        return float(scores[0, 0]), float(scores[1, 0]), float(scores[2, 0]), None
    mass = support if average == "weighted" else None
    p, r, f = (_mean_score(row, mass) for row in scores[:3])
    return p, r, f, None


def precision_score(y_true, y_pred, *, labels=None, pos_label=1, average="binary",
                    sample_weight=None, zero_division="warn"):
    """Fraction of predicted positives that were correct."""
    return precision_recall_fscore_support(
        y_true, y_pred, labels=labels, pos_label=pos_label, average=average,
        warn_for=("precision",), sample_weight=sample_weight, zero_division=zero_division)[0]


def recall_score(y_true, y_pred, *, labels=None, pos_label=1, average="binary",
                 sample_weight=None, zero_division="warn"):
    """Fraction of actual positives that were found."""
    return precision_recall_fscore_support(
        y_true, y_pred, labels=labels, pos_label=pos_label, average=average,
        warn_for=("recall",), sample_weight=sample_weight, zero_division=zero_division)[1]


def fbeta_score(y_true, y_pred, *, beta, labels=None, pos_label=1, average="binary",
                sample_weight=None, zero_division="warn"):
    """F-score with beta greater than one favoring recall over precision."""
    return precision_recall_fscore_support(
        y_true, y_pred, beta=beta, labels=labels, pos_label=pos_label, average=average,
        warn_for=("f-score",), sample_weight=sample_weight, zero_division=zero_division)[2]


def f1_score(y_true, y_pred, *, labels=None, pos_label=1, average="binary",
             sample_weight=None, zero_division="warn"):
    """Harmonic mean of precision and recall, optionally averaged over classes."""
    return fbeta_score(y_true, y_pred, beta=1., labels=labels, pos_label=pos_label,
                       average=average, sample_weight=sample_weight, zero_division=zero_division)


def _positive_index(classes, pos_label):
    from ._base import _label_array, _label_pair
    labels, positive = _label_pair(classes, _label_array(pos_label))
    if positive.ndim:
        raise ValueError("Expected a single positive label")
    matches = np.flatnonzero(labels == positive)
    if not len(matches):
        if len(labels) == 1:
            return -1
        raise ValueError(f"pos_label={pos_label!r} is not a valid label: {classes.tolist()!r}")
    return int(matches[0])


def _score_labels(y, labels, width, *, ordered=False):
    from ._base import _Classifier, _label_array
    if labels is None:
        classes, codes = _Classifier._labels(y)
    else:
        vocab = _label_array(labels)
        classes, _ = _Classifier._labels(vocab)
        if classes.size != vocab.size:
            raise ValueError("Expected distinct class labels")
        if not np.array_equal(classes, vocab):
            if ordered:
                raise ValueError("Class labels must be ordered")
            warnings.warn("Probability columns assume labels are ordered lexicographically. "
                          f"Use labels={classes.tolist()!r}.", UserWarning, stacklevel=4)
        codes = _Classifier._known_labels(y, classes)
    if len(classes) < 2:
        raise ValueError("Expected at least two classes. Provide all class labels with labels.")
    if len(classes) != max(2, width):
        raise ValueError("Number of classes does not match the score columns")
    return codes


def _shortlist_block(raw, codes):
    from ._base import _real_array
    if raw.shape[1] > 1 and raw.dtype.kind in "iuO":
        # Relative order against the true column is enough. Compare wide
        # integers in their original dtype before making float64 keys.
        if raw.dtype.kind == "O":
            from numbers import Integral
            if not all(isinstance(v, Integral) or isinstance(v, Real) and np.isfinite(v)
                       for v in raw.flat):
                raise ValueError("Expected finite real scores")
        target = raw[np.arange(len(raw)), codes, None]
        return np.subtract(raw > target, raw < target, dtype=np.float64)
    return _real_array(raw)


def top_k_accuracy_score(y_true, y_score, *, k=2, normalize=True, sample_weight=None, labels=None):
    """Fraction or weighted count of labels among the k highest scores.

    Columns follow sorted class labels. Ties favor the higher column index.
    For binary data, give one score per sample for the higher label. The
    cutoff is 0.5 if all scores are in [0, 1], otherwise zero. A score equal
    to the cutoff selects the lower label. Weights must be nonnegative.
    """
    from ._base import _integer, _label_array, _real_array
    k = _integer(k, "k", 1)
    if not isinstance(normalize, (bool, np.bool_)):
        raise ValueError("normalize must be a boolean")
    y, scores = _vector(_label_array(y_true)), _label_array(y_score)
    if scores.ndim == 1:
        scores = scores[:, None]
    if scores.ndim != 2 or not scores.size or y.shape != (len(scores),) or scores.shape[1] == 2:
        raise ValueError("Expected one score per binary label or at least three class columns")
    width = scores.shape[1]
    codes = _score_labels(y, labels, width, ordered=True)
    weights = None if sample_weight is None else _real_array(sample_weight)
    if weights is not None and weights.shape != y.shape:
        raise ValueError("Expected one real weight per observation")
    classes = max(2, width)
    if k >= classes:
        _undefined(f"'k' ({k}) greater than or equal to 'n_classes' ({classes}) "
                   "will result in a perfect score and is therefore meaningless.", stacklevel=3)
        k = classes

    # Keep binary scores together for the global threshold. For multiclass
    # inputs copy at most 2 MiB of doubles or one row per native call.
    size = max(1, (1 << 18) // width)
    if width == 1 or len(y) <= size:
        return _native.top_k(codes, _shortlist_block(scores, codes), k, bool(normalize), weights)
    total = 0.
    for start in range(0, len(y), size):
        part = slice(start, start + size)
        block = _shortlist_block(scores[part], codes[part])
        w = None if weights is None else weights[part]
        total += _native.top_k(codes[part], block, k, False, w)
    mass = len(y) if weights is None else weights.sum()
    if not np.isfinite(mass) or not np.isfinite(total) or (normalize and not mass):
        raise ValueError("Expected finite total weight and positive mass for normalization")
    return float(min(total / mass, 1.) if normalize else total)


def _binary_brier_labels(y, pos_label):
    from ._base import _Classifier, _label_array, _label_pair
    classes, _ = _Classifier._labels(y)
    if classes.size > 2:
        raise ValueError("A single probability column requires binary labels")
    if pos_label is None:
        if classes.dtype.kind in "US" or any(isinstance(v, (str, bytes)) for v in classes):
            raise ValueError("Specify pos_label for string labels")
        # An all-negative batch with the conventional 0/1 or -1/1 coding
        # still contains probabilities of class 1.
        pos_label = 1 if classes.size == 1 and classes[0] in (-1, 0) else classes[-1]
    labels, positive = _label_pair(y, _label_array(pos_label))
    if positive.ndim:
        raise ValueError("Expected a single positive label")
    return (labels == positive).astype(np.uintp)


def _probability_loss(y_true, y_proba, sample_weight, labels, metric, option, pos_label=None):
    from ._base import _label_array, _real_array
    y = _vector(_label_array(y_true))
    raw = np.asarray(y_proba)
    p = _real_array(raw)
    if p.ndim == 1:
        p = p[:, None]
    if p.ndim != 2 or not p.size or y.shape != (len(p),):
        raise ValueError("Expected one nonempty probability row per label")
    # The scalar type preserves precision independently of the storage byte order.
    dtype = raw.dtype.type if raw.dtype.type in (np.float16, np.float32) else np.float64
    eps = np.finfo(dtype).eps
    if metric == "brier" and p.shape[1] == 1:
        codes = _binary_brier_labels(y, pos_label)
    else:
        codes = _score_labels(y, labels, p.shape[1])
    weights = None if sample_weight is None else _real_array(sample_weight)
    if weights is not None and weights.shape != y.shape:
        raise ValueError("Expected one real weight per observation")
    if metric == "brier" and option == "auto":
        option = p.shape[1] <= 2
    if not isinstance(option, (bool, np.bool_)):
        raise ValueError("Expected a boolean for normalize or scale_by_half")
    score = _native.probability_score(codes, p, metric, bool(option), eps, weights)
    if p.shape[1] > 1 and not np.allclose(p.sum(axis=1, dtype=dtype), 1., rtol=np.sqrt(eps)):
        warnings.warn("The y_prob values do not sum to one. Make sure to pass probabilities.",
                      UserWarning, stacklevel=3)
    return score


def log_loss(y_true, y_proba=None, *, normalize=True, sample_weight=None, labels=None,
             y_pred="deprecated"):
    """Negative log probability of each observed class, averaged by weight or summed.

    Columns follow sorted class labels. A single column gives the probability
    of the larger binary label. Supply labels when a class is absent in y_true.
    Probabilities are clipped using the precision of the input.
    """
    if not (isinstance(y_pred, str) and y_pred == "deprecated"):
        if y_proba is not None:
            raise ValueError("Cannot use both y_pred and y_proba")
        warnings.warn("y_pred was renamed to y_proba and will be removed in 1.11.",
                      FutureWarning, stacklevel=2)
        y_proba = y_pred
    return _probability_loss(y_true, y_proba, sample_weight, labels, "log", normalize)


def brier_score_loss(y_true, y_proba, *, sample_weight=None, pos_label=None, labels=None,
                     scale_by_half="auto"):
    """Mean sum of squared probability errors for single-label predictions.

    By default halve the binary score, so a vector of positive-class
    probabilities gives the mean squared error against a 0/1 target.
    Use pos_label to identify the forecast class even for numeric labels:
    brier_score_loss([2], [.125], pos_label=3) is .125**2. Without it,
    this fold would infer class 2. The labels argument only describes
    matrix columns, which follow sorted labels and ignore pos_label.
    """
    return _probability_loss(y_true, y_proba, sample_weight, labels, "brier", scale_by_half, pos_label)


def _curve_axis(values):
    from ._base import _label_array, _real_array

    axis = _vector(_label_array(values))
    # Form wide integer differences and sums before rounding to float64.
    if axis.dtype.kind in "iu" and axis.size and (axis.min() < -(2**53) or axis.max() > 2**53):
        return axis.astype(object)
    if axis.dtype.kind == "O" and all(isinstance(v, int) for v in axis.flat):
        return axis
    return _real_array(axis)


def _wide_integer_area(x, y):
    """Preserve integer differences that would disappear in a float64 cast."""
    from fractions import Fraction
    from itertools import pairwise

    if any(a.dtype.kind == "f" and not np.isfinite(a).all() for a in (x, y)):
        return float("nan")
    points = zip(map(Fraction, x), map(Fraction, y))
    total = sum(abs(b - a) * (u + v) for (a, u), (b, v) in pairwise(points))
    try:
        return float(total / 2)
    except OverflowError:
        return float("inf") if total > 0 else -float("inf")


def auc(x, y):
    """Trapezoidal area through ordered points, with increasing or decreasing x.

    Repeated x coordinates contribute zero width. For average precision use
    average_precision_score instead: it does not interpolate between cutoffs.
    """
    x, y = _vectors(_curve_axis(x), _curve_axis(y))
    if x.size < 2:
        raise ValueError("At least 2 points are needed to compute area under curve")
    if x.dtype.kind == y.dtype.kind == "f" and np.isfinite(x).all() and np.isfinite(y).all():
        return _native.curve_area(x, y)
    if (x[1:] < x[:-1]).any() and (x[1:] > x[:-1]).any():
        raise ValueError("x is neither increasing nor decreasing")
    return _wide_integer_area(x, y)


def _rank_values(raw):
    """Return float64 ranking keys and, for ordinal keys, the original scores."""
    from ._base import _real_array, _wide_id

    # Casting 2**63 and 2**63 + 1 to float first would turn a win into a tie.
    # Only wide integer inputs need the extra sort. A mixed signed/unsigned
    # sequence may have been boxed by _label_array to keep the original keys.
    wide = (raw.dtype.kind in "iu" and (raw.max() > 2**53 or raw.min() < -(2**53)))
    if raw.dtype.kind == "O" and any(map(_wide_id, raw)):
        wide = all(isinstance(v, Real) and (not isinstance(v, float) or np.isfinite(v)) for v in raw)
    if wide:
        levels, ranks = np.unique(raw, return_inverse=True)
        return ranks.astype(float), levels
    return _real_array(raw), None


def _ranking(metric, y_true, y_score, sample_weight, pos_label=None, max_fpr=None):
    from ._base import _Classifier, _label_array, _real_array

    y, raw = _vectors(_vector(_label_array(y_true)), _vector(_label_array(y_score)))
    scores, _ = _rank_values(raw)
    classes, codes = _Classifier._labels(y)
    if classes.size > 2:
        raise ValueError("Expected binary class labels")
    if metric == "average_precision":
        positive = _positive_index(classes, pos_label)
        if positive != 1:
            codes = (codes == positive).astype(np.uintp)

    weights = None if sample_weight is None else _real_array(sample_weight)
    if weights is not None and weights.shape != codes.shape:
        raise ValueError("Expected one weight per observation")
    active = codes if weights is None else codes[weights != 0]
    if metric == "roc_auc" and active.size and active.min() == active.max():
        # Rust requires two classes with positive mass. Python reports an
        # undefined metric, but invalid inputs must still fail before warning.
        if not np.isfinite(scores).all():
            raise ValueError("ROC AUC requires finite scores")
        if weights is not None and (not np.isfinite(weights).all() or (weights < 0).any()):
            raise ValueError("Expected finite nonnegative weights")
        if classes.size == 1:
            message = "Only one class is present in y_true. ROC AUC score is not defined in that case."
        else:
            message = f"No {'positive' if not active[0] else 'negative'} samples in y_true with positive weight."
        _undefined(message)
        return float("nan")

    value = _native.ranking_score(metric, codes, scores, weights, max_fpr)
    if metric == "average_precision" and not active.any():
        warnings.warn("No positive class found in y_true, recall is set to one for all thresholds.",
                      UserWarning, stacklevel=3)
    return value


def average_precision_score(y_true, y_score, *, pos_label=1, sample_weight=None):
    """Binary, non-interpolated average precision. Larger scores favor pos_label."""
    return _ranking("average_precision", y_true, y_score, sample_weight, pos_label)


def _ovr_auc(y_true, y_score, labels, weights, average):
    from ._base import _label_array, _real_array

    y, p = _vector(_label_array(y_true)), _real_array(y_score)
    if p.ndim != 2 or p.shape[1] < 3 or not p.size or y.shape != (len(p),):
        raise ValueError("Expected one probability row per label and at least three columns")
    if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1.):
        raise ValueError("Multiclass probabilities must be finite and sum to one")
    codes = _score_labels(y, labels, p.shape[1], ordered=True)
    if weights is not None:
        weights = _real_array(weights)
        if weights.shape != y.shape:
            raise ValueError("Expected one weight per observation")
        if not _mass(weights):
            if average == "weighted":
                return 0.
            raise ValueError("Expected positive total weight")
    if average == "micro":
        truth = codes[:, None] == np.arange(p.shape[1])
        w = None if weights is None else np.repeat(weights, p.shape[1])
        return _ranking("roc_auc", truth.ravel(), p.ravel(), w)
    scores = np.array([_ranking("roc_auc", codes == j, p[:, j], weights)
                       for j in range(p.shape[1])])
    if average is None:
        return scores
    if average == "weighted":
        support = np.bincount(codes.astype(np.intp), weights=weights, minlength=len(scores))
        scores[support == 0] = 0.
        return float(np.average(scores, weights=support))
    return float(scores.mean())


def roc_auc_score(y_true, y_score, *, average="macro", sample_weight=None, max_fpr=None,
                  multi_class="raise", labels=None):
    """Binary ROC AUC or one-vs-rest AUC for multiclass probabilities.

    With 0 < max_fpr < 1, return the standardized area up to that false
    positive rate. The diagonal scores 0.5 and a perfect ranking scores 1.
    For multiclass use multi_class='ovr' with sorted class columns and
    average=None, 'macro', 'weighted' or 'micro'. Partial AUC is binary only.
    """
    if max_fpr is not None and (not isinstance(max_fpr, Real) or not 0 < max_fpr <= 1):
        raise ValueError("max_fpr must be in (0, 1]")
    if multi_class not in ("raise", "ovr"):
        raise ValueError("multi_class must be 'raise' or 'ovr'")
    if average not in (None, "macro", "weighted", "micro"):
        raise ValueError("Expected average=None, 'macro', 'weighted' or 'micro'")
    if multi_class == "ovr" and np.ndim(y_score) == 2 and np.shape(y_score)[1] > 2:
        if max_fpr not in (None, 1):
            raise ValueError("Partial AUC is unavailable for multiclass scores")
        return _ovr_auc(y_true, y_score, labels, sample_weight, average)
    return _ranking("roc_auc", y_true, y_score, sample_weight, max_fpr=max_fpr)


def _curve_counts(y_true, y_score, pos_label, sample_weight, drop_intermediate=False, *, full=False):
    from ._base import _Classifier, _label_array, _label_pair, _real_array

    if not isinstance(drop_intermediate, (bool, np.bool_)):
        raise ValueError("drop_intermediate must be a boolean")
    y, raw = _vectors(_vector(_label_array(y_true)), _vector(_label_array(y_score)))
    classes, codes = _Classifier._labels(y)
    if pos_label is None:
        if not (set(classes) <= {0, 1} or set(classes) <= {-1, 1}):
            raise ValueError("Specify pos_label for labels other than {0, 1} or {-1, 1}")
        pos_label = 1
    # An explicit positive label also defines a one-vs-rest problem.
    classes, positive = _label_pair(classes, _label_array(pos_label))
    if positive.ndim:
        raise ValueError("Expected a single positive label")
    labels = (classes == positive)[codes].astype(np.uintp)
    weights = None if sample_weight is None else _vector(_real_array(sample_weight))
    if weights is not None and weights.shape != y.shape:
        raise ValueError("Expected one weight per observation")

    scores, levels = _rank_values(raw)
    fp, tp, thresholds, tails = _native.threshold_counts(
        labels, scores, weights, include_negative=full,
    )
    if levels is not None:
        thresholds = levels[thresholds.astype(np.intp)]
    elif raw.dtype.kind in "iuf":
        thresholds = thresholds.astype(raw.dtype, copy=False)
    # Preserve float32 output when every possible count is exact. Half
    # precision loses counts above 2048 and can overflow the PR denominator.
    if weights is None and raw.dtype.type is np.float32 and len(y) <= 2**24:
        fp, tp = fp.astype(raw.dtype, copy=False), tp.astype(raw.dtype, copy=False)
        if tails is not None:
            tails = tuple(a.astype(raw.dtype, copy=False) for a in tails)
    return fp, tp, thresholds, len(classes), tails


def confusion_matrix_at_thresholds(y_true, y_score, *, pos_label=None, sample_weight=None):
    """Return TN, FP, FN, TP and descending cutoffs for score >= cutoff.

    A group of tied scores enters together. A cutoff observed only on
    zero-weight rows is omitted. Counts are weighted when weights are supplied.
    """
    fp, tp, cuts, _, (tn, fn) = _curve_counts(y_true, y_score, pos_label, sample_weight, full=True)
    return tn, fp, fn, tp, cuts


def _prune(fp, tp, cuts, *, roc=False):
    if len(tp) <= 2:
        return fp, tp, cuts
    if roc:
        # Keep corners where the step in either count changes.
        keep = (np.diff(fp, 2) != 0) | (np.diff(tp, 2) != 0)
    else:
        # Keep both ends of a run at constant recall.
        keep = tp[:-2] != tp[2:]
    mask = np.r_[True, keep, True]
    return fp[mask], tp[mask], cuts[mask]


def precision_recall_curve(y_true, y_score, *, pos_label=None, sample_weight=None,
                           drop_intermediate=False):
    """Precision and recall at increasing cutoffs, then (1, 0) without a cutoff."""
    fp, tp, cuts, _, _ = _curve_counts(y_true, y_score, pos_label, sample_weight, drop_intermediate)
    if drop_intermediate:
        fp, tp, cuts = _prune(fp, tp, cuts)
    precision = tp / (tp + fp)
    if tp[-1] == 0:
        warnings.warn("No positive class found in y_true, recall is set to one for all thresholds.",
                      UserWarning, stacklevel=2)
        recall = np.ones(len(tp))
    else:
        recall = tp / tp[-1]
    return np.r_[precision[::-1], [1.]], np.r_[recall[::-1], [0.]], cuts[::-1]


def _rate(counts, missing, rate):
    if counts[-1]:
        return counts / counts[-1]
    _undefined(f"No {missing} samples in y_true, {rate} value should be meaningless")
    return np.full(len(counts), np.nan)


def roc_curve(y_true, y_score, *, pos_label=None, sample_weight=None, drop_intermediate=True):
    """False and true positive rates at decreasing cutoffs, starting at infinity."""
    fp, tp, cuts, _, _ = _curve_counts(y_true, y_score, pos_label, sample_weight, drop_intermediate)
    if drop_intermediate:
        fp, tp, cuts = _prune(fp, tp, cuts, roc=True)
    fpr = _rate(np.r_[[0.], fp], "negative", "false positive")
    tpr = _rate(np.r_[[0.], tp], "positive", "true positive")
    return fpr, tpr, np.r_[np.inf, cuts.astype(float, copy=False)]


def det_curve(y_true, y_score, *, pos_label=None, sample_weight=None, drop_intermediate=False):
    """False positive and false negative rates between the two zero-error endpoints."""
    fp, tp, cuts, n, (_, fn) = _curve_counts(
        y_true, y_score, pos_label, sample_weight, drop_intermediate, full=True,
    )
    if n != 2:
        raise ValueError("Detection error tradeoff requires exactly two classes in y_true")
    fp, fn = np.r_[[0.], fp], np.r_[[float(tp[-1])], fn]
    cuts = np.r_[np.inf, cuts.astype(float, copy=False)]
    if drop_intermediate:
        fp, fn, cuts = _prune(fp, fn, cuts)
    # Last threshold with no false positives through first with no misses.
    start = np.searchsorted(fp, 0., side="right") - 1
    end = np.argmax(fn == 0.) + 1
    selected = slice(start, end)
    return (fp[selected][::-1] / fp[-1], fn[selected][::-1] / tp[-1],
            cuts[selected][::-1])


def _regression(metric, y_true, y_pred, sample_weight, multioutput, force_finite=True, quantile=.5):
    from ._base import _real_array
    def matrix(values):
        values = _real_array(values)
        if values.ndim not in (1, 2):
            raise ValueError("Expected vector or matrix targets")
        return values[:, None] if values.ndim == 1 else values

    a, b = matrix(y_true), matrix(y_pred)
    w = None if sample_weight is None else _real_array(sample_weight)
    if w is not None and w.ndim != 1:
        raise ValueError("Expected one weight per observation")
    outputs = None
    if not isinstance(multioutput, str):
        outputs = _real_array(multioutput)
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
    from ._base import _real_array
    a, b = _vectors(_real_array(y_true), _real_array(y_pred))
    w = None if sample_weight is None else _real_array(sample_weight)
    if w is not None and w.ndim != 1:
        raise ValueError("Expected one weight per observation")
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
