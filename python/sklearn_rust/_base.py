"""Shared estimator conventions and dense input conversion."""
from __future__ import annotations

from collections.abc import Callable
import copy
from numbers import Integral, Number
from typing import TYPE_CHECKING, Any, TypeVar
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native, metrics
from ._sparse import logical_entries

if TYPE_CHECKING:
    from sklearn.utils import Tags  # type: ignore[import-untyped]

_E = TypeVar("_E", bound="_Estimator")
_Response = TypeVar("_Response", bound=Callable[..., Any])


def _array(x: ArrayLike) -> NDArray[np.float64]:
    return np.asarray(x, dtype=np.float64)


def _check_real(x: Any) -> None:
    if np.iscomplexobj(x) or (isinstance(x, np.ndarray) and x.dtype.kind == "O" and
                              any(isinstance(v, (complex, np.complexfloating)) for v in x.flat)):
        raise ValueError("Complex data not supported")


def _real_array(x: ArrayLike) -> NDArray[np.float64]:
    """Check the original values before a float cast can discard an imaginary part."""
    values = np.asarray(x)
    _check_real(values)
    return _array(values)


def _responses(y: ArrayLike) -> tuple[NDArray[np.float64], bool]:
    """Return a samples-by-targets matrix and whether the input was a vector."""
    values = _array(y)
    if values.ndim == 1:
        return values[:, None], True
    if values.ndim != 2 or not values.shape[1]:
        raise ValueError("Expected a target vector or matrix")
    return values, False


def _weight_vector(value: ArrayLike | None, rows: int, *, preserve_unit: bool = False) -> NDArray[np.float64] | None:
    """Broadcast a number without allocating a second vector before Rust copies it."""
    if value is None:
        return None
    if isinstance(value, Number):
        return None if value == 1 and not preserve_unit else np.broadcast_to(_array(value), (rows,))
    weights = _array(value)
    if weights.ndim == 0:
        raise TypeError("Sample weight arrays must have at least one dimension")
    if weights.ndim != 1:
        raise ValueError("Sample weights must be a 1D array or scalar")
    return weights


def _class_factors(classes: NDArray[Any], weights: dict[Any, float]) -> list[float]:
    """Match a dictionary to original labels before indexing by class code."""
    factors = []
    missing = []
    for label in classes:
        if label in weights:
            factors.append(weights[label])
        else:
            factors.append(1.)
            missing.append(label)
    # A subset defaults to unit weights; a superset covers every label.
    # Missing labels *and* unused keys together indicate a mismatched mapping.
    if missing and len(weights) > len(classes) - len(missing):
        raise ValueError(f"The classes, {np.asarray(missing).tolist()}, are not in class_weight")
    return factors


def _wide_id(value: Any) -> bool:
    return isinstance(value, Integral) and abs(int(value)) > 2**53


def _label_array(y: ArrayLike) -> NDArray[Any]:
    """Preserve original keys before splitting, sorting or comparing labels."""
    try:
        labels = np.asarray(y)
    except UnicodeDecodeError:
        # A sequence can contain both text and non-ASCII byte keys.
        if not isinstance(y, (list, tuple)):
            raise
        labels = np.asarray(y, dtype=object)
    if labels.dtype.kind in "US" and isinstance(y, (list, tuple, str, bytes)):
        # Fixed-width strings discard trailing NULs as padding. They can
        # also turn numbers or bytes into unrelated text keys. Include a
        # scalar positive label in the same check as the class vector.
        raw = np.asarray(y, dtype=object)
        if labels.dtype.kind == "U":
            loss = any(not isinstance(v, str) or v.endswith("\0") for v in raw.flat)
        else:
            loss = any(not isinstance(v, bytes) or v.endswith(b"\0") for v in raw.flat)
        if loss:
            labels = raw
    if labels.dtype.kind == "f" and labels.itemsize >= 8 and isinstance(y, (list, tuple)) and labels.size:
        # Even [0, 2**63, 2**63 + 1] infers float64. Recover from the
        # source, never by casting the rounded result back to integers.
        if labels.ndim == 1 and all(isinstance(v, Integral) for v in y):
            labels = np.asarray(y, dtype=object if labels.min() < 0 else np.uint64)
        elif np.fmax.reduce(labels, axis=None) >= 2**53 or np.fmin.reduce(labels, axis=None) <= -(2**53):
            raw = np.asarray(y, dtype=object)
            if any(map(_wide_id, raw.flat)):
                labels = raw
    if labels.dtype.kind == "O":
        # Boxing an existing object array leaves NumPy scalars in place.
        # Their comparisons can still promote a Python integer to float.
        numeric = (np.integer, np.floating)
        if any(isinstance(v, numeric) for v in labels.flat):
            labels = np.fromiter((v.item() if isinstance(v, numeric) else v for v in labels.flat),
                                 dtype=object, count=labels.size).reshape(labels.shape)
    return labels


def _valid_label_numbers(labels: NDArray[Any], *, discrete: bool) -> bool:
    """Check floating labels, including floats boxed alongside wide integer IDs."""
    if labels.dtype.kind == "f":
        return bool(np.isfinite(labels).all() and
                    (not discrete or np.equal(labels, np.floor(labels)).all()))
    if labels.dtype.kind == "O":
        return all(v.is_integer() if discrete else np.isfinite(v)
                   for v in labels.flat if isinstance(v, (float, np.floating)))
    return True


def _class_target(labels: NDArray[Any]) -> bool:
    """Match check_cv's split decision on the raw target, before class coding."""
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels.ravel()
    if labels.ndim != 1 or not labels.size:
        return False
    if labels.dtype.kind == "O":
        # Object strings are recognized class labels. Boxed numbers are
        # not, even when the estimator can map them exactly to class IDs.
        return isinstance(labels[0], str)
    if labels.dtype.kind == "f":
        # The reference round-trips through int64 in the source precision.
        # Only use that cast for routing, never for the actual class keys.
        with np.errstate(invalid="ignore", over="ignore"):
            return bool(np.array_equal(labels, labels.astype(np.int64).astype(labels.dtype)))
    return True


def _label_pair(a: NDArray[Any], b: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    """Keep comparisons and searches in a common, lossless label order."""
    if a.dtype.kind == b.dtype.kind:
        return a, b
    # A common dtype for signed and unsigned integers can be float64.
    # Boxing separately preserves the original integers even above 2**53.
    return a.astype(object, copy=False), b.astype(object, copy=False)


def _same_labels(a: NDArray[Any], b: NDArray[Any]) -> bool:
    return np.array_equal(*_label_pair(a, b))


def _class_feature(classes: NDArray[Any], codes: NDArray[np.uintp]) -> NDArray[Any]:
    """Choose the feature scale using the entire vocabulary, even for one-label queries."""
    if classes.dtype.kind in "biuf" and _same_labels(classes, _array(classes)):
        return classes[codes]
    # Another target may have forced an otherwise numeric column into object storage.
    if classes.dtype.kind == "O" and all(isinstance(v, (Integral, float)) for v in classes):
        try:
            numeric = _array(classes)
        except OverflowError:
            return codes.view(np.intp)
        if _same_labels(classes, numeric):
            return numeric[codes]
    return codes.view(np.intp)


def _class_indices(codes: NDArray[Any], width: int) -> NDArray[np.intp]:
    """Validate before narrowing: negative and wrapped indices can select real classes."""
    if codes.dtype.kind not in "iu":
        raise ValueError("Expected integer class indices")
    if codes.size and (int(codes.min()) < 0 or int(codes.max()) >= width):
        raise ValueError("Unknown class index")
    return codes.astype(np.intp, copy=not codes.flags.aligned)


def _checked_positions(labels: NDArray[Any], classes: NDArray[Any], message: str) -> NDArray[np.intp]:
    """Check the actual insertion positions, including gaps in the vocabulary."""
    try:
        positions = np.searchsorted(classes, labels)
    except TypeError as exc:
        raise ValueError(message) from exc
    if np.any(positions == classes.size) or not np.array_equal(classes[positions], labels):
        raise ValueError(message)
    return positions


def _class_positions(labels: NDArray[Any], classes: NDArray[Any], *,
                     allow_missing: bool = False) -> NDArray[np.intp] | None:
    """Map fitted columns into a sorted vocabulary. None is the identity."""
    if labels.ndim != 1 or not labels.size:
        raise ValueError("Expected a nonempty vector of fitted classes")
    if not allow_missing and labels.size != classes.size:
        raise ValueError("Expected the fitted classifier to expose every class")
    labels, classes = _label_pair(labels, classes)
    if np.array_equal(labels, classes):
        return None
    message = "Expected distinct fitted classes from the target vocabulary"
    positions = _checked_positions(labels, classes, message)
    # Repeated targets are fine in a batch but not in a column scatter.
    if np.unique(positions).size != labels.size:
        raise ValueError(message)
    return positions


def _class_probabilities(model: Any, x: Any, classes: NDArray[Any],
                         train_y: NDArray[Any] | None = None) -> NDArray[Any]:
    """Align one probability block. Only a held-out fit may omit classes."""
    labels = _label_array(getattr(model, "classes_", ()))
    positions = _class_positions(labels, classes, allow_missing=train_y is not None)
    rows = x.shape[0] if hasattr(x, "shape") else len(x)
    pred = np.asarray(model.predict_proba(x))
    if labels.size == 1 and pred.shape == (rows, 2):
        # Single-label MLP and histogram fits still have a binary link.
        # Both outcomes denote the sole observed class.
        if (not np.all((0. <= pred) & (pred <= 1.))
                or not np.allclose(pred.sum(axis=1), 1., atol=1e-8, rtol=0.)):
            raise ValueError("Expected normalized binary probabilities")
        pred = np.ones((rows, 1))
    if pred.shape != (rows, labels.size):
        raise ValueError("Expected one probability per sample and fitted class")
    if positions is None:
        return pred
    if train_y is not None and labels.size < len(classes):
        # Only classes actually absent from this training fold may be padded.
        _class_positions(labels, np.unique(train_y))
        warnings.warn("Training fold is missing classes; their probabilities are zero.",
                      RuntimeWarning, stacklevel=4)
    aligned = np.zeros((rows, len(classes)), dtype=pred.dtype)
    aligned[:, positions] = pred
    return aligned


def _class_multipliers(classes: NDArray[Any], codes: NDArray[np.uintp],
                       weight: str | dict[Any, float] | None) -> NDArray[np.float64]:
    """Resolve one multiplier per sorted class before any pairwise or OvR splits."""
    if weight is None:
        return np.ones(len(classes))
    if isinstance(weight, dict):
        factors = _real_array(_class_factors(classes, weight))
        if factors.shape != classes.shape or not np.isfinite(factors).all():
            raise ValueError("Expected one finite class_weight per class")
        return factors
    if isinstance(weight, str) and weight == "balanced":
        counts = np.bincount(codes.view(np.intp))
        return len(codes) / (len(classes) * counts)
    raise ValueError("class_weight must be None, 'balanced' or a dictionary")


def _require_full(name: str) -> None:
    if not hasattr(_native, "FerroSvc"):
        raise RuntimeError(
            f"{name} requires the 'full' feature (OpenBLAS). "
            "Rebuild with `maturin develop --release --features full`."
        )


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _seed(value: Any) -> int:
    """Draw one seed for native solvers from the caller's stream or NumPy's global stream."""
    if value is None or isinstance(value, np.random.RandomState):
        rng = np.random if value is None else value
        return int(rng.randint(2**32, dtype=np.int64))
    seed = _integer(value, "random_state", 0)
    if seed >= 2**32:
        raise ValueError("Expected a 32-bit seed")
    return seed


def _parallel_limit(n_jobs: int | None, count: int) -> int:
    """Bound simultaneous fits: None keeps two workspaces, -1 permits all jobs.

    Positive integers set an explicit limit, independent of the Rayon pool.
    Other negative values are unsupported, as in the coordinate CV estimators.
    """
    if n_jobs is None:
        return 2
    if isinstance(n_jobs, (int, np.integer)) and n_jobs == -1:
        return count
    return _integer(n_jobs, "n_jobs", 1)


def _unpack(result: Any) -> Any:
    """Convert native CSR parts without importing SciPy for dense output."""
    if not isinstance(result, tuple):
        return result
    from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
    (data, indices, offsets), shape = result
    return csr_matrix((data, indices.view(np.intp), offsets.view(np.intp)), shape=shape)


def _checked_steps(steps: Any, reserved: tuple[str, ...]) -> list[tuple[Any, ...]]:
    """Capture the declared slots and validate every key before running a step."""
    plan = [tuple(step) for step in steps]
    seen = set(reserved)
    for step in plan:
        name = step[0] if step else None
        if not isinstance(name, str) or not name or "__" in name or name in seen:
            raise ValueError(f"Invalid or duplicate step name: {name!r}")
        seen.add(name)
    return plan


def _parameter_parts(key: str, members: dict[str, Any],
                     fields: tuple[str, ...] = ()) -> tuple[str, str | None]:
    """Split a nested key, accounting for a name ending in one underscore."""
    head, sep, rest = key.partition("__")
    if not sep:
        return head, None
    # In "a___b" the first split may denote a child named "_b". Prefer
    # that split when "a" exists, otherwise try the declared name "a_".
    if rest.startswith("_") and head not in members and head not in fields:
        longer = head + "_"
        if longer in members or longer in fields:
            return longer, rest[1:]
    return head, rest


def _check_width(name: str, size: int, expected: int | None) -> None:
    if expected is not None and size != expected:
        raise ValueError(f"Transformer {name} returned {size} columns, expected {expected} (fitted output width)")


def _compact_block(values: NDArray[Any]) -> NDArray[Any]:
    """Recover homogeneous sequence storage without promoting unlike keys."""
    kinds = set(map(type, values.flat))
    if len(kinds) != 1:
        return values
    kind = kinds.pop()
    if kind is int:
        try:
            return values.astype(np.int64)
        except OverflowError:
            if 0 <= values.min() and values.max() < 2**64:
                return values.astype(np.uint64)
    elif kind in (bool, float, complex) or issubclass(kind, (np.number, np.bool_)):
        return values.astype(kind)
    elif issubclass(kind, (str, bytes)):
        zero = "\0" if issubclass(kind, str) else b"\0"
        if not any(v.endswith(zero) for v in values.flat):
            return values.astype(kind)
    return values


def _dense_block(values: Any, *, snapshot: bool = False) -> NDArray[Any]:
    """Read heterogeneous cells before a common dtype can round or stringify them."""
    if isinstance(values, (list, tuple)):
        # Boxing whole NumPy rows would first convert float32 to Python
        # float and lose the precision used to check a declared level.
        if values and isinstance(values[0], np.ndarray) and all(
                isinstance(row, np.ndarray) and row.dtype == values[0].dtype for row in values):
            return np.asarray(values)
        return _compact_block(np.asarray(values, dtype=object))
    if hasattr(values, "iloc") and getattr(values, "ndim", 0) == 2:
        dtypes = set(values.dtypes)
        if len(dtypes) != 1 or not isinstance(next(iter(dtypes)), np.dtype):
            return values.to_numpy(dtype=object, copy=snapshot)
    return np.array(values, copy=True) if snapshot else np.asarray(values)


def _feature_block(values: Any, name: str, rows: int, width: int | None = None) -> Any:
    """Keep sparse branch results out of NumPy's scalar object conversion."""
    if not hasattr(values, "tocsr"):
        values = _dense_block(values)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError("Expected a vector or matrix from each transformer")
    if values.shape[0] != rows:
        raise ValueError("Expected one output row per sample from each transformer")
    _check_width(name, values.shape[1], width)
    return values


def _input_names(width: int, supplied: ArrayLike | None) -> NDArray[np.object_]:
    if supplied is None:
        supplied = [f"x{i}" for i in range(width)]
    names = np.asarray(supplied, dtype=object)
    if names.ndim != 1:
        raise ValueError(f"input_features should be one-dimensional, got shape {names.shape}")
    if len(names) != width:
        raise ValueError(f"input_features should have length equal to number of features ({width}), "
                         f"got {len(names)}")
    return names


def _transform_names(name: str, step: Any, inputs: ArrayLike | None,
                     width: int | None = None) -> NDArray[np.object_]:
    get_names = getattr(step, "get_feature_names_out", None)
    if get_names is None:
        raise AttributeError(f"Transformer {name} ({type(step).__name__}) does not provide get_feature_names_out")
    # A later branch may reuse the same naming buffer.
    names = np.array(get_names(inputs), dtype=object, copy=True)
    if names.ndim != 1:
        raise ValueError(f"Transformer {name} must return a vector of feature names")
    _check_width(name, len(names), width)
    return names


def _stack_names(blocks: list[tuple[str, NDArray[np.object_]]], verbose: Any) -> NDArray[np.object_]:
    """Label parallel outputs in the same order as _stack_blocks."""
    output: list[str] = []
    for branch, names in blocks:
        if callable(verbose):
            output.extend(verbose(branch, name) for name in names)
        elif isinstance(verbose, str):
            output.extend(verbose.format(transformer_name=branch, feature_name=name) for name in names)
        elif verbose:
            output.extend(f"{branch}__{name}" for name in names)
        else:
            output.extend(names)
    if isinstance(verbose, (bool, np.bool_)) and not verbose and len(set(output)) != len(output):
        raise ValueError("Output feature names are not unique. Set verbose_feature_names_out=True to add prefixes")
    return np.asarray(output, dtype=object)


def _fit_transform(step: Any, x: Any, y: Any, /, **fit_params: Any) -> Any:
    """Keep cross-fitted training values; frozen steps omit the combined call."""
    combined = getattr(step, "fit_transform", None)
    if combined is not None:
        return combined(x, y, **fit_params)
    return step.fit(x, y, **fit_params).transform(x)


def _csr_values(name: str, block: Any) -> Any:
    # SciPy builds each block before promoting the stack. A mixed sequence
    # may reach this point boxed even when every reading is numeric.
    if block.dtype.kind == "O":
        if not block.size:
            return np.empty(block.shape, dtype=np.uint8)
        if not all(isinstance(v, (int, float, complex, np.number, np.bool_)) for v in block.flat):
            raise ValueError(f"Branch {name!r} requires numeric values for sparse output")
        numeric = np.asarray(block.tolist())
        if numeric.dtype.kind in "fc":
            for v, w in zip(block.flat, numeric.flat):
                if isinstance(v, Integral) and int(v) != int(w.real):
                    raise ValueError(f"Branch {name!r} would lose integer precision in {numeric.dtype}")
        block = numeric
    # Float16 values are all representable in float32; SciPy rejects float16.
    return block.astype(np.float32) if block.dtype == np.float16 else block


def _stack_blocks(named: list[tuple[str, Any]], rows: int, *, sparse: bool | None = None) -> Any:
    """FeatureUnion follows any sparse branch; ColumnTransformer supplies its fitted policy."""
    if not named:
        return np.empty((rows, 0))
    # The cutoff counts the original stored positions, including explicit
    # zeros and duplicates. Only now can we combine each logical reading.
    blocks = [logical_entries(b, allow_nan=True) if hasattr(b, "tocsr") else b for _, b in named]
    if sparse is None:
        sparse = any(hasattr(block, "tocsr") for block in blocks)
    if sparse:
        from scipy.sparse import csr_matrix, hstack
        blocks = [_csr_values(name, b) for (name, _), b in zip(named, blocks)]
        result = hstack([csr_matrix(block) for block in blocks], format="csr")
    else:
        result = np.hstack([block.toarray() if hasattr(block, "tocsr") else block for block in blocks])
    # Joining an integer ID to even an empty floating block can round it.
    # Validate the original keys without densifying a sparse branch.
    if result.dtype.kind in "fc":
        bits = np.finfo(result.dtype).nmant + 1
        for (name, _), block in zip(named, blocks):
            if block.dtype.kind not in "iu" or block.dtype.itemsize * 8 <= bits:
                continue
            values = block.tocsr().data if hasattr(block, "tocsr") else block
            if values.size and (int(values.max()) > 2**bits or int(values.min()) < -(2**bits)):
                # Comparing arrays directly would promote both sides again.
                original = values.astype(object)
                promoted = values.astype(result.dtype).astype(object)
                if not np.array_equal(original, promoted):
                    raise ValueError(f"Branch {name!r} would lose integer precision in {result.dtype}")
    return result


def _csr_rows(x: Any) -> Any:
    """Make sparse rows indexable without wrapping repeated readings."""
    rows = x.tocsr()
    if not (rows.dtype.kind in "biu" or (rows.dtype.kind == "f" and rows.dtype.itemsize < 8)):
        return rows
    # Only retry if conversion actually combined coordinates. In particular,
    # unsorted but unique integer features keep their exact values and dtype.
    if getattr(x, "format", None) == "coo" and rows.nnz < x.nnz:
        # Widen the values before the CSR reduction. COO.astype can instead
        # sort every coordinate and sum duplicates before converting.
        del rows
        wide = copy.copy(x)
        wide.data = x.data.astype(np.float64)
        return wide.tocsr()
    if not rows.has_canonical_format:
        # CSR and CSC can retain repeated entries until a later slice is
        # materialized. Combine them on a private copy before exposing it.
        wide = rows.astype(np.float64)
        wide.sum_duplicates()
        if wide.nnz < rows.nnz:
            return wide
    return rows


def _features(x: Any, *, allow_nan: bool = False) -> Any:
    """Accept dense arrays or SciPy sparse objects without densifying them."""
    storage = _native.MissingInput if allow_nan else _native.Input
    if not hasattr(x, "tocsr"):
        return storage(_array(x))
    if x.ndim != 2:
        raise ValueError("Expected a two-dimensional sparse input")
    csr = x.astype(np.float64, copy=False).tocsr()
    if not csr.has_canonical_format:
        csr = csr.copy()
        csr.sum_duplicates()
    return storage.csr(csr.shape, csr.indptr.astype(np.uintp, copy=False),
                       csr.indices.astype(np.uintp, copy=False), csr.data)


def _estimator_type_of(estimator: Any) -> str | None:
    """Estimator type of a wrapped estimator from this package or scikit-learn."""
    if isinstance(estimator, _Estimator) or not hasattr(estimator, "__sklearn_tags__"):
        return getattr(estimator, "_estimator_type", None)
    return estimator.__sklearn_tags__().estimator_type


def _tags_of(estimator: Any) -> Tags:
    from sklearn.utils import get_tags
    return get_tags(estimator)


def _fresh_estimator(estimator: Any, on_clone: Callable[[Any], Any] | None = None) -> Any:
    """Clone configuration without trying to pickle fitted native state."""
    # Pipeline steps and ensemble members are themselves estimator templates.
    if type(estimator) in (tuple, list):
        return type(estimator)(_fresh_estimator(item, on_clone) for item in estimator)
    if type(estimator) is dict:
        return {key: _fresh_estimator(value, on_clone) for key, value in estimator.items()}
    if hasattr(estimator, "__sklearn_clone__"):
        model = estimator.__sklearn_clone__()
        return model if on_clone is None else on_clone(model)
    if isinstance(estimator, _Estimator):
        fresh = type(estimator)(**_fresh_estimator(estimator.get_params(deep=False), on_clone))
        if hasattr(estimator, "_sklearn_output_config"):
            fresh._sklearn_output_config = copy.deepcopy(estimator._sklearn_output_config)
        return fresh
    return copy.deepcopy(estimator)


class _MissingFit(ValueError, AttributeError):
    """Keep learned attributes absent under hasattr even without scikit-learn."""


def _not_fitted() -> ValueError:
    try:
        from sklearn.exceptions import NotFittedError  # type: ignore[import-untyped]
    except ImportError:
        return _MissingFit("Call fit first")
    return NotFittedError("Call fit first")


def _wrapped_is_fitted(estimator: Any) -> bool:
    """Check native steps without importing scikit-learn during fitting."""
    if isinstance(estimator, _Estimator):
        if not estimator._requires_fit:
            return True
        hook = getattr(estimator, "__sklearn_is_fitted__", None)
        if hook is not None:
            return bool(hook())
        return any(name.endswith("_") and not name.startswith("__") for name in vars(estimator))
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted  # type: ignore[import-untyped]
    try:
        check_is_fitted(estimator)
    except NotFittedError:
        return False
    return True


class _Estimator:
    _sklearn_output_config: dict[str, str]
    _estimator_type: str | None = None
    _requires_y: bool | None = None
    _requires_fit: bool = True
    _transformer: bool | None = None
    _sparse_input: bool = False
    _pairwise_input: bool = False
    _allow_nan: bool = False
    _params: tuple[str, ...] = ()
    # Only a declared collection introduces names at the constructor level.
    # For example, [("red", "blue")] may just be a category vocabulary.
    _named_collection: str | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """A new constructor defines the cloneable parameters, unless declared explicitly."""
        super().__init_subclass__(**kwargs)
        if "_params" in vars(cls) or "__init__" not in vars(cls):
            return
        from inspect import Parameter, signature
        args = list(signature(vars(cls)["__init__"]).parameters.values())[1:]
        if any(p.kind in (Parameter.POSITIONAL_ONLY, Parameter.VAR_POSITIONAL) for p in args):
            return  # Positional forwarding needs an explicit parameter layout.
        names = tuple(p.name for p in args if p.kind != Parameter.VAR_KEYWORD)
        if any(p.kind == Parameter.VAR_KEYWORD for p in args):
            # A forwarding subclass can add a parameter without restating the
            # parent's entire signature. Never infer keys from fitted state.
            names += tuple(key for key in cls._params if key not in names)
        # Keep the published order when the signature merely reorders keys.
        if set(names) != set(cls._params):
            cls._params = names

    if TYPE_CHECKING:
        # Only the concrete estimator knows which arguments follow X (including whether y is required).
        def fit(self: _E, X: Any, *args: Any, **kwargs: Any) -> _E: ...

    def __sklearn_tags__(self) -> Tags:
        # Lazy: scikit-learn is not a runtime dependency.
        from sklearn.utils import (
            ClassifierTags, RegressorTags, Tags, TargetTags, TransformerTags,
        )
        kind = self._estimator_type
        required = self._requires_y
        if required is None:
            required = isinstance(self, (_Classifier, _Regressor))
        transformer = self._transformer
        if transformer is None:
            transformer = hasattr(self, "fit_transform")
        tags = Tags(
            estimator_type=kind,
            target_tags=TargetTags(required=required),
            transformer_tags=TransformerTags() if transformer else None,
            classifier_tags=ClassifierTags() if kind == "classifier" else None,
            regressor_tags=RegressorTags() if kind == "regressor" else None,
        )
        tags.input_tags.sparse = self._sparse_input
        tags.input_tags.pairwise = self._pairwise_input
        tags.input_tags.allow_nan = self._allow_nan
        tags.requires_fit = self._requires_fit
        return tags

    def _named_items(self, entries: Any) -> dict[str, Any]:
        # Malformed layouts are diagnosed at fit. Never expose an ambiguous
        # key that would read one slot and replace another.
        if not isinstance(entries, (list, tuple)):
            return {}
        items: dict[str, Any] = {}
        for entry in entries:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                return {}
            name = entry[0]
            if not isinstance(name, str) or "__" in name or name in items or name in self._params:
                return {}
            items[name] = entry[1]
        return items

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        out = {}
        for key in self._params:
            val = getattr(self, key)
            out[key] = val
            if not deep:
                continue
            if hasattr(val, "get_params"):
                for sub_k, sub_v in val.get_params(deep=True).items():
                    out[f"{key}__{sub_k}"] = sub_v
            elif key == self._named_collection:
                for name, est in self._named_items(val).items():
                    out[name] = est
                    if hasattr(est, "get_params"):
                        for sub_k, sub_v in est.get_params(deep=True).items():
                            out[f"{name}__{sub_k}"] = sub_v
        return out

    def set_params(self: _E, **params: Any) -> _E:
        if not params:
            return self
        # Install a replacement list before looking up any named member,
        # regardless of the order of keys in a search candidate.
        for key in self._params:
            if key in params:
                setattr(self, key, params.pop(key))
        if not params:
            return self
        collection = self._named_collection
        entries = getattr(self, collection) if collection is not None and collection in self._params else ()
        members = self._named_items(entries)
        replacements = {}
        nested: dict[str, dict[str, Any]] = {}
        for key, value in params.items():
            head, rest = _parameter_parts(key, members, self._params)
            if head not in members and head not in self._params:
                raise ValueError(f"Unknown parameter: {head}")
            if rest is not None:
                nested.setdefault(head, {})[rest] = value
            else:
                replacements[head] = value
        # Scan in declaration order once. Copy only the replaced slots,
        # retaining a ColumnTransformer's selectors and the caller's layout.
        if replacements and collection is not None:
            updated = list(entries)
            for i, entry in enumerate(entries):
                name = entry[0]
                if name in replacements:
                    slot = list(entry)
                    slot[1] = members[name] = replacements[name]
                    updated[i] = tuple(slot) if isinstance(entry, tuple) else slot
            setattr(self, collection, tuple(updated) if isinstance(entries, tuple) else updated)
        for head, sub_params in nested.items():
            target = members[head] if head in members else getattr(self, head)
            if not hasattr(target, "set_params"):
                raise ValueError(f"Parameter '{head}' does not support nested parameters")
            target.set_params(**sub_params)
        return self

    def _fitted(self) -> Any:
        if not hasattr(self, "_model"):
            raise _not_fitted()
        return self._model

    @staticmethod
    def _response_name(name: str) -> Callable[[_Response], _Response]:
        """Scorers look up a delegated method again by name to select the class column."""
        def expose(method: _Response) -> _Response:
            method.__name__ = name
            return method

        return expose

    def _checked_matrix(self, X: Any, width: int | None = None) -> Any:
        """Validate shape and dtype before conversion, retaining sparse storage."""
        x = X if hasattr(X, "tocsr") else np.asarray(X)
        _check_real(x)
        if x.ndim != 2:
            raise ValueError("Reshape your data into a matrix of samples by features")
        if not x.shape[0]:
            raise ValueError(f"{type(self).__name__} needs at least one sample")
        if not x.shape[1]:
            raise ValueError(f"Found 0 feature(s) (shape={x.shape}) while a minimum of 1 is required.")
        if width is not None and x.shape[1] != width:
            raise ValueError(f"X has {x.shape[1]} features, but {type(self).__name__} "
                             f"is expecting {width} features as input")
        return x

    def _checked_dense(self, X: Any, width: int | None = None) -> NDArray[np.float64]:
        if hasattr(X, "tocsr"):
            raise ValueError(f"{type(self).__name__} requires dense input; sparse matrices are unsupported")
        return _array(self._checked_matrix(X, width))

    def _store(self: _E, model: Any, x: Any) -> _E:
        self._model = model
        self.n_features_in_: int = x.shape[1]
        return self

    def _prefixed_names(self, input_features: ArrayLike | None, size: int) -> NDArray[np.object_]:
        """Check input width separately from the number of transformed columns."""
        if input_features is not None:
            _input_names(self.n_features_in_, input_features)
        prefix = type(self).__name__.lower()
        return np.asarray([f"{prefix}{i}" for i in range(size)], dtype=object)


class _Transformer(_Estimator):
    def fit_transform(self, X: Any, y: Any = None, **fit_params: Any) -> Any:
        return self.fit(X, y, **fit_params).transform(X)

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        return self._fitted().transform(_array(X))


def _names(model: _Transformer, input_features: ArrayLike | None, *,
           width: int | None = None) -> NDArray[np.object_]:
    model._fitted()
    fitted = getattr(model, "feature_names_in_", None)
    if fitted is not None:
        if input_features is not None and not np.array_equal(input_features, fitted):
            raise ValueError("input_features does not match feature_names_in_")
        return fitted.copy()
    return _input_names(model.n_features_in_ if width is None else width, input_features)


class _OneToOne(_Transformer):
    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Return one name per fitted column, using x0, x1, … by default."""
        return _names(self, input_features)


class _Regressor(_Estimator):
    _estimator_type = "regressor"

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        return self._fitted().predict(_array(X))

    def score(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        return metrics.r2_score(y, self.predict(X), sample_weight=sample_weight)


class _Classifier(_Estimator):
    _estimator_type = "classifier"

    @staticmethod
    def _labels(y: ArrayLike) -> tuple[NDArray[Any], NDArray[np.uintp]]:
        labels = _label_array(y)
        if labels.ndim != 1:
            raise ValueError("Expected one label per row")
        _check_real(labels)
        if not _valid_label_numbers(labels, discrete=True):
            raise ValueError("Expected finite, discrete class labels, not continuous or nonfinite values")
        classes, encoded = np.unique(labels, return_inverse=True)
        return classes, encoded.astype(np.uintp, copy=False)

    @staticmethod
    def _known_labels(y: ArrayLike, classes: NDArray[Any]) -> NDArray[np.uintp]:
        """Encode `y` against `classes`, which must be sorted as `_labels` returns them."""
        labels = _label_array(y)
        _check_real(labels)
        labels, classes = _label_pair(labels, classes)
        message = "Expected a vector of known labels"
        if labels.ndim != 1:
            raise ValueError(message)
        return _checked_positions(labels, classes, message).view(np.uintp)

    def _partial_classes(self, classes: ArrayLike | None, *, unique: bool = False) -> NDArray[Any]:
        """Validate a declaration without replacing a fitted vocabulary."""
        known = getattr(self, "_fitted_classes", getattr(self, "classes_", None))
        if classes is None:
            if known is None:
                raise ValueError("Supply classes for the first batch")
            return known
        declared, codes = self._labels(classes)
        if known is None:
            if unique and len(declared) != len(codes):
                raise ValueError("Declare each class only once")
            return declared
        if not _same_labels(declared, known):
            raise ValueError("Classes cannot change during partial_fit")
        return known

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        codes = self._fitted().predict(_array(X))
        classes: NDArray[Any] = getattr(self, "classes_")
        return classes[codes]

    def score(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        return metrics.accuracy_score(y, self.predict(X), sample_weight=sample_weight)
