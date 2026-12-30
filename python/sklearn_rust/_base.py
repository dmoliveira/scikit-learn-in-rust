"""Shared estimator conventions and dense input conversion."""
from __future__ import annotations

from collections.abc import Callable
import copy
from numbers import Integral, Number
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native, metrics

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
    """Preserve integer keys before splitting, sorting or comparing labels."""
    labels = np.asarray(y)
    if labels.ndim == 2 and labels.dtype.kind in "US" and isinstance(y, (list, tuple)):
        # An unrelated text output must not turn numeric keys into strings.
        raw = np.asarray(y, dtype=object)
        text = str if labels.dtype.kind == "U" else bytes
        if any(not isinstance(v, text) for v in raw.flat):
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


def _label_pair(a: NDArray[Any], b: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    """Keep comparisons and searches in a common, lossless label order."""
    if a.dtype.kind == b.dtype.kind:
        return a, b
    # A common dtype for signed and unsigned integers can be float64.
    # Boxing separately preserves the original integers even above 2**53.
    return a.astype(object, copy=False), b.astype(object, copy=False)


def _checked_positions(labels: NDArray[Any], classes: NDArray[Any], message: str) -> NDArray[np.intp]:
    """Check the actual insertion positions, including gaps in the vocabulary."""
    try:
        positions = np.searchsorted(classes, labels)
    except TypeError as exc:
        raise ValueError(message) from exc
    if np.any(positions == classes.size) or not np.array_equal(classes[positions], labels):
        raise ValueError(message)
    return positions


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


def _parallel_limit(n_jobs: int | np.integer[Any] | None, count: int) -> int:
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


def _feature_block(values: Any) -> Any:
    """Keep sparse branch results out of NumPy's scalar object conversion."""
    if not hasattr(values, "tocsr"):
        values = np.asarray(values)
    if values.ndim == 1:
        return values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError("Expected a vector or matrix from each transformer")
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


def _transform_names(name: str, step: Any, inputs: ArrayLike | None) -> NDArray[np.object_]:
    get_names = getattr(step, "get_feature_names_out", None)
    if get_names is None:
        raise AttributeError(f"Transformer {name} ({type(step).__name__}) does not provide get_feature_names_out")
    return get_names(inputs)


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


def _stack_blocks(blocks: list[Any], rows: int, *, sparse: bool | None = None) -> Any:
    """A union follows any sparse branch; a column transformer supplies its fitted policy."""
    if not blocks:
        return np.empty((rows, 0))
    if any(block.shape[0] != rows for block in blocks):
        raise ValueError("Expected one output row per sample from each transformer")
    if sparse is None:
        sparse = any(hasattr(block, "tocsr") for block in blocks)
    if sparse:
        from scipy.sparse import csr_matrix, hstack
        # Let SciPy preserve array semantics when a branch emits a sparse array.
        return hstack([block.tocsr() if hasattr(block, "tocsr") else csr_matrix(block)
                       for block in blocks], format="csr")
    return np.hstack([block.toarray() if hasattr(block, "tocsr") else block for block in blocks])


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
    offsets, indices = csr.indptr, csr.indices
    index_types = (np.int32, np.int64, np.uintp)
    # For smaller inputs, NumPy can stage the widened buffers cheaply.
    # Two million indices and offsets would stage another 16 MiB on 64-bit.
    if (offsets.size + indices.size < (1 << 21) or offsets.dtype not in index_types
            or indices.dtype not in index_types):
        offsets = offsets.astype(np.uintp, copy=False)
        indices = indices.astype(np.uintp, copy=False)
    return storage.csr(csr.shape, offsets, indices, csr.data)


def prepare_input(X: Any) -> Any:
    """Copy a finite dense or sparse matrix once into immutable Rust storage.

    Reuse the result for LogisticRegression fitting and prediction, Ridge
    prediction, and MultinomialNB, BernoulliNB or ComplementNB calls. The
    result exposes ``shape`` but does not support indexing or transformation.
    It retains a full float64 copy until released. Rebuild it after edits to X.
    """
    if hasattr(X, "tocsr"):
        _check_real(X)
        x = X
    else:
        x = _real_array(X)
        if not np.isfinite(x).all():
            raise ValueError("Expected finite features")
    if x.ndim != 2 or not all(x.shape):
        raise ValueError("Expected a nonempty feature matrix")
    return _features(x)


def _prepared_input(X: Any, width: int | None = None) -> Any:
    if not all(X.shape):
        raise ValueError("Expected a nonempty feature matrix")
    if width is not None and X.shape[1] != width:
        raise ValueError(f"X has {X.shape[1]} features, expected {width}")
    return X


def _estimator_type_of(estimator: Any) -> str | None:
    """Estimator type of a wrapped estimator from this package or scikit-learn."""
    if isinstance(estimator, _Estimator) or not hasattr(estimator, "__sklearn_tags__"):
        return getattr(estimator, "_estimator_type", None)
    return estimator.__sklearn_tags__().estimator_type


def _pairwise_input_of(estimator: Any) -> bool:
    """Check how to slice a fold without importing scikit-learn for native fits."""
    if isinstance(estimator, _Estimator):
        return estimator._pairwise_input
    if not hasattr(estimator, "__sklearn_tags__"):
        return False
    return estimator.__sklearn_tags__().input_tags.pairwise


def _tags_of(estimator: Any) -> Tags:
    from sklearn.utils import get_tags
    return get_tags(estimator)


def _fresh_estimator(estimator: Any) -> Any:
    """Clone configuration without trying to pickle fitted native state."""
    # Pipeline steps and ensemble members are themselves estimator templates.
    if type(estimator) in (tuple, list):
        return type(estimator)(_fresh_estimator(item) for item in estimator)
    if type(estimator) is dict:
        return {key: _fresh_estimator(value) for key, value in estimator.items()}
    if hasattr(estimator, "__sklearn_clone__"):
        return estimator.__sklearn_clone__()
    if isinstance(estimator, _Estimator):
        fresh = type(estimator)(**_fresh_estimator(estimator.get_params(deep=False)))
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
    _target_multi_output: bool = False
    _target_single_output: bool = True
    _target_positive_only: bool = False
    _requires_fit: bool = True
    _transformer: bool | None = None
    _sparse_input: bool = False
    _positive_input: bool = False
    _pairwise_input: bool = False
    _allow_nan: bool = False
    _params: tuple[str, ...] = ()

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
            target_tags=TargetTags(
                required=required,
                multi_output=self._target_multi_output,
                single_output=self._target_single_output,
                positive_only=self._target_positive_only,
            ),
            transformer_tags=TransformerTags() if transformer else None,
            classifier_tags=ClassifierTags() if kind == "classifier" else None,
            regressor_tags=RegressorTags() if kind == "regressor" else None,
        )
        tags.input_tags.sparse = self._sparse_input
        tags.input_tags.positive_only = self._positive_input
        tags.input_tags.pairwise = self._pairwise_input
        tags.input_tags.allow_nan = self._allow_nan
        tags.requires_fit = self._requires_fit
        return tags

    @staticmethod
    def _named_items(val: Any) -> list[tuple[str, Any]] | None:
        if not isinstance(val, (list, tuple)):
            return None
        items = []
        for entry in val:
            if isinstance(entry, tuple) and len(entry) >= 2 and isinstance(entry[0], str):
                items.append((entry[0], entry[1]))
            else:
                return None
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
            elif (items := self._named_items(val)) is not None:
                for name, est in items:
                    out[name] = est
                    if hasattr(est, "get_params"):
                        for sub_k, sub_v in est.get_params(deep=True).items():
                            out[f"{name}__{sub_k}"] = sub_v
        return out

    def _replace_named(self, target_name: str, new_est: Any) -> bool:
        for key in self._params:
            val = getattr(self, key)
            if (items := self._named_items(val)) is not None:
                for idx, (name, _) in enumerate(items):
                    if name == target_name:
                        updated = list(val)
                        entry = list(updated[idx])
                        entry[1] = new_est
                        updated[idx] = tuple(entry)
                        setattr(self, key, tuple(updated) if isinstance(val, tuple) else updated)
                        return True
        return False

    def _resolve_named(self, target_name: str) -> Any:
        if target_name in self._params:
            return getattr(self, target_name)
        for key in self._params:
            val = getattr(self, key)
            if (items := self._named_items(val)) is not None:
                for name, est in items:
                    if name == target_name:
                        return est
        raise ValueError(f"Unknown parameter: {target_name}")

    def set_params(self: _E, **params: Any) -> _E:
        if not params:
            return self
        # Install a replacement list before looking up any named member,
        # regardless of the order of keys in a search candidate.
        for key in self._params:
            if key in params:
                setattr(self, key, params.pop(key))
        nested: dict[str, dict[str, Any]] = {}
        for key, value in params.items():
            if "__" in key:
                head, _, rest = key.partition("__")
                nested.setdefault(head, {})[rest] = value
            elif not self._replace_named(key, value):
                raise ValueError(f"Unknown parameter: {key}")
        for head, sub_params in nested.items():
            target = self._resolve_named(head)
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

    def _numeric_rows(self, X: Any, width: int | None = None) -> Any:
        """Indexable features for an inner estimator, including sparse row subsets."""
        x = self._checked_matrix(X, width)
        return _csr_rows(x) if hasattr(x, "tocsr") else _array(x)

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

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        codes = self._fitted().predict(_array(X))
        classes: NDArray[Any] = getattr(self, "classes_")
        return classes[codes]

    def score(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        return metrics.accuracy_score(y, self.predict(X), sample_weight=sample_weight)

    @staticmethod
    def _score_outputs(y: ArrayLike, actual: NDArray[Any], sample_weight: ArrayLike | None) -> float:
        """One label per row or exact matches across all indicator columns."""
        target = _label_array(y)
        if actual.ndim == 1:
            if target.ndim == 2 and target.shape[1] == 1:
                target = target[:, 0]
            return metrics.accuracy_score(target, actual, sample_weight=sample_weight)
        if target.shape != actual.shape:
            raise ValueError("Expected one label per sample and output")
        for values in (target, actual):
            if (values.dtype.kind not in "biuf" or not _valid_label_numbers(values, discrete=True)
                    or np.unique(values).size > 2):
                raise ValueError("multiclass-multioutput is not supported")
        target, actual = _label_pair(target, actual)
        matches = np.all(target == actual, axis=1)
        return metrics.accuracy_score(np.ones_like(matches), matches, sample_weight=sample_weight)
