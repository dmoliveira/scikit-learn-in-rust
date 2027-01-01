"""Linear and kernel projections fitted with Rust spectral solvers."""
from numbers import Real
from sys import float_info
from typing import TYPE_CHECKING, Any, Callable, Generic, Literal, TypeVar
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _array, _features, _integer, _not_fitted, _seed, _Transformer
from ._row_types import _Rows, _SparseRows

_PCA = TypeVar("_PCA", bound="PCA")
_Incremental = TypeVar("_Incremental", bound="IncrementalPCA")
_Kernel = TypeVar("_Kernel", bound="KernelPCA")
_SVD = TypeVar("_SVD", bound="TruncatedSVD")
_FastICA = TypeVar("_FastICA", bound="FastICA")
_Factor = TypeVar("_Factor", bound="FactorAnalysis")
_SparsePCA = TypeVar("_SparsePCA", bound="SparsePCA")
_MiniSparsePCA = TypeVar("_MiniSparsePCA", bound="MiniBatchSparsePCA")
_SparseCoder = TypeVar("_SparseCoder", bound="SparseCoder")
_DictLearning = TypeVar("_DictLearning", bound="DictionaryLearning")
_MiniDict = TypeVar("_MiniDict", bound="MiniBatchDictionaryLearning")
_RandomState = int | np.integer[Any] | np.random.RandomState | None
_Contrast = Callable[..., tuple[ArrayLike, ArrayLike]]
_CodingAlgorithm = Literal["omp", "lars", "lasso_lars", "lasso_cd", "threshold"]


_SparseOutput = NDArray[np.float32] | NDArray[np.float64]
_Coordinates = TypeVar("_Coordinates", bound=_SparseOutput)


class _ComponentNames(_Transformer, Generic[_Coordinates]):
    components_: _Coordinates

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        self._fitted()
        return self._prefixed_names(input_features, len(self.components_))


class _Latent(_ComponentNames[_Coordinates]):
    _single = False

    def transform(self, X: _Rows) -> _Coordinates:  # type: ignore[override]
        model = self._fitted()
        rows: Any = X if hasattr(X, "dtype") else np.asarray(X)
        result = model.transform(_features(rows))
        return result.astype(np.float32) if self._single and rows.dtype == np.float32 else result

    def inverse_transform(self, X: ArrayLike) -> _Coordinates:
        model = self._fitted()
        rows = np.asarray(X)
        result = model.inverse(_array(rows))
        return result.astype(np.float32) if self._single and rows.dtype == np.float32 else result

    if TYPE_CHECKING:
        # Latent fits accept dense inputs and no additional fit parameters.
        def fit_transform(self, X: ArrayLike, y: object = None) -> _Coordinates: ...  # type: ignore[override]

    def _training_data(self, X):
        if hasattr(X, "tocsr"):
            raise ValueError("Latent model fitting requires dense observations")
        x = _array(X)
        if x.ndim != 2 or not x.size:
            raise ValueError("Expected a nonempty matrix")
        return x

    def _finish(self, model, x, single=False):
        attrs = model.attributes()
        if not attrs["converged_"]:
            warnings.warn(f"{type(self).__name__} did not converge", RuntimeWarning)
        if single:
            for key in ("components_", "mixing_", "mean_", "whitening_"):
                if key in attrs:
                    attrs[key] = attrs[key].astype(np.float32)
        self._single = single
        for name in ("mean_", "whitening_"):
            self.__dict__.pop(name, None)
        self.__dict__.update(attrs)
        return self._store(model, x)


def _ica_contrast(fun, args, algorithm):
    def evaluate(projected):
        # Rust always passes directions by samples. scikit-learn gives a
        # deflation callable one direction as a vector, even for the first step.
        deflate = algorithm == "deflation"
        x = projected[0] if deflate else projected
        values, derivative = fun(x, **args)
        values = np.asarray(values, dtype=np.float64)
        derivative = np.asarray(derivative, dtype=np.float64)
        if values.shape != x.shape:
            raise ValueError("Expected ICA contrast values with the same shape as the input")
        if deflate:
            # Accept either the mean or the per-sample derivatives that
            # the reference deflation update averages itself.
            if derivative.shape not in ((), (1,), x.shape):
                raise ValueError("Expected a mean ICA contrast derivative or one per sample")
            return values[None, :], np.array([derivative.mean()])
        if derivative.ndim != 1:
            raise ValueError("Expected one mean ICA contrast derivative per component")
        return values, derivative

    return evaluate


class FastICA(_Latent[_SparseOutput]):
    """Separate independent sources by symmetric or deflationary fixed-point updates.

    A callable ``fun(x, **fun_args)`` returns the contrast values and the
    derivative averaged over the last axis. ``x`` holds one row per component
    in parallel mode and a single vector in deflation mode.
    """
    _params = ("n_components", "algorithm", "whiten", "fun", "fun_args", "max_iter",
               "tol", "w_init", "whiten_solver", "random_state")
    mixing_: _SparseOutput
    mean_: _SparseOutput
    whitening_: _SparseOutput
    n_iter_: int
    converged_: bool

    def __init__(self, n_components: int | np.integer[Any] | None = None, *,
                 algorithm: Literal["parallel", "deflation"] = "parallel",
                 whiten: Literal["unit-variance", "arbitrary-variance", False] = "unit-variance",
                 fun: Literal["logcosh", "exp", "cube"] | _Contrast = "logcosh",
                 fun_args: dict[str, Any] | None = None, max_iter: int | np.integer[Any] = 200,
                 tol: float = 1e-4, w_init: ArrayLike | None = None,
                 whiten_solver: Literal["svd", "eigh"] = "svd", random_state: _RandomState = None) -> None:
        self.n_components, self.algorithm, self.whiten = n_components, algorithm, whiten
        self.fun, self.fun_args = fun, fun_args
        self.max_iter, self.tol, self.w_init = max_iter, tol, w_init
        self.whiten_solver, self.random_state = whiten_solver, random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def fit(self: _FastICA, X: ArrayLike, y: object = None) -> _FastICA:
        rows: Any = X if hasattr(X, "dtype") else np.asarray(X)
        single = rows.dtype == np.float32
        x = self._training_data(rows)
        k = None if self.n_components is None else _integer(self.n_components, "n_components", 1)
        if self.whiten is False:
            k = None
        elif self.whiten not in ("unit-variance", "arbitrary-variance"):
            raise ValueError("Expected whiten='unit-variance', 'arbitrary-variance' or False")
        args = {} if self.fun_args is None else self.fun_args
        if not isinstance(args, dict) or not 1 <= args.get("alpha", 1.) <= 2:
            raise ValueError("Expected fun_args with alpha in [1, 2]")
        fun = _ica_contrast(self.fun, args, self.algorithm) if callable(self.fun) else self.fun
        init = None if self.w_init is None else _array(self.w_init)
        settings = (k, _integer(self.max_iter, "max_iter", 1), self.tol, _seed(self.random_state))
        opts = (self.algorithm, self.whiten or None, fun, args.get("alpha", 1.), self.whiten_solver)
        return self._finish(_native.Latent.ica(x, settings, opts, init, single), x, single)


class FactorAnalysis(_Latent[NDArray[np.float64]]):
    """Gaussian latent variables, feature-specific noise and optional orthogonal rotation."""
    _params = ("n_components", "tol", "max_iter", "noise_variance_init", "svd_method",
               "iterated_power", "rotation", "random_state")
    mean_: NDArray[np.float64]
    noise_variance_: NDArray[np.float64]
    loglike_: list[float]
    n_iter_: int
    converged_: bool

    def __init__(self, n_components: int | np.integer[Any] | None = None, *, tol: float = 1e-2,
                 max_iter: int | np.integer[Any] = 1000, noise_variance_init: ArrayLike | None = None,
                 svd_method: Literal["randomized", "lapack"] = "randomized",
                 iterated_power: int | np.integer[Any] = 3,
                 rotation: Literal["varimax", "quartimax"] | None = None,
                 random_state: _RandomState = 0) -> None:
        self.n_components, self.tol, self.max_iter = n_components, tol, max_iter
        self.noise_variance_init, self.svd_method = noise_variance_init, svd_method
        self.iterated_power, self.rotation, self.random_state = iterated_power, rotation, random_state

    def fit(self: _Factor, X: ArrayLike, y: object = None) -> _Factor:
        x = self._training_data(X)
        k = None if self.n_components is None else _integer(self.n_components, "n_components", 0)
        noise = None if self.noise_variance_init is None else _array(self.noise_variance_init)
        settings = (k, _integer(self.max_iter, "max_iter", 1), self.tol, _seed(self.random_state))
        opts = (self.svd_method, _integer(self.iterated_power, "iterated_power", 0), self.rotation)
        return self._finish(_native.Latent.factor(x, settings, opts, noise), x)

    def get_covariance(self) -> NDArray[np.float64]:
        return self._fitted().covariance(False)

    def get_precision(self) -> NDArray[np.float64]:
        return self._fitted().covariance(True)

    def score_samples(self, X: ArrayLike) -> NDArray[np.float64]:
        return self._fitted().score_samples(_array(X))

    def score(self, X: ArrayLike, y: object = None) -> float:
        return float(self.score_samples(X).mean())


def _dictionary_options(model, method, left, right):
    k = model.n_components
    settings = (None if k is None else _integer(k, "n_components", 1), model.alpha,
                _integer(model.max_iter, "max_iter", 0), model.tol, method, _seed(model.random_state))
    if (left is None) != (right is None):
        raise ValueError("Supply both initial factors together")
    return settings, None if left is None else (_array(left), _array(right))


class _DictionaryOutput(_Transformer):
    transform_algorithm: _CodingAlgorithm
    split_sign: bool

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def _codes(self, result, rows, atoms):
        if self.split_sign:
            return result
        if self.transform_algorithm == "omp":
            single = rows.dtype == np.float32
        elif self.transform_algorithm in ("lars", "lasso_lars"):
            single = atoms.dtype == np.float32
        else:
            single = np.result_type(rows.dtype, atoms.dtype) == np.float32
        return result.astype(np.float32) if single else result


class _Coding(_DictionaryOutput):
    _params: tuple[str, ...] = (
        "transform_algorithm", "transform_n_nonzero_coefs", "transform_alpha",
        "split_sign", "positive_code", "transform_max_iter",
    )
    split_sign: bool

    def _options(self):
        budget = self.transform_n_nonzero_coefs
        if budget is not None:
            budget = _integer(budget, "transform_n_nonzero_coefs", 1)
        alpha = self.transform_alpha if self.transform_alpha is not None else getattr(self, "alpha", None)
        return (self.transform_algorithm, budget, alpha, self.split_sign, self.positive_code,
                _integer(self.transform_max_iter, "transform_max_iter", 1))

    def _atoms(self):
        if not hasattr(self, "components_"):
            raise _not_fitted()
        return self.components_

    def transform(self, X: ArrayLike, y: object = None) -> _SparseOutput:  # type: ignore[override]
        rows, atoms = np.asarray(X), self._atoms()
        result = _native.sparse_code(_array(rows), _array(atoms), self._options(), False)
        return self._codes(result, rows, atoms)

    def inverse_transform(self, X: ArrayLike) -> _SparseOutput:
        rows, atoms = np.asarray(X), self._atoms()
        result = _native.sparse_code(_array(rows), _array(atoms), self._options(), True)
        return result.astype(np.float32) if np.result_type(rows.dtype, atoms.dtype) == np.float32 else result

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        # A fixed dictionary can transform before fit, but input names require a fitted width.
        if not hasattr(self, "n_features_in_"):
            raise _not_fitted()
        count = len(self._atoms()) * (2 if self.split_sign else 1)
        return self._prefixed_names(input_features, count)


class SparseCoder(_Coding):
    """Encode rows against a fixed dictionary; no fitting is required."""
    _requires_fit = False
    _params = ("dictionary",) + _Coding._params
    n_components_: int

    if TYPE_CHECKING:
        # Fitting accepts dense inputs and no additional fit parameters.
        def fit_transform(self, X: ArrayLike, y: object = None) -> _SparseOutput: ...  # type: ignore[override]

    def __init__(self, dictionary: ArrayLike, *, transform_algorithm: _CodingAlgorithm = "omp",
                 transform_n_nonzero_coefs: int | np.integer[Any] | None = None,
                 transform_alpha: float | None = None, split_sign: bool = False, positive_code: bool = False,
                 transform_max_iter: int | np.integer[Any] = 1000) -> None:
        self.dictionary = dictionary
        self.transform_algorithm, self.transform_alpha = transform_algorithm, transform_alpha
        self.transform_n_nonzero_coefs = transform_n_nonzero_coefs
        self.split_sign, self.positive_code = split_sign, positive_code
        self.transform_max_iter = transform_max_iter

    def _atoms(self):
        atoms = np.asarray(self.dictionary)
        return atoms if atoms.dtype == np.float32 else _array(atoms)

    def fit(self: _SparseCoder, X: ArrayLike, y: object = None) -> _SparseCoder:
        x, d = _array(X), self._atoms()
        if (x.ndim != 2 or d.ndim != 2 or not x.size or not d.size or x.shape[1] != d.shape[1]
                or not np.isfinite(x).all() or not np.isfinite(d).all()):
            raise ValueError("Expected finite observations and atoms with matching widths")
        self.n_features_in_, self.n_components_ = x.shape[1], d.shape[0]
        return self


class DictionaryLearning(_Coding):
    """Alternate L1 coding and constrained updates to a learned dictionary."""
    _params = ("n_components", "alpha", "max_iter", "tol", "fit_algorithm", "code_init",
               "dict_init", "random_state", "positive_dict") + _Coding._params
    components_: _SparseOutput
    error_: list[float]
    n_iter_: int

    def __init__(self, n_components: int | np.integer[Any] | None = None, *, alpha: float = 1.,
                 max_iter: int | np.integer[Any] = 1000, tol: float = 1e-8,
                 fit_algorithm: Literal["lars", "cd"] = "lars",
                 transform_algorithm: _CodingAlgorithm = "omp",
                 transform_n_nonzero_coefs: int | np.integer[Any] | None = None,
                 transform_alpha: float | None = None, code_init: ArrayLike | None = None,
                 dict_init: ArrayLike | None = None, split_sign: bool = False,
                 random_state: _RandomState = None, positive_code: bool = False, positive_dict: bool = False,
                 transform_max_iter: int | np.integer[Any] = 1000) -> None:
        self.n_components, self.alpha, self.max_iter, self.tol = n_components, alpha, max_iter, tol
        self.fit_algorithm, self.transform_algorithm = fit_algorithm, transform_algorithm
        self.transform_n_nonzero_coefs, self.transform_alpha = transform_n_nonzero_coefs, transform_alpha
        self.code_init, self.dict_init = code_init, dict_init
        self.split_sign, self.random_state = split_sign, random_state
        self.positive_code, self.positive_dict = positive_code, positive_dict
        self.transform_max_iter = transform_max_iter

    def fit_transform(self, X: ArrayLike, y: object = None) -> _SparseOutput:  # type: ignore[override]
        rows = np.asarray(X)
        x = _array(rows)
        single = rows.dtype == np.float32
        settings, pair = _dictionary_options(self, self.fit_algorithm, self.code_init, self.dict_init)
        atoms, z, errors = _native.learn_dictionary(
            x, settings, self._options(), self.positive_dict, pair, single)
        if single:
            atoms, z = atoms.astype(np.float32), z.astype(np.float32)
        self.components_, self.error_ = atoms, errors
        self.n_features_in_, self.n_iter_ = x.shape[1], len(self.error_)
        return z

    def fit(self: _DictLearning, X: ArrayLike, y: object = None) -> _DictLearning:
        self.fit_transform(X)
        return self


class _SparseScores(_Transformer):
    components_: _SparseOutput
    mean_: _SparseOutput
    _single = False

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def _store_axes(self, model, x, attrs, single):
        if single:
            for key in ("components_", "mean_"):
                attrs[key] = attrs[key].astype(np.float32)
        self.__dict__.update(attrs)
        self._single = single
        return self._store(model, x)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        self._fitted()
        return self._prefixed_names(input_features, len(self.components_))

    def transform(self, X: _Rows) -> _SparseOutput:  # type: ignore[override]
        scores = self._fitted().transform(_features(X))
        return scores.astype(np.float32) if self._single else scores

    def inverse_transform(self, X: ArrayLike) -> _SparseOutput:
        model = self._fitted()
        rows = np.asarray(X)
        result = model.inverse(_array(rows))
        single = self._single and np.result_type(rows.dtype, np.float32) == np.float32
        return result.astype(np.float32) if single else result


class SparsePCA(_SparseScores):
    """Learn sparse loadings and project new rows with a cached ridge encoder."""
    _params = ("n_components", "alpha", "ridge_alpha", "max_iter", "tol", "method",
               "U_init", "V_init", "random_state")
    error_: list[float]
    n_iter_: int
    n_components_: int

    if TYPE_CHECKING:
        # Fitting requires dense inputs and accepts no additional fit parameters.
        def fit_transform(self, X: ArrayLike, y: object = None) -> _SparseOutput: ...  # type: ignore[override]

    def __init__(self, n_components: int | np.integer[Any] | None = None, *, alpha: float = 1.,
                 ridge_alpha: float = .01, max_iter: int | np.integer[Any] = 1000, tol: float = 1e-8,
                 method: Literal["lars", "cd"] = "lars", U_init: ArrayLike | None = None,
                 V_init: ArrayLike | None = None, random_state: _RandomState = None) -> None:
        self.n_components, self.alpha, self.ridge_alpha = n_components, alpha, ridge_alpha
        self.max_iter, self.tol, self.method = max_iter, tol, method
        self.U_init, self.V_init, self.random_state = U_init, V_init, random_state

    def fit(self: _SparsePCA, X: ArrayLike, y: object = None) -> _SparsePCA:
        rows = np.asarray(X)
        x = _array(rows)
        single = rows.dtype == np.float32
        settings, pair = _dictionary_options(self, self.method, self.U_init, self.V_init)
        model = _native.SparseAxes(x, settings, self.ridge_alpha, pair, single)
        return self._store_axes(model, x, model.attributes(), single)


def _batch_shuffle(value: bool) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("shuffle must be a boolean")
    return bool(value)


class MiniBatchDictionaryLearning(_DictionaryOutput):
    """Train from seeded samples or a copy of the supplied ``dict_init``.

    Set ``shuffle=False`` for input order. Extra initial atoms are ignored;
    missing atoms start at zero and unused atoms are resampled from the batch.

    Training defaults to LARS. ``positive_dict`` restricts atoms, and
    ``positive_code`` restricts training and query codes. Positive codes
    require ``fit_algorithm="cd"`` and a compatible transform such as
    ``transform_algorithm="lasso_cd"``.
    Coding new rows defaults to orthogonal matching pursuit. Select
    ``transform_algorithm="lasso_cd"`` to use the previous coordinate descent
    behavior with the fitted penalty.
    ``split_sign`` returns the positive part followed by the negative magnitude.
    Set ``tol=0`` and ``max_no_improvement=None`` to run every epoch.
    ``n_steps_`` counts batch updates and ``n_iter_`` includes partial epochs.
    """
    _params = ("n_components", "alpha", "batch_size", "max_iter", "shuffle", "dict_init", "random_state",
               "tol", "max_no_improvement",
               "transform_algorithm", "transform_n_nonzero_coefs", "transform_alpha",
               "transform_max_iter", "split_sign", "fit_algorithm", "positive_dict", "positive_code")
    fit_algorithm: Literal["cd", "lars"] = "cd"
    tol: float = 0.
    max_no_improvement: int | np.integer[Any] | None = None
    n_steps_: int
    n_iter_: int
    positive_dict = False
    positive_code = False
    shuffle = True
    dict_init: ArrayLike | None = None
    components_: _SparseOutput
    transform_algorithm: _CodingAlgorithm = "lasso_cd"  # Instances predating this option.
    transform_n_nonzero_coefs: int | np.integer[Any] | None = None
    transform_alpha: float | None = None
    transform_max_iter: int | np.integer[Any] = 1000
    split_sign = False
    n_components_: int

    if TYPE_CHECKING:
        # Fitting accepts dense inputs and no additional fit parameters.
        def fit_transform(self, X: ArrayLike, y: object = None) -> _SparseOutput: ...  # type: ignore[override]

    def __init__(self, n_components: int | np.integer[Any] | None = None, *, alpha: float = 1.0,
                 batch_size: int | np.integer[Any] = 256, max_iter: int | np.integer[Any] = 1000,
                 shuffle: bool = True, dict_init: ArrayLike | None = None,
                 tol: float = 1e-3, max_no_improvement: int | np.integer[Any] | None = 10,
                 fit_algorithm: Literal["cd", "lars"] = "lars", positive_dict: bool = False,
                 positive_code: bool = False,
                 transform_algorithm: _CodingAlgorithm = "omp",
                 transform_n_nonzero_coefs: int | np.integer[Any] | None = None,
                 transform_alpha: float | None = None, split_sign: bool = False,
                 transform_max_iter: int | np.integer[Any] = 1000,
                 random_state: _RandomState = None) -> None:
        self.n_components = n_components
        self.alpha = alpha
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.shuffle = shuffle
        self.dict_init = dict_init
        self.tol, self.max_no_improvement = tol, max_no_improvement
        self.fit_algorithm = fit_algorithm
        self.positive_dict = positive_dict
        self.positive_code = positive_code
        self.transform_algorithm = transform_algorithm
        self.transform_n_nonzero_coefs = transform_n_nonzero_coefs
        self.transform_alpha = transform_alpha
        self.transform_max_iter = transform_max_iter
        self.split_sign = split_sign
        self.random_state = random_state

    def fit(self: _MiniDict, X: ArrayLike, y: object = None) -> _MiniDict:
        rows = np.asarray(X)
        x = _array(rows)
        single = rows.dtype == np.float32
        k = x.shape[1] if self.n_components is None else _integer(self.n_components, "n_components", 1)
        shuffle = _batch_shuffle(self.shuffle)
        initial = None if self.dict_init is None else _array(self.dict_init)
        if initial is not None and (initial.ndim != 2 or not initial.size or x.ndim != 2
                                    or initial.shape[1] != x.shape[1] or not np.isfinite(initial).all()):
            raise ValueError("dict_init must contain finite rows matching the feature count")
        patience = (None if self.max_no_improvement is None else
                    _integer(self.max_no_improvement, "max_no_improvement", 0))
        model = _native.MiniBatchDict(
            x, k, float(self.alpha), _integer(self.batch_size, "batch_size", 1),
            _integer(self.max_iter, "max_iter", 1), _seed(self.random_state), shuffle, initial,
            (self.fit_algorithm, self.positive_code, self.positive_dict), single, (self.tol, patience)
        )
        atoms = model.components()
        self.n_steps_, self.n_iter_ = model.progress()
        self.components_ = atoms.astype(np.float32) if single else atoms
        self.n_components_ = len(self.components_)
        return self._store(model, x)

    def transform(self, X: ArrayLike) -> _SparseOutput:  # type: ignore[override]
        model = self._fitted()
        budget = self.transform_n_nonzero_coefs
        if budget is not None:
            budget = _integer(budget, "transform_n_nonzero_coefs", 1)
        options = (self.transform_algorithm, budget, self.transform_alpha, self.split_sign, self.positive_code,
                   _integer(self.transform_max_iter, "transform_max_iter", 1))
        rows = np.asarray(X)
        return self._codes(model.transform(_array(rows), options), rows, self.components_)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        self._fitted()
        return self._prefixed_names(input_features, self.n_components_ * (2 if self.split_sign else 1))

    def inverse_transform(self, X: ArrayLike) -> _SparseOutput:
        rows = np.asarray(X)
        result = self._fitted().inverse(_array(rows), self.split_sign)
        single = np.result_type(rows.dtype, self.components_.dtype) == np.float32
        return result.astype(np.float32) if single else result


class MiniBatchSparsePCA(_SparseScores):
    """Learn sparse loadings in batches and cache a ridge encoder for new rows.

    ``ridge_alpha`` regularizes scores only. Set it to zero for minimum-norm scores.
    ``shuffle=False`` visits features in input order after seeded initialization.
    ``method`` selects LARS or coordinate descent for training and loadings.
    ``tol`` and ``max_no_improvement`` monitor updates over batches of
    features. Set them to zero and None respectively to run all epochs.
    """
    _params = ("n_components", "alpha", "ridge_alpha", "batch_size", "max_iter", "shuffle", "method",
               "random_state", "tol", "max_no_improvement")
    tol: float = 0.
    max_no_improvement: int | np.integer[Any] | None = None
    n_iter_: int
    method: Literal["lars", "cd"] = "cd"  # Instances predating this option.
    shuffle = True
    n_components_: int

    if TYPE_CHECKING:
        # Fitting requires dense inputs and accepts no additional fit parameters.
        def fit_transform(self, X: ArrayLike, y: object = None) -> _SparseOutput: ...  # type: ignore[override]

    def __init__(self, n_components: int | np.integer[Any] | None = None, *, alpha: float = 1.0,
                 ridge_alpha: float = .01,
                 batch_size: int | np.integer[Any] = 3, max_iter: int | np.integer[Any] = 1000,
                 shuffle: bool = True, method: Literal["lars", "cd"] = "lars",
                 tol: float = 1e-3, max_no_improvement: int | np.integer[Any] | None = 10,
                 random_state: _RandomState = None) -> None:
        self.tol, self.max_no_improvement = tol, max_no_improvement
        self.n_components = n_components
        self.alpha = alpha
        self.ridge_alpha = ridge_alpha
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.shuffle = shuffle
        self.method = method
        self.random_state = random_state

    def fit(self: _MiniSparsePCA, X: ArrayLike, y: object = None) -> _MiniSparsePCA:
        rows = np.asarray(X)
        x = _array(rows)
        single = rows.dtype == np.float32
        k = x.shape[1] if self.n_components is None else _integer(self.n_components, "n_components", 1)
        shuffle = _batch_shuffle(self.shuffle)
        patience = (None if self.max_no_improvement is None else
                    _integer(self.max_no_improvement, "max_no_improvement", 0))
        settings = (k, float(self.alpha), _integer(self.batch_size, "batch_size", 1),
                    _integer(self.max_iter, "max_iter", 1), _seed(self.random_state))
        model, epochs = _native.MiniBatchSparseAxes.fit(
            x, settings, self.ridge_alpha, shuffle, self.method, single, (self.tol, patience)
        )
        components = model.components()
        attrs = dict(components_=components, mean_=model.mean(), n_components_=len(components), n_iter_=epochs)
        return self._store_axes(model, x, attrs, single)


class LatentDirichletAllocation(_ComponentNames[_SparseOutput]):
    """Variational Bayes topics for dense and sparse document counts."""
    _single = False
    exp_dirichlet_component_: _SparseOutput
    _positive_input = True
    _sparse_input = True
    _params = ("n_components", "doc_topic_prior", "topic_word_prior", "learning_method",
               "learning_decay", "learning_offset", "max_iter", "batch_size", "evaluate_every",
               "total_samples", "perp_tol", "mean_change_tol", "max_doc_update_iter", "random_state")

    def __init__(self, n_components=10, *, doc_topic_prior=None, topic_word_prior=None,
                 learning_method="batch", learning_decay=.7, learning_offset=10.,
                 max_iter=10, batch_size=128, evaluate_every=-1, total_samples=1e6,
                 perp_tol=.1, mean_change_tol=1e-3, max_doc_update_iter=100, random_state=None):
        self.n_components, self.learning_method = n_components, learning_method
        self.doc_topic_prior, self.topic_word_prior = doc_topic_prior, topic_word_prior
        self.learning_decay, self.learning_offset = learning_decay, learning_offset
        self.max_iter, self.batch_size = max_iter, batch_size
        self.evaluate_every, self.total_samples = evaluate_every, total_samples
        self.perp_tol, self.mean_change_tol = perp_tol, mean_change_tol
        self.max_doc_update_iter, self.random_state = max_doc_update_iter, random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float32", "float64"]
        return tags

    def _train(self, X, partial):
        rows = X if hasattr(X, "dtype") else np.asarray(X)
        x = _features(rows)
        model = getattr(self, "_model", None) if partial else None
        # Initialization is the only draw from a supplied RandomState.
        seed = 0 if model is not None and (
            self.random_state is None or isinstance(self.random_state, np.random.RandomState)
        ) else _seed(self.random_state)
        priors = (_integer(self.n_components, "n_components", 1), self.doc_topic_prior,
                  self.topic_word_prior, seed)
        schedule = (self.learning_method, self.learning_decay, self.learning_offset,
                    _integer(self.batch_size, "batch_size", 1), self.total_samples)
        every = _integer(self.evaluate_every, "evaluate_every", -2**63)
        stopping = (_integer(self.max_iter, "max_iter", 0), every if every > 0 else None,
                    self.perp_tol, self.mean_change_tol,
                    _integer(self.max_doc_update_iter, "max_doc_update_iter", 0))
        if model is not None:
            single = self._single
            model.update(x, priors, schedule, stopping, single)
        else:
            single = rows.dtype == np.float32
            model = _native.Topics(x, priors, schedule, stopping, partial, single)
        attrs = model.attributes()
        if single:
            for key in ("components_", "exp_dirichlet_component_"):
                attrs[key] = attrs[key].astype(np.float32)
        self._single = single
        self.__dict__.pop("bound_", None)
        self.__dict__.update(attrs)
        self._store(model, x)
        return x

    def fit(self, X, y=None):
        self._train(X, False)
        return self

    def partial_fit(self, X, y=None):
        self._train(X, True)
        return self

    def _documents(self, model, x, normalize):
        result = model.transform(x, normalize)
        return result.astype(np.float32) if self._single else result

    def transform(self, X, *, normalize=True):
        return self._documents(self._fitted(), _features(X), normalize)

    def fit_transform(self, X, y=None, *, normalize=True):
        x = self._train(X, False)
        return self._documents(self._model, x, normalize)

    def score(self, X, y=None):
        return self._fitted().score(_features(X))

    def perplexity(self, X, sub_sampling=False):
        return self._fitted().perplexity(_features(X), sub_sampling)


class _Nmf(_Transformer):
    components_: _SparseOutput
    _single = False
    _online = False

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        self._fitted()
        return self._prefixed_names(input_features, len(self.components_))

    def transform(self, X: _Rows) -> _SparseOutput:  # type: ignore[override]
        model = self._fitted()
        rows: Any = X if hasattr(X, "dtype") else np.asarray(X)
        result = model.transform(_features(rows))
        single = rows.dtype == np.float32 and (self._online or self._single)
        return result.astype(np.float32) if single else result

    def inverse_transform(self, X: ArrayLike) -> _SparseOutput:
        rows = np.asarray(X)
        result = self._fitted().inverse(_array(rows))
        single = self._single and np.result_type(rows.dtype, np.float32) == np.float32
        return result.astype(np.float32) if single else result

    _positive_input = True
    _params: tuple[str, ...] = (
        "n_components", "init", "beta_loss", "tol", "max_iter", "alpha_W",
        "alpha_H", "l1_ratio", "random_state",
    )

    def _finish(self, model, x, single):
        attrs = model.attributes()
        if single:
            attrs["components_"] = attrs["components_"].astype(np.float32)
        self._single = single
        for key in ("n_iter_", "reconstruction_err_", "converged_"):
            self.__dict__.pop(key, None)
        self.__dict__.update(attrs)
        return self._store(model, x)

    def _start(self, X, W, H, partial):
        rows = X if hasattr(X, "dtype") else np.asarray(X)
        single = rows.dtype == np.float32
        x = _features(rows)
        k = self.n_components
        if k in ("auto", None):
            k = None
        else:
            k = _integer(k, "n_components", 1)
        init, pair = self.init, None
        if init == "custom":
            if W is None or H is None:
                raise ValueError("Custom NMF requires both W and H")
            init, pair = None, (_array(W), _array(H))
        elif W is not None or H is not None:
            warnings.warn("W and H are ignored unless init='custom'", RuntimeWarning)
        loss = {"frobenius": 2., "kullback-leibler": 1., "itakura-saito": 0.}
        beta = loss.get(self.beta_loss, self.beta_loss)
        if not isinstance(beta, (int, float, np.number)):
            raise ValueError("Invalid beta_loss")
        alpha_h = None if self.alpha_H == "same" else float(self.alpha_H)
        options = (k, "auto" if init is None else init, beta,
                   _integer(self.max_iter, "max_iter", 1), self.tol, self.alpha_W,
                   alpha_h, self.l1_ratio, _seed(self.random_state))
        solver, mini = self._solver()
        model, codes = _native.Nonnegative.fit(x, options, solver, mini, pair, partial, single)
        self._finish(model, x, single)
        return codes.astype(np.float32) if single and codes is not None else codes

    def fit(self, X, y=None, *, W=None, H=None):
        self.fit_transform(X, y, W=W, H=H)
        return self

    def fit_transform(self, X, y=None, W=None, H=None):
        return self._start(X, W, H, False)


class NMF(_Nmf):
    """Nonnegative factors for dense or sparse input, with a fixed dictionary at transform."""
    _sparse_input = True
    _params = _Nmf._params + ("solver", "shuffle")

    def __init__(self, n_components="auto", *, init=None, solver="cd", beta_loss="frobenius",
                 tol=1e-4, max_iter=200, random_state=None, alpha_W=0., alpha_H="same",
                 l1_ratio=0., shuffle=False):
        self.n_components, self.init, self.solver = n_components, init, solver
        self.beta_loss, self.tol, self.max_iter = beta_loss, tol, max_iter
        self.alpha_W, self.alpha_H, self.l1_ratio = alpha_W, alpha_H, l1_ratio
        self.random_state, self.shuffle = random_state, shuffle

    def _solver(self):
        if self.solver not in ("mu", "cd"):
            raise ValueError("Expected 'cd' or 'mu'")
        return ("shuffle" if self.shuffle and self.solver == "cd" else self.solver), None


class MiniBatchNMF(_Nmf):
    """Online beta-divergence updates with discounted dictionary statistics."""
    _online = True
    _sparse_input = True
    _params = _Nmf._params + ("batch_size", "max_no_improvement", "forget_factor",
                             "fresh_restarts", "fresh_restarts_max_iter", "transform_max_iter")

    def __init__(self, n_components="auto", *, init=None, batch_size=1024, beta_loss="frobenius",
                 tol=1e-4, max_no_improvement=10, max_iter=200, alpha_W=0., alpha_H="same",
                 l1_ratio=0., forget_factor=.7, fresh_restarts=False,
                 fresh_restarts_max_iter=30, transform_max_iter=None, random_state=None):
        self.n_components, self.init, self.batch_size = n_components, init, batch_size
        self.beta_loss, self.tol, self.max_iter = beta_loss, tol, max_iter
        self.alpha_W, self.alpha_H, self.l1_ratio = alpha_W, alpha_H, l1_ratio
        self.forget_factor, self.max_no_improvement = forget_factor, max_no_improvement
        self.fresh_restarts, self.fresh_restarts_max_iter = fresh_restarts, fresh_restarts_max_iter
        self.transform_max_iter, self.random_state = transform_max_iter, random_state

    def _solver(self):
        def optional(value, name):
            return None if value is None else _integer(value, name, 1)
        return "mu", (_integer(self.batch_size, "batch_size", 1), self.forget_factor,
                      optional(self.max_no_improvement, "max_no_improvement"), self.fresh_restarts,
                      _integer(self.fresh_restarts_max_iter, "fresh_restarts_max_iter", 1),
                      optional(self.transform_max_iter, "transform_max_iter"))

    def partial_fit(self, X, y=None, W=None, H=None):
        if not hasattr(self, "_model"):
            self._start(X, W, H, True)
            return self
        x = _features(X)
        alpha_h = None if self.alpha_H == "same" else float(self.alpha_H)
        settings = (self.tol, self.alpha_W, alpha_h, self.l1_ratio,
                    _integer(self.fresh_restarts_max_iter, "fresh_restarts_max_iter", 1))
        self._model.update(x, settings, self._single)
        return self._finish(self._model, x, self._single)


class _Projection(_Transformer, Generic[_Coordinates]):
    components_: _Coordinates
    singular_values_: _Coordinates
    explained_variance_: _Coordinates
    explained_variance_ratio_: _Coordinates
    n_components_: int
    _single = False
    _supports_single = False

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        if self._supports_single:
            tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        self._fitted()
        return self._prefixed_names(input_features, self.n_components_)

    if TYPE_CHECKING:
        # The base forwards arbitrary fit parameters. These projections accept only X and y.
        def fit_transform(self, X: _Rows, y: object = None) -> _Coordinates: ...  # type: ignore[override]

    def transform(self, X: _Rows) -> _Coordinates:  # type: ignore[override]
        model = self._fitted()
        rows: Any = X if hasattr(X, "dtype") else np.asarray(X)
        whiten = getattr(self, "whiten", False)
        result = model.transform(_features(rows), whiten and not self._single)
        if self._single and whiten:
            result /= self._scale
        return result.astype(np.float32) if self._single and rows.dtype == np.float32 else result

    def inverse_transform(self, X: ArrayLike) -> _Coordinates:
        model = self._fitted()
        rows = np.asarray(X)
        whiten = getattr(self, "whiten", False)
        z = _array(rows)
        if self._single and whiten:
            if z.ndim != 2 or z.shape[1] != self.n_components_:
                raise ValueError("Expected one score per component")
            z = z * self._scale
        result = model.inverse(z, whiten and not self._single)
        return result.astype(np.float32) if self._single and rows.dtype == np.float32 else result

    def _projection(self, model, x, single=False):
        dtype = np.float32 if single else np.float64
        self.components_ = np.asarray(model.components(), dtype=dtype)
        self.singular_values_ = np.asarray(model.singular_values(), dtype=dtype)
        self.explained_variance_ = np.asarray(model.variance(), dtype=dtype)
        self.explained_variance_ratio_ = np.asarray(model.ratio(), dtype=dtype)
        self._single = single
        if single:
            self._scale = np.maximum(np.sqrt(self.explained_variance_), np.finfo(np.float32).eps)
        else:
            self.__dict__.pop("_scale", None)
        self.n_components_ = len(self.singular_values_)
        return self._store(model, x)


class PCA(_Projection[_SparseOutput]):
    """Centered PCA. Sparse fitting uses a seeded Krylov solver.

    Dense fitting supports a count, a fraction or all axes. Sparse fitting
    requires a count below both dimensions and defaults to min(X.shape) - 1.
    For sparse fits, tol controls the residual of the unit-trace covariance
    operator. Zero uses the default 1e-12; dense fits use a full SVD.
    """
    _supports_single = True
    mean_: _SparseOutput
    noise_variance_: float | np.float32
    n_samples_: int
    tol: float | np.floating[Any] = 0.0

    _sparse_input = True
    _params = ("n_components", "whiten", "random_state", "tol")

    def __init__(self, n_components: int | float | np.integer[Any] | np.floating[Any] | None = None,
                 *, whiten: bool = False, random_state: _RandomState = None,
                 tol: float | np.floating[Any] = 0.0) -> None:
        self.n_components = n_components
        self.whiten = whiten
        self.random_state = random_state
        self.tol = tol

    def fit(self: _PCA, X: _Rows, y: object = None) -> _PCA:
        rows: Any = X if hasattr(X, "dtype") else np.asarray(X)
        single = rows.dtype == np.float32
        x = _features(rows)
        k = self.n_components
        count = fraction = None
        if isinstance(k, (float, np.floating)):
            fraction = float(k)
        elif k is not None:
            count = _integer(k, "n_components", 1)
        tol = self.tol
        if not isinstance(tol, Real) or not 0. <= tol <= float_info.max:
            raise ValueError("PCA tolerance must be finite and nonnegative")
        seed = _seed(self.random_state) if self.random_state is not None or hasattr(X, "tocsr") else 0
        model = _native.Axes.pca(x, count, fraction, self.whiten, seed, float(tol), single)
        self.mean_ = np.asarray(model.mean(), dtype=np.float32 if single else np.float64)
        self.noise_variance_ = np.float32(model.noise()) if single else model.noise()
        self.n_samples_ = x.shape[0]
        return self._projection(model, x, single)


class KernelPCA(_Transformer):
    """Centered kernel PCA using a dense eigensolver and optional ridge reconstruction."""
    eigenvalues_: _SparseOutput
    eigenvectors_: _SparseOutput
    X_fit_: _SparseOutput | _SparseRows
    dual_coef_: _SparseOutput
    X_transformed_fit_: _SparseOutput
    _single = False

    _sparse_input = True
    _params = ("n_components", "kernel", "gamma", "degree", "coef0", "alpha",
               "fit_inverse_transform", "eigen_solver", "remove_zero_eig")

    def __init__(self, n_components: int | np.integer[Any] | None = None, *,
                 kernel: Literal["linear", "rbf", "laplacian", "cosine", "poly", "polynomial",
                                 "sigmoid", "additive_chi2", "chi2", "precomputed"] = "linear",
                 gamma: float | np.floating[Any] | None = None, degree: int | np.integer[Any] = 3,
                 coef0: float | np.floating[Any] = 1., alpha: float | np.floating[Any] = 1.,
                 fit_inverse_transform: bool = False, eigen_solver: Literal["auto", "dense"] = "auto",
                 remove_zero_eig: bool = False) -> None:
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.alpha = alpha
        self.fit_inverse_transform = fit_inverse_transform
        self.eigen_solver = eigen_solver
        self.remove_zero_eig = remove_zero_eig

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def fit(self: _Kernel, X: _Rows, y: object = None) -> _Kernel:
        if self.eigen_solver not in ("auto", "dense"):
            raise ValueError("Supported eigen_solver values: 'auto' and 'dense'")
        x: Any = X.tocsr() if hasattr(X, "tocsr") else np.asarray(X)
        single = x.dtype == np.float32
        if not single and not hasattr(x, "tocsr"):
            x = _array(x)
        if x.ndim != 2 or min(x.shape) == 0:
            raise ValueError("Expected a nonempty matrix")
        if self.fit_inverse_transform and hasattr(x, "tocsr"):
            raise NotImplementedError("Kernel PCA reconstruction needs dense observations")
        k = None if self.n_components is None else _integer(self.n_components, "n_components", 1)
        gamma = 1. / x.shape[1] if self.gamma is None else self.gamma
        opts = (self.kernel, gamma, _integer(self.degree, "degree", 0), self.coef0)
        model = _native.KernelAxes(_features(x), k, opts, self.remove_zero_eig,
                                   float(self.alpha) if self.fit_inverse_transform else None, single)
        attrs = model.attributes()
        if single:
            attrs = {key: value.astype(np.float32) for key, value in attrs.items()}
        for name in ("dual_coef_", "X_transformed_fit_"):
            self.__dict__.pop(name, None)
        self.__dict__.update(attrs)
        self._single = single
        self.gamma_ = gamma
        self.X_fit_ = x.copy()
        return self._store(model, x)

    def fit_transform(self, X: _Rows, y: object = None) -> _SparseOutput:  # type: ignore[override]
        z = self.fit(X, y)._model.coordinates()
        return z.astype(np.float32) if self._single else z

    def transform(self, X: _Rows) -> _SparseOutput:  # type: ignore[override]
        model = self._fitted()
        rows: Any = X if hasattr(X, "dtype") else np.asarray(X)
        z = model.transform(_features(rows))
        return z.astype(np.float32) if self._single and rows.dtype == np.float32 else z

    def inverse_transform(self, X: ArrayLike) -> _SparseOutput:
        model = self._fitted()
        rows = np.asarray(X)
        result = model.inverse(_array(rows))
        return result.astype(np.float32) if self._single and rows.dtype == np.float32 else result

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        self._fitted()
        return self._prefixed_names(input_features, len(self.eigenvalues_))


class IncrementalPCA(_Projection[NDArray[np.float64]]):
    """Retain a truncated basis across batches. Sparse fit densifies one batch at a time."""
    mean_: NDArray[np.float64]
    var_: NDArray[np.float64]
    noise_variance_: float
    n_samples_seen_: int
    batch_size_: int

    _sparse_input = True
    _params = ("n_components", "whiten", "batch_size")

    def __init__(self, n_components: int | np.integer[Any] | None = None, *, whiten: bool = False,
                 batch_size: int | np.integer[Any] | None = None) -> None:
        self.n_components = n_components
        self.whiten = whiten
        self.batch_size = batch_size

    def _batch(self, X):
        x = np.asarray(X)
        if x.ndim != 2 or not x.size:
            raise ValueError("Expected a nonempty dense matrix")
        return x

    def _finish(self, model, x):
        self.n_samples_seen_, variance = model.moments()
        self.var_ = np.asarray(variance)
        self.mean_ = np.asarray(model.mean())
        self.noise_variance_ = model.noise()
        return self._projection(model, x)

    def _start(self, x):
        k = min(x.shape) if self.n_components is None else _integer(self.n_components, "n_components", 1)
        return _native.Axes.incremental(_array(x), k, self.whiten)

    def partial_fit(self: _Incremental, X: ArrayLike, y: object = None) -> _Incremental:
        x = self._batch(X)
        if not hasattr(self, "_model"):
            model = self._start(x)
        else:
            if self.n_components is not None and self.n_components != self.n_components_:
                raise ValueError("Cannot change component count between batches")
            model = self._model
            model.update(_array(x))
        return self._finish(model, x)

    def fit(self: _Incremental, X: _Rows, y: object = None) -> _Incremental:
        if hasattr(X, "tocsr"):
            x: Any = X.tocsr()
            compressed = True
        else:
            x = self._batch(X)
            compressed = False
        if x.ndim != 2 or min(x.shape) == 0:
            raise ValueError("Expected a nonempty matrix")
        n, p = x.shape
        size = 5 * p if self.batch_size is None else _integer(self.batch_size, "batch_size", 2)
        minimum = 0 if self.n_components is None else _integer(self.n_components, "n_components", 1)
        if compressed and self.batch_size is None:
            # Target 16 MiB of dense input unless the requested rank requires more.
            size = max(2, minimum, min(size, (2**21) // p))
        if size < minimum:
            raise ValueError("batch_size must be at least n_components")
        start, model = 0, None
        while start < n:
            end = min(start + size, n)
            if n - end < minimum:
                end = n
            batch = x[start:end]
            if compressed:
                batch = batch.toarray()
            if model is None:
                model = self._start(batch)
            else:
                model.update(_array(batch))
            start = end
        self.batch_size_ = size
        return self._finish(model, x)


class TruncatedSVD(_Projection[_SparseOutput]):
    """Uncentered SVD. Dense fitting is exact; CSR fitting uses a randomized sketch."""
    _supports_single = True
    _sparse_input = True
    _params = ("n_components", "n_iter", "n_oversamples", "random_state")
    # Fitted wrappers saved before this option used ten extra sketch columns.
    n_oversamples: int | np.integer[Any] = 10

    def __init__(self, n_components: int | np.integer[Any] = 2, *,
                 n_iter: int | np.integer[Any] = 5, n_oversamples: int | np.integer[Any] = 10,
                 random_state: _RandomState = None) -> None:
        self.n_components = n_components
        self.n_iter = n_iter
        self.n_oversamples = n_oversamples
        self.random_state = random_state

    def fit(self: _SVD, X: _Rows, y: object = None) -> _SVD:
        oversamples = _integer(self.n_oversamples, "n_oversamples", 1)
        rows: Any = X if hasattr(X, "dtype") else np.asarray(X)
        single = rows.dtype == np.float32
        x = _features(rows)
        model = _native.Axes.svd(x, _integer(self.n_components, "n_components", 1),
                                 _integer(self.n_iter, "n_iter", 0),
                                 _seed(self.random_state), min(oversamples, *x.shape), single)
        return self._projection(model, x, single)
