"""Check the installed meta-estimator API on Python 3.10 and later."""
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from typing_extensions import assert_type

from sklearn_rust import (
    CalibratedClassifierCV, ClassifierChain, ColumnTransformer, FeatureUnion, GridSearchCV, KernelRidge,
    LogisticRegression, MultiOutputClassifier, MultiOutputRegressor, RandomizedSearchCV,
    OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier, RegressorChain, Ridge,
    TransformedTargetRegressor,
)


class Pairs(OneVsOneClassifier):
    pass


class Forecasts(MultiOutputRegressor):
    pass


class Labels(ClassifierChain):
    pass


class Calibrated(CalibratedClassifierCV):
    pass


class Columns(ColumnTransformer):
    pass


class Union(FeatureUnion):
    pass


class Dual(KernelRidge):
    pass


class Target(TransformedTargetRegressor):
    pass


class Grid(GridSearchCV[Ridge]):
    pass


class Draws(RandomizedSearchCV[Ridge]):
    pass


class Sparse(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...

    def tocsr(self) -> object: ...


def check_sparse(x: Sparse, y: NDArray[np.intp], memberships: Sparse) -> None:
    indicator = OneVsRestClassifier(LogisticRegression()).fit(x, memberships).predict(x)
    if isinstance(indicator, np.ndarray):
        assert_type(indicator, NDArray[np.generic])
    else:
        assert_type(indicator.format, Literal["csr"])
        assert_type(indicator.nnz, int)
    assert_type(Pairs(LogisticRegression()).fit(x, y).predict(x), NDArray[Any])
    assert_type(Forecasts(Ridge()).fit(x, y).predict(x), NDArray[Any])
    assert_type(Dual().fit(x, y).predict(x), NDArray[np.float64])
    assert_type(Target(Dual()).fit(x, y).predict(x), NDArray[Any])
    assert_type(Labels(LogisticRegression()).fit(x, y).predict(x), NDArray[np.float64])
    assert_type(Calibrated(cv=3).fit(x, y).predict_proba(x), NDArray[np.float64])
    block = Columns([], remainder="passthrough").fit_transform(x)
    if isinstance(block, np.ndarray):
        assert_type(block, NDArray[np.generic])
    else:
        assert_type(block.format, Literal["csr"])
        assert_type(block.toarray(), NDArray[np.generic])
    union = assert_type(Union([("raw", "passthrough")], n_jobs=2).fit(x, y), Union)
    value = union.transform(x)
    if isinstance(value, np.ndarray):
        assert_type(value, NDArray[np.generic])
    else:
        assert_type(value.format, Literal["csr"])


def check() -> None:
    x = np.random.default_rng(166).normal(size=(60, 4))
    y = np.arange(len(x)) % 3
    targets = np.column_stack([y, y == 0])
    binary = targets > 0
    q = x[:8]
    inner = LogisticRegression(max_iter=500)

    dual = assert_type(Dual().fit(x, y), Dual)
    assert_type(dual.dual_coef_, NDArray[np.float64])
    assert_type(dual.predict(q), NDArray[np.float64])
    assert_type(dual.score(x, y), float)
    target = assert_type(Target(Dual(), check_inverse=False).fit(x, y), Target)
    assert_type(target.predict(q), NDArray[Any])
    assert_type(target.score(x, y), float)
    grid = assert_type(Grid(Ridge(), {"alpha": [.5, 1.]}, cv=2, n_jobs=2).fit(x, y), Grid)
    assert_type(grid.predict(q), NDArray[np.float64])
    draws = assert_type(Draws(Ridge(), {"alpha": [.5, 1.]}, n_iter=1, cv=2,
                              random_state=7, n_jobs=np.int64(2)).fit(x, y), Draws)
    assert_type(draws.predict(q), NDArray[np.float64])

    cal = assert_type(Calibrated(inner, cv=3, n_jobs=2, ensemble=False).fit(x, y), Calibrated)
    assert_type(cal.predict(q), NDArray[Any])
    assert_type(cal.predict_proba(q), NDArray[np.float64])
    assert_type(cal.classes_, NDArray[Any])
    columns = assert_type(Columns([("keep", "passthrough", [2, 0])], n_jobs=2,
                                  transformer_weights={"keep": .5}).fit(x), Columns)
    assert_type(columns.sparse_output_, bool)
    transformed = columns.transform(q)
    if isinstance(transformed, np.ndarray):
        assert_type(transformed, NDArray[np.generic])
    else:
        assert_type(transformed.nnz, int)
    union = assert_type(Union([("raw", "passthrough")], n_jobs=2, verbose=False).fit(x), Union)
    result = union.fit_transform(q)
    if isinstance(result, np.ndarray):
        assert_type(result, NDArray[np.generic])
    else:
        assert_type(result.nnz, int)

    rest = assert_type(OneVsRestClassifier(inner, verbose=0, n_jobs=2).fit(x, y), OneVsRestClassifier)
    assert_type(rest.classes_, NDArray[Any])
    result = rest.predict(q)
    assert isinstance(result, np.ndarray) and result.shape == (8,)
    assert_type(rest.predict_proba(q), NDArray[Any])
    memberships = assert_type(rest.fit(x, binary), OneVsRestClassifier)
    assert_type(memberships.multilabel_, bool)
    assert_type(memberships.n_classes_, int)
    assert_type(memberships.score(x, binary), float)
    assert memberships.decision_function(q).shape == (8, 2)
    pairs = assert_type(Pairs(inner, n_jobs=np.int64(2)).set_params(n_jobs=1).fit(x, y), Pairs)
    assert_type(pairs.decision_function(q), NDArray[np.float64])
    assert_type(pairs.predict(q), NDArray[Any])
    code = assert_type(OutputCodeClassifier(inner, random_state=2).fit(x, y), OutputCodeClassifier)
    assert_type(code.code_book_, NDArray[np.float64])
    assert_type(code.predict(q), NDArray[Any])

    joint = assert_type(MultiOutputClassifier(inner, n_jobs=2).fit(x, targets), MultiOutputClassifier)
    assert_type(joint.classes_, list[NDArray[Any]])
    assert_type(joint.predict(q), NDArray[Any])
    probabilities = assert_type(joint.predict_proba(q), list[NDArray[Any]])
    assert [p.shape for p in probabilities] == [(8, 3), (8, 2)]
    assert_type(joint.score(x, targets), float)
    regress = assert_type(Forecasts(Ridge()).fit(x, targets), Forecasts)
    assert_type(regress.predict(q), NDArray[Any])
    chain = assert_type(Labels(inner, order=[1, 0]).fit(x, binary), Labels)
    assert_type(chain.order_, NDArray[np.intp])
    assert_type(chain.predict(q), NDArray[np.float64])
    assert_type(chain.score(x, binary), float)
    other = assert_type(RegressorChain(Ridge(), order="random", random_state=5).fit(x, targets), RegressorChain)
    assert_type(other.predict(q), NDArray[np.float64])

    if TYPE_CHECKING:
        joint.fit(x)  # type: ignore[call-arg]
        pairs.fit(x, y, y)  # type: ignore[call-arg]
        joint.predict_proba(q).shape  # type: ignore[attr-defined]
        chain.predict(q).nonexistent()  # type: ignore[attr-defined]
        OneVsRestClassifier(inner, n_jobs="two")  # type: ignore[arg-type]
        Calibrated(ensemble="sometimes")  # type: ignore[arg-type]
        cal.fit(x)  # type: ignore[call-arg]
        Columns([], n_jobs="two")  # type: ignore[arg-type]
        columns.transform()  # type: ignore[call-arg]
        Union([], n_jobs="two")  # type: ignore[arg-type]
        Target(check_inverse="yes")  # type: ignore[arg-type]
        Grid(Ridge(), {}, n_jobs="two")  # type: ignore[arg-type]
        Draws(Ridge(), {}, n_jobs=1.5)  # type: ignore[arg-type]
        union.transform()  # type: ignore[call-arg]


if __name__ == "__main__":
    check()
