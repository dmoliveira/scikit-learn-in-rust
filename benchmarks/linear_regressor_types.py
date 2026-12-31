"""Strict downstream checks for the installed linear regression estimators."""
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from typing_extensions import assert_type

from sklearn_rust import (
    ARDRegression, BayesianRidge, ElasticNet, ElasticNetCV, GammaRegressor,
    HuberRegressor, Lars, LarsCV, Lasso, LassoCV, LassoLars, LassoLarsCV,
    LassoLarsIC, LinearRegression, MultiTaskElasticNet, MultiTaskElasticNetCV,
    MultiTaskLasso, MultiTaskLassoCV, OrthogonalMatchingPursuit,
    OrthogonalMatchingPursuitCV, PoissonRegressor, QuantileRegressor,
    RANSACRegressor, RidgeCV, TheilSenRegressor, TweedieRegressor,
)


class Trend(LinearRegression):
    pass


class SharedPath(MultiTaskLassoCV):
    pass


class Forecast(BayesianRidge):
    pass


class GroupFolds:
    def split(self, X: object, y: object, *, groups: NDArray[np.intp]) -> Iterator[
        tuple[NDArray[np.intp], NDArray[np.intp]]
    ]:
        for fold in range(3):
            test = groups % 3 == fold
            yield np.flatnonzero(~test), np.flatnonzero(test)


def check(return_std: bool) -> None:
    rng = np.random.default_rng(166)
    x = rng.normal(size=(54, 6))
    y = x[:, 0] + 0.4 * x[:, 1] + rng.normal(size=len(x)) * 0.1
    targets = np.column_stack((y, 2 * y))
    weights = np.linspace(1., 2., len(x))
    q = x[:3]

    trend = assert_type(Trend().set_params(tol=1e-8).fit(x, targets, weights), Trend)
    assert_type(trend.coef_, NDArray[np.float64])
    assert_type(trend.predict(q), NDArray[np.float64])
    assert_type(RidgeCV().fit(x, targets, sample_weight=weights).predict(q), NDArray[np.float64])
    robust = assert_type(HuberRegressor().fit(x, y, weights), HuberRegressor)
    assert_type(robust.outliers_, NDArray[np.bool_])
    assert_type(QuantileRegressor().fit(x, y), QuantileRegressor)
    assert_type(TheilSenRegressor(random_state=42).fit(x, y), TheilSenRegressor)
    consensus = assert_type(RANSACRegressor(random_state=42).fit(x, y), RANSACRegressor)
    assert_type(consensus.inlier_mask_, NDArray[np.bool_])
    assert_type(consensus.estimator_, LinearRegression)
    assert_type(consensus.predict(q), NDArray[np.float64])

    model = assert_type(Forecast().fit(x, y, sample_weight=weights), Forecast)
    assert_type(model.predict(q), NDArray[np.float64])
    assert_type(model.predict(q, False), NDArray[np.float64])
    assert_type(model.predict(q, return_std=True), tuple[NDArray[np.float64], NDArray[np.float64]])
    assert_type(model.predict(q, return_std), NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]])
    assert_type(model.sigma_, NDArray[np.float64])
    assert_type(model.lambda_, float)
    ard = assert_type(ARDRegression().fit(x, y), ARDRegression)
    assert_type(ard.lambda_, NDArray[np.float64])
    assert_type(ard.predict(q, True), tuple[NDArray[np.float64], NDArray[np.float64]])

    assert_type(PoissonRegressor().fit(x, y + 10.), PoissonRegressor)
    assert_type(GammaRegressor().fit(x, y + 10., weights), GammaRegressor)
    glm = assert_type(TweedieRegressor(power=1.5).fit(x, y + 10.), TweedieRegressor)
    assert_type(glm.score(x, y + 10., sample_weight=weights), float)
    assert_type(ElasticNet().fit(x, y), ElasticNet)
    assert_type(Lasso(warm_start=True).fit(x, y, weights), Lasso)
    independent = assert_type(ElasticNet(selection="random", random_state=np.uint32(12), warm_start=True)
                              .fit(x, targets, weights), ElasticNet)
    assert_type(independent.fit(x, targets, weights).warm_start, bool)
    assert_type(independent.n_iter_, int | list[int])
    assert_type(independent.dual_gap_, float | NDArray[np.float64])
    assert_type(independent.converged_, bool)
    assert_type(independent.predict(q), NDArray[np.float64])
    assert_type(Lasso().fit(x, targets).score(x, targets), float)
    assert_type(MultiTaskLasso().fit(x, targets).dual_gap_, float)
    assert_type(MultiTaskElasticNet(warm_start=True).fit(x, targets), MultiTaskElasticNet)
    assert_type(MultiTaskLasso(warm_start=True).fit(x, targets), MultiTaskLasso)
    assert_type(ElasticNetCV(alphas=[.1, 1.]).fit(x, y), ElasticNetCV)
    assert_type(LassoCV(alphas=8).fit(x, y), LassoCV)
    assert_type(MultiTaskElasticNetCV(alphas=8).fit(x, targets), MultiTaskElasticNetCV)
    path = assert_type(SharedPath(alphas=8, selection="random", random_state=np.random.RandomState(7))
                       .fit(x, targets, weights), SharedPath)
    assert_type(path.predict(q), NDArray[np.float64])
    assert_type(path.dual_gap_, float)
    assert_type(OrthogonalMatchingPursuit().fit(x, targets), OrthogonalMatchingPursuit)
    assert_type(OrthogonalMatchingPursuitCV().fit(x, y), OrthogonalMatchingPursuitCV)
    assert_type(Lars().fit(x, targets), Lars)
    assert_type(LassoLars().fit(x, y), LassoLars)
    assert_type(LarsCV().fit(x, y), LarsCV)
    assert_type(LassoLarsCV().fit(x, y), LassoLarsCV)
    assert_type(LassoLarsIC().fit(x, y), LassoLarsIC)
    assert_type(Lars().fit(x, targets).predict(q), NDArray[np.float64])

    groups = np.arange(len(x)) // 2
    cv = GroupFolds()
    assert_type(RidgeCV(cv=cv).fit(x, y, groups=groups), RidgeCV)
    assert_type(LassoCV(cv=cv, alphas=8).fit(x, y, groups=groups), LassoCV)
    assert_type(LassoLarsCV(cv=cv).fit(x, y, groups=groups), LassoLarsCV)
    assert_type(OrthogonalMatchingPursuitCV(cv=cv).fit(x, y, groups=groups), OrthogonalMatchingPursuitCV)

    if TYPE_CHECKING:
        Lasso(selection="shuffle")  # type: ignore[arg-type]
        ElasticNetCV(random_state="42")  # type: ignore[arg-type]
        Trend().fit(x)  # type: ignore[call-arg]
        path.fit(x, targets, weights, groups)  # type: ignore[call-arg]
        model.predict(q, return_std="yes")  # type: ignore[call-overload]
        ard.fit(x, y, sample_weight=weights)  # type: ignore[call-arg]
        consensus.predict(q).nonexistent()  # type: ignore[attr-defined]


if __name__ == "__main__":
    check(True)
