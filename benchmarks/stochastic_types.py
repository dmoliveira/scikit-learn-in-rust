"""Strict downstream calls to the Rust-backed incremental estimators."""
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array  # type: ignore[import-untyped]
from typing_extensions import assert_type

from sklearn_rust import Perceptron, SGDClassifier, SGDOneClassSVM, SGDRegressor


class RunningForecast(SGDRegressor):
    pass


class OnlineOdds(SGDClassifier):
    pass


class OnlineThreshold(Perceptron):
    pass


class Novelty(SGDOneClassSVM):
    pass


def check_online() -> None:
    dense = np.array([[-2., 1.], [-1., 0.], [1., 1.], [2., 0.]])
    rows = csr_array(dense)
    labels = ["dry", "dry", "wet", "wet"]
    weights = [1., 2., 1., 2.]
    forecast = assert_type(RunningForecast(average=np.int64(2), random_state=13).fit(
        rows, [0., 0.1, 1.9, 2.], weights), RunningForecast)
    assert_type(forecast.partial_fit(dense, [0., 0.1, 1.9, 2.], weights), RunningForecast)
    assert_type(forecast.t_, float)
    assert_type(forecast.n_iter_, int)
    assert_type(forecast.coef_, NDArray[np.float64])
    assert_type(forecast.intercept_, NDArray[np.float64])
    assert_type(forecast.predict(rows), NDArray[np.float64])
    assert_type(forecast.score(rows, [0., 0.1, 1.9, 2.]), float)

    odds = assert_type(OnlineOdds(loss="log_loss", random_state=3).partial_fit(
        rows, labels, classes=labels[::2], sample_weight=weights), OnlineOdds)
    assert_type(odds.partial_fit(dense, labels), OnlineOdds)
    assert_type(odds.fit(rows, labels), OnlineOdds)
    assert_type(odds.classes_, NDArray[Any])
    assert_type(odds.coef_, NDArray[np.float64])
    assert_type(odds.decision_function(rows), NDArray[np.float64])
    assert_type(odds.predict_proba(X=rows), NDArray[np.float64])
    assert_type(odds.predict_log_proba(rows), NDArray[np.float64])
    assert_type(odds.predict(dense), NDArray[Any])
    assert_type(odds.score(rows, labels, weights), float)
    np.testing.assert_allclose(np.exp(odds.predict_log_proba(rows)), odds.predict_proba(rows))

    threshold = assert_type(OnlineThreshold(penalty=None).fit(rows, labels), OnlineThreshold)
    assert_type(threshold.partial_fit(rows, labels), OnlineThreshold)
    assert_type(threshold.intercept_, NDArray[np.float64])
    assert not hasattr(threshold, "predict_proba")

    novelty = assert_type(Novelty(nu=.2, random_state=3).fit(rows, sample_weight=weights), Novelty)
    restored = assert_type(deepcopy(novelty).partial_fit(rows), Novelty)
    assert_type(restored.offset_, NDArray[np.float64])
    assert_type(restored.decision_function(rows), NDArray[np.float64])
    assert_type(restored.score_samples(rows), NDArray[np.float64])
    assert_type(restored.predict(rows), NDArray[np.int32])
    assert_type(restored.fit_predict(rows), NDArray[np.int32])
    assert restored.predict(rows).dtype == np.int32

    if TYPE_CHECKING:
        SGDRegressor(max_iter="bad")  # type: ignore[arg-type]
        SGDClassifier(class_weight=[1.])  # type: ignore[arg-type]
        Perceptron(eta0="bad")  # type: ignore[arg-type]
        novelty.partial_fit(rows, sample_weight=object())  # type: ignore[arg-type]
        forecast.fit(rows)  # type: ignore[call-arg]


if __name__ == "__main__":
    check_online()
