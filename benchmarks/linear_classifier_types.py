"""Strict downstream types for classification and one-class margin models."""
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_array, csr_matrix  # type: ignore[import-untyped]
from sklearn.model_selection import GroupKFold  # type: ignore[import-untyped]
from sklearn_rust import (LinearSVC, LogisticRegression, LogisticRegressionCV, OneClassSVM,
                          RidgeClassifier, RidgeClassifierCV)
from typing_extensions import assert_type


class Margins(RidgeClassifier):
    pass


class Penalties(RidgeClassifierCV):
    pass


class Odds(LogisticRegression):
    pass


class Paths(LogisticRegressionCV):
    pass


class Boundary(LinearSVC):
    pass


class Support(OneClassSVM):
    pass


def check_classifiers() -> None:
    rows = np.array([[-2.], [-1.], [1.], [2.]])
    labels = ["rain", "rain", "rose", "rose"]
    weights = [1., 2., 2., 1.]
    groups = [0, 1, 0, 1]
    train = csr_matrix(rows)
    query = csc_array([[-1e-18], [0.], [1e-18], [1.]])

    ridge = Margins().set_params(fit_intercept=False).fit(train, labels, weights)
    assert_type(ridge, Margins)
    assert_type(ridge.classes_, NDArray[Any])
    assert_type(ridge.coef_, NDArray[np.float64])
    assert_type(ridge.intercept_, NDArray[np.float64])
    assert_type(ridge.n_features_in_, int)
    assert_type(ridge.predict(query), NDArray[Any])
    assert_type(ridge.decision_function(rows), NDArray[np.float64])
    assert_type(ridge.score(query, labels, sample_weight=weights), float)

    selected = Penalties(cv=GroupKFold(2)).fit(rows, labels, weights, groups=groups)
    assert_type(selected, Penalties)
    assert_type(selected.alpha_, float)
    assert_type(selected.best_score_, float)
    assert_type(selected.scores_, NDArray[np.float64])
    assert_type(selected.decision_function(query), NDArray[np.float64])
    deleted = RidgeClassifierCV(store_cv_results=True).fit(train, labels)
    assert_type(deleted.cv_results_, NDArray[np.float64])
    assert_type(deleted.predict(rows), NDArray[Any])
    indicators = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
    multiple = assert_type(Margins().fit(train, indicators, weights), Margins)
    assert_type(multiple.predict(rows), NDArray[Any])
    assert_type(multiple.score(train, indicators), float)
    subset = assert_type(Penalties(cv=2).fit(train, indicators, weights), Penalties)
    assert_type(subset.decision_function(query), NDArray[np.float64])
    assert_type(subset.score(rows, indicators, weights), float)

    logit = Odds(l1_ratio=.25, solver="auto").set_params(fit_intercept=False).fit(rows, labels)
    assert_type(logit, Odds)
    assert_type(logit.solver_, str)
    assert_type(logit.classes_, NDArray[Any])
    assert_type(logit.coef_, NDArray[np.float64])
    assert_type(logit.intercept_, NDArray[np.float64])
    assert_type(logit.converged_, bool)
    assert_type(logit.predict(query), NDArray[Any])
    assert_type(logit.decision_function(query), NDArray[np.float64])
    assert_type(logit.predict_proba(query), NDArray[np.float64])
    assert_type(logit.predict_log_proba(rows), NDArray[np.float64])
    assert_type(logit.score(train, labels), float)

    grid = Paths(alphas=[.25, 1.], cv=GroupKFold(2), scoring="neg_log_loss",
                 n_jobs=np.int32(1), max_iter=np.int64(100))
    path = grid.fit(train, labels, sample_weight=weights, groups=groups)
    assert_type(path, Paths)
    assert_type(path.alphas_, NDArray[np.float64])
    assert_type(path.l1_ratios_, NDArray[np.float64])
    assert_type(path.alpha_, float)
    assert_type(path.l1_ratio_, float)
    assert_type(path.scores_, NDArray[np.float64])
    assert_type(path.n_iter_, NDArray[np.uintp])
    assert path.n_iter_.dtype == np.uintp
    assert_type(path.coefs_paths_, NDArray[np.float64] | None)
    assert_type(path.predict(query), NDArray[Any])
    assert_type(path.predict_log_proba(query), NDArray[np.float64])
    assert_type(path.score(train, labels, weights), float)
    assert_type(grid.set_params(store_paths=False).fit(rows, labels, groups=groups).predict_proba(query),
                NDArray[np.float64])

    svm = Boundary("l2", "hinge", dual=np.bool_(True), tol=np.float32(1e-4),
                   max_iter=np.int32(1000)).set_params(fit_intercept=False).fit(train, labels, weights)
    assert_type(svm, Boundary)
    assert_type(svm.classes_, NDArray[Any])
    assert_type(svm.coef_, NDArray[np.float64])
    assert_type(svm.intercept_, NDArray[np.float64])
    assert_type(svm.n_iter_, int)
    assert_type(svm.violation_, float | None)
    assert_type(svm.converged_, bool | None)
    assert_type(svm.decision_function(query), NDArray[np.float64])
    assert_type(svm.predict(query), NDArray[Any])
    assert_type(svm.score(rows, labels, sample_weight=weights), float)

    novelty = Support(degree=np.int64(3), shrinking=np.bool_(True), cache_size=np.float32(64.))
    novelty = novelty.set_params(kernel="linear").fit(train, sample_weight=weights)
    assert_type(novelty, Support)
    assert_type(novelty.support_, NDArray[np.intp])
    assert_type(novelty.offset_, NDArray[np.float64])
    assert_type(novelty.violation_, float)
    assert_type(novelty.n_iter_, int)
    assert_type(novelty.predict(query), NDArray[np.intp])
    assert_type(novelty.decision_function(rows), NDArray[np.float64])
    assert_type(novelty.score_samples(train), NDArray[np.float64])
    assert_type(novelty.fit_predict(rows, sample_weight=1.), NDArray[np.intp])
    assert novelty.predict(query).dtype == np.intp

    if TYPE_CHECKING:
        Paths(n_jobs="two")  # type: ignore[arg-type]
        Paths(store_paths=[])  # type: ignore[arg-type]
        Boundary("elasticnet")  # type: ignore[arg-type]
        Boundary(max_iter=10.)  # type: ignore[arg-type]
        Support(kernel="cosine")  # type: ignore[arg-type]
        Support(degree=2.5)  # type: ignore[arg-type]


if __name__ == "__main__":
    check_classifiers()
