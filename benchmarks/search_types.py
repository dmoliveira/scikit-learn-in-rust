"""Downstream Python 3.12: mypy --follow-imports=silent benchmarks/search_types.py"""
from typing import Any, Literal, assert_type

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_array, csr_matrix  # type: ignore[import-untyped]
from sklearn.model_selection import GroupKFold  # type: ignore[import-untyped]
from sklearn_rust import (SVC, SVR, GridSearchCV, KMeans, LinearSVC, LinearSVR, LogisticRegression,
                          NuSVC, NuSVR, Pipeline, RandomizedSearchCV)


class Separator(LinearSVC):
    pass


class BoundaryGrid(GridSearchCV[Separator]):
    pass


class PairwiseBoundary(SVC):
    pass


class FixedMassBoundary(NuSVC):
    pass


class PenaltyDraws(RandomizedSearchCV[LinearSVR]):
    pass


class Tube(SVR):
    pass


class LearnedTube(NuSVR):
    pass


def check_search() -> None:
    train = csr_matrix([[-2.], [-1.], [1.], [2.]])
    labels = ["rain", "rain", "rose", "rose"]
    weights = [1., 2., 2., 1.]
    query = csc_array([[-1.], [0.], [1.]])
    space = {"C": [.1, 1.]}
    grid = BoundaryGrid(Separator(), space, scoring="accuracy", cv=GroupKFold(2),
                        return_train_score=True, n_jobs=2, error_score="raise")
    fitted = grid.set_params(estimator__fit_intercept=False).fit(
        train, labels, sample_weight=weights, groups=[0, 1, 0, 1])
    assert_type(fitted, BoundaryGrid)
    assert_type(fitted.estimator, Separator)
    assert_type(fitted.best_estimator_, Separator)
    assert_type(fitted.best_estimator_.coef_, NDArray[np.float64])
    assert_type(fitted.best_score_, float)
    assert_type(fitted.scorer_(fitted.best_estimator_, train, labels), float)
    assert_type(fitted.return_train_score, bool)
    assert_type(fitted.error_score, float | Literal["raise"])
    assert_type(fitted.best_index_, int)
    assert_type(fitted.best_params_, dict[str, Any])
    assert_type(fitted.n_splits_, int)
    assert_type(fitted.refit_time_, float)
    assert_type(fitted.classes_, NDArray[Any])
    assert_type(fitted.n_features_in_, int)
    assert_type(fitted.predict(query), NDArray[Any])
    assert_type(fitted.decision_function(X=query), NDArray[np.float64])
    assert_type(fitted.score(train, labels), float)

    boundary = PairwiseBoundary().set_params(kernel="linear").fit(train, labels, weights)
    assert_type(boundary, PairwiseBoundary)
    assert_type(boundary.classes_, NDArray[Any])
    assert_type(boundary.class_weight_, NDArray[np.float64])
    assert_type(boundary.n_support_, NDArray[np.int32])
    assert_type(boundary.support_, NDArray[np.intp])
    assert_type(boundary.n_iter_, NDArray[np.intp])
    assert_type(boundary.violation_, NDArray[np.float64])
    assert_type(boundary.score(train, labels, sample_weight=weights), float)
    pairs = GridSearchCV(boundary, space, cv=2, verbose=np.int64(0),
                         pre_dispatch=np.int64(1)).fit(train, labels, sample_weight=weights)
    assert_type(pairs.best_estimator_, PairwiseBoundary)
    assert_type(pairs.best_estimator_.decision_function(query), NDArray[np.float64])
    assert_type(pairs.best_estimator_.predict(query), NDArray[Any])

    fixed = FixedMassBoundary(nu=.25).fit(train, labels, sample_weight=weights)
    assert_type(fixed, FixedMassBoundary)
    assert_type(fixed.n_iter_, NDArray[np.intp])
    assert_type(fixed.violation_, NDArray[np.float64])
    assert_type(fixed.score(train, labels), float)
    selected_nu = GridSearchCV(fixed, {"nu": [.25, .5]}, cv=2).fit(train, labels)
    assert_type(selected_nu.best_estimator_, FixedMassBoundary)
    assert_type(selected_nu.predict(query), NDArray[Any])
    assert_type(selected_nu.decision_function(query), NDArray[np.float64])

    draws = PenaltyDraws(LinearSVR(), space, cv=2, n_iter=1, random_state=np.random.RandomState(3),
                        n_jobs=np.int64(2), error_score=-1.)
    reg = draws.set_params(n_iter=2).fit(train, [-2., -1., 1., 2.], sample_weight=weights)
    assert_type(reg, PenaltyDraws)
    assert_type(reg.error_score, float | Literal["raise"])
    assert_type(reg.best_estimator_, LinearSVR)
    assert_type(reg.predict(X=query), NDArray[np.float64])

    values = [-2., -1., 1., 2.]
    tube = Tube().set_params(kernel="linear").fit(train, values, weights)
    assert_type(tube, Tube)
    assert_type(tube.support_, NDArray[np.intp])
    assert_type(tube.intercept_, NDArray[np.float64])
    assert_type(tube.shape_fit_, tuple[int, int])
    assert_type(tube.violation_, float)
    assert_type(tube.fit_status_, int)
    assert_type(tube.n_iter_, int)
    assert_type(tube.predict(query), NDArray[np.float64])
    assert_type(tube.score(train, values, sample_weight=weights), float)
    selected = GridSearchCV(tube, {"epsilon": [0., .25]}, cv=2).fit(train, values, sample_weight=weights)
    assert_type(selected.best_estimator_, Tube)
    assert_type(selected.predict(query), NDArray[np.float64])

    learned = LearnedTube().set_params(kernel="linear").fit(train, values, sample_weight=weights)
    assert_type(learned, LearnedTube)
    assert_type(learned.epsilon_, float)
    assert_type(learned.support_, NDArray[np.intp])
    assert_type(learned.n_support_, NDArray[np.int32])
    assert_type(learned.intercept_, NDArray[np.float64])
    assert_type(learned.score(train, values, sample_weight=weights), float)
    tuned = GridSearchCV(learned, {"nu": [.25, .5]}, cv=2).fit(train, values, sample_weight=weights)
    assert_type(tuned.best_estimator_, LearnedTube)
    assert_type(tuned.best_estimator_.epsilon_, float)
    assert_type(tuned.predict(query), NDArray[np.float64])

    odds = GridSearchCV(LogisticRegression(), {"alpha": [.5, 1.]}, cv=2).fit(train, labels)
    assert_type(odds, GridSearchCV[LogisticRegression])
    assert_type(odds.predict_proba(query), NDArray[np.float64])
    assert_type(odds.predict_log_proba(query), NDArray[np.float64])

    pipe = Pipeline([("svm", Separator())])
    search = GridSearchCV(pipe, {"svm__C": [.1, 1.]}, cv=2)
    assert_type(search.fit(train, labels, svm__sample_weight=weights).best_estimator_, Pipeline)

    # Without a target, predictions are row assignments, not classifier labels.
    clusters = RandomizedSearchCV(KMeans(random_state=4), {"n_clusters": [1, 2]},
                                  n_iter=2, cv=2, random_state=3,
                                  verbose=np.bool_(False),
                                  pre_dispatch="all").fit(train, sample_weight=weights)
    assert_type(clusters, RandomizedSearchCV[KMeans])
    assert_type(clusters.predict(query), NDArray[np.intp])
    assert_type(clusters.score(train), float)


if __name__ == "__main__":
    check_search()
