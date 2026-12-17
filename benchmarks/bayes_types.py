"""Downstream Python 3.12: mypy --follow-imports=silent benchmarks/bayes_types.py"""
from typing import Any, assert_type

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_array, csr_matrix  # type: ignore[import-untyped]
from sklearn_rust import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB


class Topics(MultinomialNB):
    pass


class Readings(GaussianNB):
    pass


class Codes(CategoricalNB):
    pass


def check_bayes() -> None:
    rows = np.asarray([[2, 0], [0, 1], [1, 0], [0, 2]])
    labels = ["rose", "goal", "rose", "goal"]
    weights = [1., 2., .5, 1.]
    sparse = csr_matrix(rows)
    batch = csc_array([[0, 1], [1, 0]])

    model = Topics().set_params(alpha=.5).partial_fit(sparse, labels, ["rose", "goal"], weights)
    assert_type(model, Topics)
    assert_type(model.classes_, NDArray[Any])
    assert_type(model.class_count_, NDArray[np.float64])
    assert_type(model.feature_count_, NDArray[np.float64])
    assert_type(model.feature_log_prob_, NDArray[np.float64])
    assert_type(model.class_log_prior_, NDArray[np.float64])
    assert_type(model.n_features_in_, int)
    updated = model.partial_fit(batch, ["goal", "rose"], sample_weight=.25)
    assert_type(updated, Topics)
    assert_type(updated.predict(rows), NDArray[Any])
    assert_type(updated.predict_proba(batch), NDArray[np.float64])
    assert_type(updated.predict_log_proba(sparse), NDArray[np.float64])
    assert_type(updated.score(sparse, labels, sample_weight=weights), float)
    assert_type(model.fit(rows, labels), Topics)

    binary = BernoulliNB().fit(sparse, labels, sample_weight=weights)
    assert_type(binary, BernoulliNB)
    assert_type(binary.partial_fit(rows, labels).predict(batch), NDArray[Any])
    other = ComplementNB(norm=True).fit(rows, labels)
    assert_type(other.partial_fit(sparse, labels, sample_weight=weights), ComplementNB)
    assert_type(other.predict_proba(sparse), NDArray[np.float64])

    codes = Codes().fit(rows, labels, weights)
    assert_type(codes, Codes)
    assert_type(codes.n_categories_, NDArray[np.intp])
    assert_type(codes.partial_fit(rows, labels, sample_weight=.5), Codes)
    assert_type(codes.predict(rows), NDArray[Any])
    assert_type(codes.predict_log_proba(rows), NDArray[np.float64])

    gaussian = Readings().set_params(var_smoothing=1e-8).fit(rows, labels, weights)
    assert_type(gaussian, Readings)
    assert_type(gaussian.partial_fit(rows, labels, sample_weight=weights), Readings)
    assert_type(gaussian.theta_, NDArray[np.float64])
    assert_type(gaussian.var_, NDArray[np.float64])
    assert_type(gaussian.epsilon_, float)
    assert_type(gaussian.class_prior_, NDArray[np.float64])
    assert_type(gaussian.predict_joint_log_proba(rows), NDArray[np.float64])
    assert_type(gaussian.predict(rows), NDArray[Any])
    assert_type(gaussian.predict_proba(rows), NDArray[np.float64])


if __name__ == "__main__":
    check_bayes()
