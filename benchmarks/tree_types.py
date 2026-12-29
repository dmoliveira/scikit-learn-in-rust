"""Strict installed-package callers for tree and forest estimators."""
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from typing_extensions import assert_type

from sklearn_rust import (
    AdaBoostClassifier, AdaBoostRegressor,
    BaggingClassifier, BaggingRegressor,
    DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor,
    RandomTreesEmbedding,
    GradientBoostingClassifier, GradientBoostingRegressor,
)
from sklearn_rust._row_types import _DenseOrCSR, _SparseRows

Probabilities = NDArray[np.float64] | list[NDArray[np.float64]]


class ClassTree(DecisionTreeClassifier):
    pass


class Embedding(RandomTreesEmbedding):
    pass


class Regressor(ExtraTreesRegressor):
    pass


class Boost(GradientBoostingClassifier):
    pass


class Bag(BaggingClassifier):
    pass


class Ada(AdaBoostClassifier):
    pass


def sparse_check(x: _SparseRows, labels: NDArray[np.int64], weights: NDArray[np.float64]) -> None:
    tree = assert_type(ClassTree(max_leaf_nodes=3, ccp_alpha=.01).fit(x, labels, weights), ClassTree)
    assert_type(tree.ccp_alpha, float)
    assert_type(tree.apply(x), NDArray[np.intp])
    assert_type(tree.predict(x), NDArray[Any])
    assert_type(tree.predict_log_proba(x), Probabilities)
    assert_type(tree.score(x, labels), float)
    forest = assert_type(Regressor(max_leaf_nodes=3, ccp_alpha=.01).fit(x, weights), Regressor)
    assert_type(forest.predict(x), NDArray[np.float64])
    assert_type(forest.apply(x), NDArray[np.intp])
    assert_type(forest.score(x, weights), float)
    boost = assert_type(Boost(max_leaf_nodes=3, ccp_alpha=.01).fit(x, labels, weights), Boost)
    assert_type(boost.apply(x), NDArray[np.intp])
    assert_type(boost.score(x, labels), float)
    assert_type(boost.predict_log_proba(x), NDArray[np.float64])
    assert_type(next(boost.staged_decision_function(x)), NDArray[np.float64])
    reg = assert_type(GradientBoostingRegressor().fit(x, weights), GradientBoostingRegressor)
    assert_type(next(reg.staged_predict(x)), NDArray[np.float64])
    assert_type(reg.score(x, weights), float)
    bag = assert_type(Bag().fit(x, labels, weights), Bag)
    assert_type(bag.predict(x), NDArray[Any])
    assert_type(bag.predict_log_proba(x), NDArray[np.float64])
    assert_type(bag.score(x, labels, weights), float)
    fitted = assert_type(BaggingRegressor().fit(x, weights, sample_weight=weights), BaggingRegressor)
    assert_type(fitted.predict(x), NDArray[np.float64])
    assert_type(fitted.score(x, weights), float)
    ada = assert_type(Ada().fit(x, labels, weights), Ada)
    assert_type(ada.predict(x), NDArray[Any])
    assert_type(ada.score(x, labels, weights), float)
    assert_type(ada.decision_function(x), NDArray[np.float64])
    assert_type(ada.predict_log_proba(x), NDArray[np.float64])
    r2 = assert_type(AdaBoostRegressor().fit(x, weights), AdaBoostRegressor)
    assert_type(r2.score(x, weights), float)


def check() -> None:
    x = np.random.default_rng(166).normal(size=(48, 4))
    labels = np.arange(len(x)) % 3
    target = x[:, 0] - x[:, 1]
    weights = np.ones(len(x), dtype=np.float64)
    query = x[:7]

    embedding = assert_type(
        Embedding(3, max_depth=2, random_state=4, min_samples_leaf=.1, min_weight_fraction_leaf=.2)
        .fit(x, sample_weight=weights), Embedding,
    )
    assert_type(embedding.n_features_out_, int)
    assert_type(embedding.sparse_output_, bool)
    assert_type(embedding.apply(query), NDArray[np.intp])
    assert_type(embedding.get_feature_names_out(), NDArray[np.object_])
    z = assert_type(embedding.transform(query), _DenseOrCSR)
    assert z.shape == (7, embedding.n_features_out_)
    assert_type(embedding.fit_transform(z, sample_weight=2.), _DenseOrCSR)

    tree = assert_type(
        ClassTree(max_depth=np.int64(3), min_samples_leaf=.1, min_weight_fraction_leaf=.15, random_state=4).fit(
            x, labels, sample_weight=weights
        ),
        ClassTree,
    )
    assert_type(tree.classes_, NDArray[Any] | list[NDArray[Any]])
    assert_type(tree.n_classes_, int | NDArray[np.intp] | list[int])
    assert_type(tree.n_outputs_, int)
    assert_type(tree.min_weight_fraction_leaf, float)
    assert_type(tree.feature_importances_, NDArray[np.float64])
    assert_type(tree.predict(query), NDArray[Any])
    p = assert_type(tree.predict_proba(query), Probabilities)
    assert_type(tree.predict_log_proba(query), Probabilities)
    assert_type(tree.apply(query), NDArray[np.intp])
    assert_type(tree.score(x, labels), float)
    assert_type(tree.get_depth(), int)
    assert_type(tree.get_n_leaves(), int)
    assert isinstance(p, np.ndarray) and p.shape == (len(query), 3)
    indicator = np.column_stack([labels == 0, labels == 1])
    multi = assert_type(tree.fit(x, indicator), ClassTree)
    blocks = assert_type(multi.predict_proba(query), Probabilities)
    assert isinstance(blocks, list) and blocks[1].shape == (len(query), 2)
    assert_type(multi.score(x, indicator, weights), float)

    forest = assert_type(
        Regressor(n_estimators=np.int64(7), min_weight_fraction_leaf=.2, max_features=.7, random_state=11)
        .fit(x, target),
        Regressor,
    )
    assert_type(forest.predict(query), NDArray[np.float64])
    assert_type(forest.apply(query), NDArray[np.intp])
    assert_type(forest.score(x, target, sample_weight=weights), float)
    assert_type(forest.feature_importances_, NDArray[np.float64])
    assert forest.apply(query).shape == (len(query), 7)

    boost = assert_type(Boost(n_estimators=4, min_weight_fraction_leaf=.1, random_state=1).fit(x, labels), Boost)
    assert_type(boost.n_trees_per_iteration_, int)
    assert_type(boost.train_score_, NDArray[np.float64])
    assert_type(next(boost.staged_predict(query)), NDArray[Any])
    assert_type(next(boost.staged_predict_proba(query)), NDArray[np.float64])
    assert boost.apply(query).shape == (7, 4, 3)
    reg = GradientBoostingRegressor(n_estimators=2, random_state=0).fit(x, target, weights)
    assert_type(next(reg.staged_predict(query)), NDArray[np.float64])

    assert_type(DecisionTreeRegressor(random_state=5).fit(x, target).predict(query), NDArray[np.float64])
    assert_type(ExtraTreeRegressor(random_state=5).fit(x, target).apply(query), NDArray[np.intp])
    assert_type(ExtraTreeClassifier(random_state=5).fit(x, labels).predict_proba(query), Probabilities)
    assert_type(RandomForestClassifier(5, random_state=5).fit(x, labels).predict(query), NDArray[Any])
    assert_type(RandomForestRegressor(5, random_state=5).fit(x, target).predict(query), NDArray[np.float64])
    assert_type(ExtraTreesClassifier(5, random_state=5).fit(x, indicator).predict_proba(query), Probabilities)
    bag = assert_type(Bag(n_estimators=32, random_state=0, oob_score=np.bool_(True)).fit(x, labels), Bag)
    assert_type(bag.n_classes_, int)
    assert_type(bag.oob_score_, float)
    assert_type(bag.oob_counts_, NDArray[np.uintp])
    assert_type(bag.oob_decision_function_, NDArray[np.float64])
    assert_type(bag.estimators_features_, list[NDArray[np.intp]])
    assert_type(bag.predict_proba(query), NDArray[np.float64])
    assert bag.predict(query).shape == (7,)
    bag_reg = BaggingRegressor(n_estimators=32, random_state=0, oob_score=True).fit(x, target)
    assert_type(bag_reg.predict(query), NDArray[np.float64])
    assert_type(bag_reg.oob_prediction_, NDArray[np.float64])
    ada = assert_type(Ada(n_estimators=3, random_state=0).fit(x, labels), Ada)
    assert_type(ada.estimator_weights_, NDArray[np.float64])
    assert_type(ada.predict_proba(query), NDArray[np.float64])
    assert ada.decision_function(query).shape == (7, 3)
    r2 = AdaBoostRegressor(n_estimators=4, random_state=0).fit(x, target, weights)
    assert_type(r2.estimator_errors_, NDArray[np.float64])
    assert_type(r2.predict(query), NDArray[np.float64])

    if TYPE_CHECKING:
        ClassTree(max_depth="deep")  # type: ignore[arg-type]
        Regressor(n_estimators="many")  # type: ignore[arg-type]
        tree.fit(x)  # type: ignore[call-arg]
        forest.predict()  # type: ignore[call-arg]


if __name__ == "__main__":
    check()
