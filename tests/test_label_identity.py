"""Classification across batches and response arrays with different dtypes."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal

import sklearn_rust as rust


online = [rust.BernoulliNB, rust.MultinomialNB, rust.ComplementNB, rust.CategoricalNB,
          rust.GaussianNB, rust.SGDClassifier, rust.Perceptron, rust.MLPClassifier]


def _classifier(kind):
    if kind is rust.MLPClassifier:
        return kind(hidden_layer_sizes=(), random_state=0, shuffle=False)
    if kind in (rust.SGDClassifier, rust.Perceptron):
        return kind(random_state=0, shuffle=False)
    return kind()


def _response(model, x):
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return model.predict_proba(x)


@pytest.mark.parametrize("kind", online)
@pytest.mark.parametrize("declaration,batch", [(np.int64, np.uint64), (np.uint64, np.int64)])
def test_adjacent_labels_share_neither_counts_nor_updates(kind, declaration, batch):
    x = np.array([[0., 2.], [2., 0.], [0., 3.], [3., 0.]])
    classes = np.array([2**62, 2**62 + 1], dtype=declaration)
    ids = np.array([0, 1, 0, 1])
    actual, small = _classifier(kind), _classifier(kind)
    # The second batch repeats the same vocabulary in a different dtype.
    for labels, declared in [(classes[ids].astype(batch), classes[::-1]),
                             (classes[ids], classes.astype(batch))]:
        actual.partial_fit(x, labels, classes=declared)
        small.partial_fit(x, ids, classes=[0, 1])
        assert_array_equal(actual.classes_, classes, strict=True)
        assert_array_equal(_response(actual, x), _response(small, x))
        assert_array_equal(actual.predict(x), classes[small.predict(x)])
        if hasattr(actual, "class_count_"):
            assert_array_equal(actual.class_count_, small.class_count_)


@pytest.mark.parametrize("kind", online)
@pytest.mark.parametrize("redeclare", [False, True])
def test_rounded_class_cannot_enter_an_existing_stream(kind, redeclare):
    x = np.array([[0., 2.], [2., 0.], [0., 3.], [3., 0.]])
    classes = np.array([0, 2**53 + 1])
    y = classes[[0, 1, 0, 1]]
    model = _classifier(kind).partial_fit(x, y, classes=classes)
    before = _response(model, x).copy()
    clock = getattr(model, "t_", None)
    with pytest.raises(ValueError):
        if redeclare:
            model.partial_fit(x, np.zeros(len(x), dtype=int), classes=classes.astype(float))
        else:
            model.partial_fit(x, y.astype(float))
    assert_array_equal(model.classes_, classes, strict=True)
    assert_array_equal(_response(model, x), before)
    assert getattr(model, "t_", None) == clock


def test_warm_mlp_rejects_a_rounded_vocabulary():
    x = np.arange(8.)[:, None]
    y = np.array([0, 2**53 + 1] * 4)
    model = rust.MLPClassifier(hidden_layer_sizes=(), warm_start=True, random_state=0,
                               max_iter=1).fit(x, y)
    before = model.predict_proba(x)
    with pytest.raises(ValueError, match="same classes"):
        model.fit(x, y.astype(float))
    assert_array_equal(model.predict_proba(x), before)


@pytest.mark.parametrize("scoring", ["accuracy", "neg_log_loss"])
def test_logistic_cv_score_uses_the_original_class_positions(scoring):
    x = np.tile([[-1.], [1.]], (6, 1))
    y = np.array([2**53, 2**53 + 1] * 6)
    model = rust.LogisticRegressionCV(alphas=[1.], cv=2, scoring=scoring).fit(x, y)
    assert model.score(x, y.astype(np.uint64)) == model.score(x, y)
    with pytest.raises(ValueError, match="known labels"):
        model.score(x, y + 2)
