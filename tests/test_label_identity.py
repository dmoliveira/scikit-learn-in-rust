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


def test_wrong_labels_do_not_become_perfect_predictions_during_joint_encoding():
    a = 2**53
    y = np.array([a, a + 1, a, a + 1])
    wrong = y[::-1].astype(np.uint64)
    assert rust.metrics.accuracy_score(y, wrong) == 0.
    assert rust.metrics.balanced_accuracy_score(y, wrong) == 0.
    assert rust.metrics.f1_score(y, wrong, pos_label=a + 1) == 0.
    # The float denotes exactly the first ID, not its integer neighbor.
    assert rust.metrics.f1_score(y, y[::-1], pos_label=float(a)) == 0.
    with pytest.raises(ValueError, match="finite"):
        rust.metrics.accuracy_score(y[:1], [np.inf])


@pytest.mark.parametrize("a,b", [("ok", "ok\0"), (b"\xff", b"\xff\0")])
def test_final_nul_is_part_of_a_class_key_in_training_and_scoring(a, b):
    x = np.tile([[3., 0.], [0., 3.]], (2, 1))
    labels = [a, b, a, b]
    model = rust.MultinomialNB().partial_fit(x, labels, classes=[b, a])
    model.partial_fit(x[:1], [a])
    assert model.classes_.tolist() == [a, b]
    assert model.predict(x).tolist() == labels
    assert model.score(x[:1], [a]) == 1.
    assert rust.metrics.accuracy_score(labels, labels[::-1]) == 0.
    assert rust.metrics.balanced_accuracy_score(labels, [a] * 4) == .5
    assert rust.metrics.f1_score(labels, [a, b, b, b], pos_label=b) == .8
    with pytest.raises(ValueError, match="known labels"):
        model.partial_fit(x[:1], [b + b[-1:]])
    assert model.class_count_.tolist() == [3., 2.]


class _Probabilities:
    def __init__(self, classes):
        self.classes_ = classes

    def predict_proba(self, X):
        return np.column_stack([1 - X[:, 0], X[:, 0]])


@pytest.mark.parametrize("metric", ["accuracy", "balanced_accuracy", "f1"])
def test_threshold_scores_keep_mixed_integer_ids_distinct(metric):
    x = np.array([[.1], [.3], [.7], [.9]])
    classes = np.array([2**53, 2**53 + 1])
    y = classes[[0, 0, 1, 1]].astype(np.uint64)
    model = rust.TunedThresholdClassifierCV(_Probabilities(classes), scoring=metric, cv="prefit",
                                            refit=False, thresholds=[0., .5, 1.],
                                            store_cv_results=True).fit(x, y)
    assert model.best_threshold_ == .5
    assert_array_equal(model.cv_results_["scores"], [2 / 3, 1., 0.] if metric == "f1" else [.5, 1., .5])
    assert_array_equal(model.predict(x), y)


def test_threshold_admission_distinguishes_a_rounded_key_from_the_fitted_label():
    x = np.array([[.1], [.9]])
    base = _Probabilities(np.array([0, 2**53 + 1]))
    bad = float(2**53)
    with pytest.raises(ValueError, match="pos_label"):
        rust.FixedThresholdClassifier(base, pos_label=bad).predict(x)
    tuned = rust.TunedThresholdClassifierCV(base, cv="prefit", refit=False, thresholds=[0., .5])
    tuned.fit(x, base.classes_)
    with pytest.raises(ValueError, match="holdout labels"):
        tuned.fit(x, [0., bad])
    assert_array_equal(tuned.predict(x), base.classes_)


def test_self_training_rejects_rounded_probability_keys():
    class Rounded(rust.GaussianNB):
        def fit(self, X, y):
            super().fit(X, y)
            self.classes_ = self.classes_.astype(float)
            return self

    x = np.arange(6.)[:, None]
    y = np.array([0, 0, -1, -1, 2**53 + 1, 2**53 + 1])
    with pytest.raises(ValueError, match="class order"):
        rust.SelfTrainingClassifier(Rounded()).fit(x, y)


@pytest.mark.parametrize("kind", online)
@pytest.mark.parametrize("low", [-1, 0])
def test_python_sequences_spanning_the_signed_limit_survive_late_classes(kind, low):
    vocabulary = [low, 2**63, 2**63 + 1]
    x = np.array([[1., 3., 0.], [2., 1., 0.], [0., 1., 3.], [1., 2., 2.]])
    actual, small = _classifier(kind), _classifier(kind)
    for ids in [[0, 2, 2, 0], [1, 2, 0, 1]]:
        actual.partial_fit(x, [vocabulary[i] for i in ids], classes=vocabulary)
        small.partial_fit(x, ids, classes=[0, 1, 2])
        assert actual.classes_.tolist() == vocabulary
        assert_array_equal(_response(actual, x), _response(small, x))


@pytest.mark.parametrize("model", [
    rust.DummyClassifier(),
    rust.HistGradientBoostingClassifier(max_iter=1, random_state=0),
    rust.VotingClassifier([("d", rust.DummyClassifier())]),
    rust.StackingClassifier([("d", rust.DummyClassifier())], cv=2),
    rust.CalibratedClassifierCV(rust.DummyClassifier(), cv=2),
    rust.GridSearchCV(rust.DummyClassifier(), {}, cv=2),
    rust.RFECV(rust.RidgeClassifier(), cv=2),
    rust.TargetEncoder(smooth=0., cv=2),
])
def test_classification_wrappers_keep_wide_ids_before_any_split_or_refit(model):
    x = np.tile(np.eye(3), (4, 1))
    vocabulary = [0, np.int64(2**62), np.uint64(2**62 + 1)]
    model.fit(x, vocabulary * 4)
    assert model.classes_.tolist() == list(map(int, vocabulary))


@pytest.mark.parametrize("value", [np.int64(2**53 + 1), 2**53 + 1])
def test_numeric_lists_retain_original_integer_and_float_keys(value):
    values = [float(2**53), value]
    model = rust.DummyClassifier().fit([[1.], [2.]], values)
    assert model.classes_.tolist() == [2**53, 2**53 + 1]
    assert rust.metrics.accuracy_score(values, values[::-1]) == 0.
    with pytest.raises(ValueError, match="discrete"):
        model.fit([[1.], [2.]], [.5, value])


def test_boxed_scalars_do_not_reenter_numpy_float_comparisons():
    values = np.array([np.int64(2**53 + 1), np.float64(2**53)], dtype=object)
    x = np.array([[1., 0.], [0., 1.]])
    model = rust.MultinomialNB().fit(x, values)
    assert model.classes_.tolist() == [2**53, 2**53 + 1]
    assert model.score(x, values[::-1]) == 0.
    assert isinstance(values[0], np.int64)
    with pytest.raises(ValueError, match="finite"):
        rust.metrics.accuracy_score([np.inf, 2**53 + 1], values)
    assert rust.TargetEncoder().fit(x, [.5, 2**53 + 1]).target_type_ == "continuous"
    with np.errstate(over="raise"):
        assert model.fit(x, [np.float16(1), np.float16(2)]).classes_.dtype == np.float16


def test_threshold_decoding_indexes_the_original_object_vocabulary():
    x = np.array([[.1], [.7], [.9]])
    values = [-3, 2**63 + 1]
    base = _Probabilities(np.asarray(values, dtype=object))
    y = [-3, 2**63 + 1, 2**63 + 1]
    fixed = rust.FixedThresholdClassifier(base, pos_label=-3)
    tuned = rust.TunedThresholdClassifierCV(base, cv="prefit", refit=False, thresholds=[0., .5])
    assert fixed.predict(x).tolist() == y
    assert tuned.fit(x, y).best_threshold_ == .5
    assert tuned.predict(x).tolist() == y


def test_self_training_decodes_original_keys_and_preserves_the_unknown_marker():
    x = np.arange(5.)[:, None]
    values = [2**63, 2**63 + 1, -1, 2**63, 2**63 + 1]
    model = rust.SelfTrainingClassifier(rust.GaussianNB(), max_iter=0).fit(x, values)
    assert model.transduction_.tolist() == values
    assert model.classes_.tolist() == [2**63, 2**63 + 1]


@pytest.mark.parametrize("bad", [
    [-1, 0], [0, 2], np.array([2**64 - 1, 0], dtype=np.uint64),
    [0., 1.25], [1., -.2], ["1", "0"], [np.nan, 1.],
])
def test_class_codes_are_checked_before_indexing_or_narrowing(bad):
    y = ["cat", "dog"] * 3
    x = np.arange(6.)[:, None]
    encoder = rust.LabelEncoder().fit(y)
    with pytest.raises(ValueError):
        encoder.inverse_transform(bad)
    stack = rust.StackingClassifier([("d", rust.DummyClassifier())], cv=2).fit(x, y)
    stack.final_estimator_.predict = lambda _: bad
    with pytest.raises(ValueError, match="class ind"):
        stack.predict(x[:2])


def test_predictions_have_one_integer_class_per_row_and_are_never_masks():
    x = np.arange(6.)[:, None]
    y = [2**63, 2**63 + 1] * 3
    stack = rust.StackingClassifier([("d", rust.DummyClassifier())], cv=2).fit(x, y)
    for bad in [[1], [1, 0, 1], [[1, 0], [0, 1]], [False, True]]:
        stack.final_estimator_.predict = lambda _: bad
        with pytest.raises(ValueError):
            stack.predict(x[:2])
    raw = np.ndarray((2,), dtype=np.intp, buffer=bytearray(17), offset=1)
    raw[:] = [1, 0]
    encoder = rust.LabelEncoder().fit(y)
    for ids in (raw, raw.astype(">u8"), [np.int64(1), np.uint64(0)]):
        stack.final_estimator_.predict = lambda _: ids
        assert stack.predict(x[:2]).tolist() == [2**63 + 1, 2**63]
        assert encoder.inverse_transform(ids).tolist() == [2**63 + 1, 2**63]
    assert encoder.inverse_transform([False, True]).tolist() == y[:2]
    assert encoder.inverse_transform([]).size == 0


@pytest.mark.parametrize("values,expected", [
    ([3, 7], [3, 7]),
    ([2**53, 2**53 + 2], [2**53, 2**53 + 2]),
    ([2**62, 2**62 + 1], [0, 1]),
    (["a", "b"], [0, 1]),
])
def test_prefit_stack_uses_one_lossless_hard_prediction_scale(values, expected):
    class Record(rust.DummyClassifier):
        def fit(self, X, y):
            self.inputs_ = X.copy()
            return super().fit(X, y)

    x = np.arange(6.)[:, None]
    y = values * 3
    member = rust.KNeighborsClassifier(1).fit(x, y)
    stack = rust.StackingClassifier([("member", member)], Record(), cv="prefit",
                                    stack_method="predict", passthrough=True).fit(x, y)
    assert stack.final_estimator_.inputs_[:, 0].tolist() == expected * 3
    # A query containing just one label must use the same coding as the fit.
    assert stack.transform(x[1::2])[:, 0].tolist() == [expected[1]] * 3
    member.predict = lambda X: np.full(len(X), 19)
    with pytest.raises(ValueError, match="known labels"):
        stack.transform(x)
