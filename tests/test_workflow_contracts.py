"""Cross-step contracts with deliberately different training and inference rows."""
import copy
import json
import pickle
import subprocess
import sys

import numpy as np
import pytest

import sklearn_rust as rust


def test_scorers_select_the_requested_column_or_sign_after_scaling():
    metrics = pytest.importorskip("sklearn.metrics")
    train = np.array([[-3.], [-2.], [-1.], [1.], [2.], [3.]])
    query = np.array([[-2.], [1.], [-1.], [3.]])
    labels = np.array([3, 3, 41, 41])
    model = rust.Pipeline([("scale", rust.StandardScaler()), ("end", rust.LogisticRegression())])
    model.fit(train, [3, 3, 3, 41, 41, 41])
    # Three of the four opposite-class pairs have the right order.
    assert metrics.get_scorer("roc_auc")(model, query, labels) == pytest.approx(.75)
    expected = model.predict_log_proba(query)[np.arange(4), [0, 0, 1, 1]].mean()
    assert metrics.get_scorer("neg_log_loss")(model, query, labels) == pytest.approx(expected)
    for method in ("predict_proba", "decision_function"):
        first = metrics.make_scorer(metrics.average_precision_score, response_method=method, pos_label=3)
        # The first class ranks first and third, not second and fourth.
        assert first(model, query, labels) == pytest.approx((1. + 2 / 3) / 2)


def test_optional_responses_survive_wrapping_an_estimator_or_a_pipeline():
    metrics = pytest.importorskip("sklearn.metrics")
    x = np.tile([[-3.], [-2.], [-1.], [1.], [2.], [3.]], (2, 1))
    y = np.tile([3, 3, 3, 41, 41, 41], 2)
    template = rust.Pipeline([("scale", rust.StandardScaler()), ("end", rust.LogisticRegression())])
    models = [
        rust.GridSearchCV(template, {"end__alpha": [.5, 1.]}, cv=2),
        rust.FixedThresholdClassifier(template),
        rust.StackingClassifier([("pipe", template)], cv=2),
        rust.VotingClassifier([("pipe", template)], voting="soft"),
        rust.SGDClassifier(loss="log_loss", random_state=42),
    ]
    if hasattr(rust._native, "FerroSvc"):
        models.append(rust.SVC(probability=True))
    for model in models:
        model.fit(x, y)
        if hasattr(model, "predict_log_proba"):
            np.testing.assert_allclose(np.exp(model.predict_log_proba(x)), model.predict_proba(x))
        for name in ("predict_proba", "decision_function"):
            if name == "decision_function" and isinstance(model, rust.VotingClassifier):
                continue  # A soft vote only combines probabilities.
            # A first-class binary scorer needs column 0 or the negated margin.
            direct = getattr(model, name)(x)
            first = direct[:, 0] if direct.ndim == 2 else -direct
            scorer = metrics.make_scorer(metrics.average_precision_score, response_method=name, pos_label=3)
            expected = metrics.average_precision_score(y, first, pos_label=3)
            assert scorer(model, x, y) == pytest.approx(expected), (type(model).__name__, name)
    assert not hasattr(template, "classes_")


def test_pipeline_input_tags_describe_raw_data_and_follow_replacements():
    get_tags = pytest.importorskip("sklearn.utils").get_tags
    model = rust.Pipeline([("skip", "passthrough"),
                           ("first", rust.TfidfVectorizer(sparse_output=True)),
                           ("end", rust.TruncatedSVD(random_state=42))])
    raw = get_tags(model).input_tags
    assert raw.string and not raw.two_d_array and not raw.sparse
    model.set_params(first=rust.SimpleImputer(), end=rust.RidgeClassifier())
    raw = get_tags(model).input_tags
    assert raw.two_d_array and raw.allow_nan and not raw.string
    assert model.fit([[0.], [np.nan], [2.]], [5, 5, 7]).predict([[np.nan]]).item() == 5
    model.set_params(first=rust.StandardScaler())
    assert not get_tags(model).input_tags.allow_nan
    nested = rust.Pipeline([("scale", rust.StandardScaler()), ("fill", rust.SimpleImputer())])
    model.set_params(first=nested)
    assert get_tags(model).input_tags.allow_nan
    assert model.fit([[0.], [np.nan], [2.]], [5, 5, 7]).predict([[np.nan]]).item() == 5
    model.set_params(first="passthrough")
    assert get_tags(model).input_tags.sparse


@pytest.mark.parametrize("classifier", [rust.RidgeClassifier, rust.LogisticRegression])
def test_dense_and_sparse_complex_features_never_silently_lose_the_imaginary_part(classifier):
    csr = pytest.importorskip("scipy.sparse").csr_matrix
    x = np.array([[0., 3.], [1., 2.], [3., 4.], [5., 6.]])
    y = np.array([1, 1, 3, 3])
    model = classifier().fit(x, y)
    for values in (x + 2j, np.asarray(x + 2j, dtype=object), csr(x + 2j)):
        with pytest.raises(ValueError, match="Complex"):
            model.fit(values, y)
        with pytest.raises(ValueError, match="Complex"):
            model.predict(values)
    with pytest.raises(ValueError, match="Complex"):
        model.fit(x, y + 1j)
    with pytest.raises(ValueError, match="continuous"):
        model.fit(x, y + .5)
    with pytest.raises(ValueError, match="one label"):
        model.fit(x, np.c_[y, y])
    with pytest.warns(pytest.importorskip("sklearn.exceptions").DataConversionWarning):
        observed = classifier().fit(x, y[:, None]).predict(x)
    np.testing.assert_array_equal(observed, model.predict(x))
    scalar = classifier().fit(x, y, sample_weight=2.)
    vector = classifier().fit(csr(x), y, sample_weight=np.full(len(y), 2.))
    np.testing.assert_allclose(scalar.decision_function(x), vector.decision_function(x), atol=1e-10)


@pytest.mark.parametrize("first", [rust.SimpleImputer, rust.StandardScaler])
def test_dense_prefix_rejects_invalid_shapes_before_replacing_training_state(first):
    model = rust.Pipeline([("inputs", first()), ("ridge", rust.RidgeClassifier())])
    x, y = np.array([[0., 3.], [1., 2.], [3., 4.], [5., 6.]]), [3, 3, 7, 7]
    predictions = model.fit(x, y).predict(x)
    for bad, message in [(x[:, 0], "Reshape"), (x[:, :0], "0 feature"),
                         (x + 2j, "Complex"), (np.full_like(x, np.inf), "inf|finite")]:
        with pytest.raises(ValueError, match=message):
            model.fit(bad, y)
    np.testing.assert_array_equal(model.predict(x), predictions)
    with pytest.raises(ValueError, match="expecting 2 features"):
        model.decision_function(x[:, :1])


def test_pipeline_capabilities_follow_replacement_and_fitted_column_order():
    clone = pytest.importorskip("sklearn.base").clone
    source = rust.Pipeline([("encode", rust.OrdinalEncoder()), ("end", "passthrough")])
    assert not hasattr(source, "predict")
    assert not hasattr(source, "score")
    model = clone(source).set_params(encode__handle_unknown="use_encoded_value",
                                     encode__unknown_value=-1)
    assert source.get_params()["encode__handle_unknown"] == "error"
    train = [["Oslo", "wet"], ["Espoo", "wet"], ["Oslo", "dry"]]
    assert model.fit(train) is model
    np.testing.assert_array_equal(model.transform([["New York", "wet"]]), [[-1, 1]])
    np.testing.assert_array_equal(model.get_feature_names_out(["city", "weather"]),
                                  ["city", "weather"])
    with pytest.raises(ValueError):
        model.get_feature_names_out(["city"])
    model.set_params(end=rust.RidgeClassifier())
    assert hasattr(model, "predict") and hasattr(model, "decision_function")
    assert not hasattr(model, "predict_proba")
    assert not hasattr(model, "transform") and not hasattr(model, "fit_transform")
    assert model.__sklearn_tags__().transformer_tags is None
    with pytest.raises(AttributeError, match="end"):
        model.get_feature_names_out(["city", "weather"])


def test_disabled_final_step_cannot_hide_an_unfitted_prefix():
    model = rust.Pipeline([("scale", rust.StandardScaler()), ("end", None)])
    assert not model.__sklearn_is_fitted__()
    np.testing.assert_allclose(model.fit_transform([[1.], [3.]]), [[-1.], [1.]])
    assert model.__sklearn_is_fitted__()
    model.set_params(scale="passthrough")
    with pytest.raises(ValueError, match="input_features"):
        model.get_feature_names_out()
    np.testing.assert_array_equal(model.get_feature_names_out(["value"]), ["value"])


def test_clone_and_search_use_the_subclass_constructor_even_after_fit():
    clone = pytest.importorskip("sklearn.base").clone
    from sklearn.model_selection import GridSearchCV

    class Threshold(rust.RidgeClassifier):
        def __init__(self, *, threshold=0., **kwargs):
            super().__init__(**kwargs)
            self.threshold = threshold

        def predict(self, X):
            positive = self.decision_function(X) > self.threshold
            return self.classes_[positive.astype(int)]

    class FixedIntercept(Threshold):
        def __init__(self, alpha=1., *, threshold=0.):
            super().__init__(alpha=alpha, threshold=threshold, fit_intercept=False)

    x = np.tile([[-1.], [1.]], (6, 1))
    y = np.tile([3, 41], 6)
    first = Threshold(alpha=.3, threshold=2., class_weight={3: 1.})
    fresh = clone(first.fit(x, y))
    assert not hasattr(fresh, "classes_")
    assert fresh.get_params(deep=False) == dict(alpha=.3, threshold=2., fit_intercept=True,
                                               class_weight={3: 1.})
    fresh.class_weight[3] = 4.
    assert first.class_weight == {3: 1.}
    narrow = FixedIntercept(.3, threshold=2.)
    assert clone(narrow).get_params() == {"alpha": .3, "threshold": 2.}
    with pytest.raises(ValueError, match="fit_intercept"):
        narrow.set_params(fit_intercept=True)

    grid = {"end__threshold": [2., 0.]}
    for estimator in (first, narrow):
        model = rust.Pipeline([("end", estimator)])
        for search in (GridSearchCV, rust.GridSearchCV):
            result = search(model, grid, cv=3).fit(x, y)
            np.testing.assert_allclose(result.cv_results_["mean_test_score"], [.5, 1.])
            np.testing.assert_array_equal(result.predict(x), y)
            assert estimator.threshold == 2.


def test_replace_steps_then_member_then_setting_independent_of_keyword_order():
    model = rust.Pipeline([("old", "passthrough")])
    steps = [("new", "passthrough")]
    model.set_params(new__alpha=.25, new=rust.RidgeClassifier(), steps=steps)
    assert model.named_steps["new"].alpha == .25
    assert steps == [("new", "passthrough")]


def test_skipped_prefix_keeps_precomputed_training_columns_in_each_fold():
    get_tags = pytest.importorskip("sklearn.utils").get_tags
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV

    x = np.arange(-3., 6.)
    gram = np.outer(x, x)
    model = rust.Pipeline([("empty", None), ("skip", "passthrough"),
                           ("kernel", rust.KernelRidge(kernel="precomputed"))])
    assert get_tags(model).input_tags.pairwise
    alphas = [.1, 1.]
    search = rust.GridSearchCV(model, {"kernel__alpha": alphas}, cv=3).fit(gram, x)
    control = GridSearchCV(KernelRidge(kernel="precomputed"), {"alpha": alphas}, cv=3).fit(gram, x)
    np.testing.assert_allclose(search.cv_results_["mean_test_score"],
                               control.cv_results_["mean_test_score"], atol=1e-12)
    assert search.best_estimator_.n_features_in_ == len(x)
    model.set_params(kernel__kernel="linear")
    assert not get_tags(model).input_tags.pairwise


def test_stored_zero_is_not_missing_and_sparse_paths_have_explicit_limits():
    csr = pytest.importorskip("scipy.sparse").csr_matrix
    x = np.array([[0., 2.], [2., 0.], [4., 2.], [8., 0.]])
    # Store every entry, including zeros. Eliminating them must preserve the fit.
    stored = csr((x.ravel(), np.tile([0, 1], 4), np.arange(0, 9, 2)), shape=x.shape)
    assert stored.nnz > csr(x).nnz
    y = [7, 7, 9, 9]
    for cls in (rust.RidgeClassifier, rust.LogisticRegression):
        dense = cls().fit(x, y)
        for features in (stored, csr(x)):
            sparse = cls().fit(features, y)
            np.testing.assert_allclose(sparse.decision_function(features),
                                       dense.decision_function(x), atol=1e-9)
        missing = x.copy()
        missing[0, 0] = np.nan
        for features in (missing, csr(missing)):
            with pytest.raises(ValueError):
                cls().fit(features, y)
        filled = rust.SimpleImputer().fit_transform(missing)
        assert filled[0, 0] == pytest.approx(14 / 3)
        assert filled[1, 1] == 0.
    with pytest.raises((TypeError, ValueError)):
        rust.SimpleImputer().fit(stored)


@pytest.mark.parametrize("sparse", [False, True])
def test_weight_domains_across_classification_and_robust_regression(sparse):
    x = np.array([[0., 1.], [1., 2.], [2., 0.], [3., 1.]])
    if sparse:
        x = pytest.importorskip("scipy.sparse").csr_matrix(x)
    for cls in (rust.RidgeClassifier, rust.LogisticRegression):
        with pytest.raises(ValueError, match="positive mass"):
            cls(class_weight={7: 0., 9: 0.}).fit(x, [7, 7, 9, 9])
        with pytest.raises(ValueError, match="nonnegative"):
            cls().fit(x, [7, 7, 9, 9], sample_weight=[1., 1., -1., 1.])
    weights = [0., 1., 0., 0.]
    # With a single positive row a random subset may have no effective data.
    with pytest.raises(ValueError, match="zero mass"):
        rust.RANSACRegressor(random_state=42).fit(x, [1., 2., 3., 4.], sample_weight=weights)
    fit = rust.RANSACRegressor(random_state=42, min_samples=4).fit(
        x, [1., 2., 3., 4.], sample_weight=weights)
    np.testing.assert_allclose(fit.predict(x), [2.] * 4)


def test_fitting_weights_and_evaluation_weights_ask_different_questions():
    pipeline = pytest.importorskip("sklearn.pipeline").Pipeline
    from sklearn.linear_model import RidgeClassifier
    from sklearn.preprocessing import StandardScaler

    x = np.array([[-2., 0.], [-1., 1.], [-1., 0.], [1., 1.], [2., 0.], [3., 1.]])
    y = [3, 3, 3, 41, 41, 3]
    train = [1., 0., 1., 2., 3., 0.]
    evaluation = [1., 1., 1., 1., 1., 5.]
    model = rust.Pipeline([("scale", rust.StandardScaler()), ("ridge", rust.RidgeClassifier())])
    ref = pipeline([("scale", StandardScaler()), ("ridge", RidgeClassifier())])
    for estimator in (ref, model):
        estimator.fit(x, y, ridge__sample_weight=train)
        # Both zero-weight training rows are errors. They still count on evaluation.
        np.testing.assert_allclose(estimator.named_steps["scale"].mean_, [1 / 3, 1 / 2])
        np.testing.assert_array_equal(estimator.predict(x), [3, 41, 3, 41, 41, 41])
        assert estimator.score(x, y) == pytest.approx(4 / 6)
        assert estimator.score(x, y, sample_weight=train) == 1.
        assert estimator.score(x, y, sample_weight=evaluation) == pytest.approx(4 / 10)
    np.testing.assert_allclose(model.decision_function(x), ref.decision_function(x), atol=1e-12)
    for invalid in (train[:-1], np.ones((6, 1)), np.zeros(6), [-1.] * 6, [np.nan] * 6,
                    [1. + 1.j] * 6, [np.finfo(float).max] * 6):
        with pytest.raises(ValueError):
            model.score(x, y, sample_weight=invalid)


def test_weighted_accuracy_keeps_the_exact_label_and_row_together():
    base = 2**53
    actual = np.array([base, base, base + 1, base + 1], dtype=np.int64)
    predicted = np.array([base + 1, base, base, base + 1], dtype=np.uint64)
    weights = np.arange(8.)[::2]
    assert rust.metrics.accuracy_score(actual, predicted, sample_weight=weights) == pytest.approx(8 / 12)
    assert rust.metrics.accuracy_score(actual, predicted, sample_weight=weights[::-1]) == pytest.approx(4 / 12)
    assert rust.metrics.accuracy_score(actual[:, None], predicted, sample_weight=weights) == pytest.approx(8 / 12)


def test_multilabel_accuracy_counts_a_row_only_when_every_label_matches():
    sparse = pytest.importorskip("scipy.sparse")
    actual = [[1, 0, 1], [1, 0, 0], [0, 0, 0], [1, 1, 0]]
    predicted = [[1, 0, 1], [1, 1, 0], [0, 0, 1], [1, 1, 0]]
    for a in (actual, sparse.coo_array(actual)):
        for b in (np.asarray(predicted, dtype=bool), sparse.csc_matrix(predicted)):
            assert rust.metrics.accuracy_score(a, b) == .5
            assert rust.metrics.accuracy_score(a, b, sample_weight=[1., 1., 1., 5.]) == .75
    for bad in (actual[:-1], [actual[0]], np.ones((4, 1)), np.eye(4), np.full((4, 3), .5)):
        with pytest.raises(ValueError):
            rust.metrics.accuracy_score(actual, bad)
    for bad in ([0.] * 4, [1., -1., 1., 1.], np.ones((4, 3))):
        with pytest.raises(ValueError):
            rust.metrics.accuracy_score(actual, predicted, sample_weight=bad)


def test_sparse_multilabel_accuracy_compares_coordinates_without_expanding_rows(monkeypatch):
    sparse = pytest.importorskip("scipy.sparse")
    # One duplicated coordinate sums to one. A stored zero is absent.
    a = sparse.csr_matrix(([.75, .25, 0.], [9, 9, 6], [0, 2, 3]), shape=(2, 100_000_000))
    b = sparse.csr_array(([1, 1], [9, 5], [0, 1, 2]), shape=a.shape)

    def reject_dense(*args, **kwargs):
        pytest.fail("expanded the sparse labels")

    for cls in (sparse.csr_matrix, sparse.csr_array):
        monkeypatch.setattr(cls, "toarray", reject_dense)
    assert rust.metrics.accuracy_score(a, b, sample_weight=[1., 3.]) == .25
    np.testing.assert_array_equal(a.data, [.75, .25, 0.])


def test_fit_transform_routes_nested_weights_to_each_distance_map():
    def distance():
        return rust.KMeans(n_clusters=1, init=[[0.]], n_init=1, random_state=42)

    first, second = distance(), distance()
    model = rust.Pipeline([("inner", rust.Pipeline([("map", first)])), ("outer", second)])
    x = [[0.], [2.], [8.]]
    args = dict(inner__map__sample_weight=[1., 1., 0.], outer__sample_weight=[1., 0., 2.])
    output = model.fit_transform(x, **args)
    # First distances: 1, 1, 7. Center them at (1 + 2*7) / 3 = 5.
    np.testing.assert_allclose(first.cluster_centers_, [[1.]])
    np.testing.assert_allclose(second.cluster_centers_, [[5.]])
    np.testing.assert_allclose(output, [[4.], [4.], [2.]])
    np.testing.assert_allclose(model.fit(x, **args).transform(x), output)


def test_bad_weight_destinations_fail_before_fitting_the_prefix():
    scale = rust.StandardScaler()
    x, y = [[0.], [1.]], [3, 7]
    model = rust.Pipeline([("scale", scale), ("skip", None), ("ridge", rust.RidgeClassifier())])
    for key in ("sample_weight", "skip__sample_weight", "other__sample_weight", "ridge__"):
        with pytest.raises(ValueError, match=key):
            model.fit(x, y, **{key: [1., 1.]})
    for name in ("scale", "steps", "model__ridge"):
        with pytest.raises(ValueError, match="step name"):
            rust.Pipeline([("scale", scale), (name, rust.RidgeClassifier())]).fit(x, y)
    nested = rust.Pipeline([("prefix", scale), ("inner", model)])
    with pytest.raises(ValueError, match="skip__sample_weight"):
        nested.fit(x, y, inner__skip__sample_weight=[1., 1.])
    assert not hasattr(scale, "mean_")


def test_fresh_process_preserves_preprocessing_and_next_random_center_draw():
    # Fixed starting centers; the first batch replaces the empty center.
    # The next batch triggers a second permutation after the saved RNG position.
    x = np.arange(20.).reshape(-1, 1)
    scale = rust.StandardScaler().fit(x)
    km = rust.MiniBatchKMeans(n_clusters=2, init=[[-1.], [100.]], n_init=1,
                              random_state=42, batch_size=20, reassignment_ratio=.95)
    km.partial_fit(scale.transform(x))
    pipeline = rust.Pipeline([("scale", scale), ("km", km)])
    restore, (version, cls, state) = km._model.__reduce__()
    assert version == 1
    with pytest.raises(ValueError, match="version"):
        restore(version + 1, cls, state)
    with pytest.raises(ValueError):
        restore(version, cls, state[:-1])
    q = [[-10.], [6.], [20.]]
    before = pipeline.predict(q)
    saved = pickle.dumps(pipeline)
    independent = copy.deepcopy(pipeline)
    update = np.arange(30., 50.).reshape(-1, 1)
    independent.named_steps["km"].partial_fit(independent.named_steps["scale"].transform(update))
    after = independent.named_steps["km"].cluster_centers_
    assert not np.array_equal(km.cluster_centers_, after)
    # Independent MT19937 check: the replacement rows are 0, then 19.
    draws = np.random.RandomState(42)
    first, second = (draws.permutation(20)[0] for _ in range(2))
    np.testing.assert_allclose(scale.inverse_transform(km.cluster_centers_)[1], x[first])
    np.testing.assert_allclose(scale.inverse_transform(after)[1], update[second])
    np.testing.assert_array_equal(pipeline.predict(q), before)
    assert km.n_steps_ == 1
    code = """
import json, pickle, sys
import numpy as np
model = pickle.loads(sys.stdin.buffer.read())
scale, km = model.named_steps['scale'], model.named_steps['km']
q = [[-10.], [6.], [20.]]
before = model.predict(q).tolist()
km.partial_fit(scale.transform(np.arange(30., 50.).reshape(-1, 1)))
print(json.dumps([before, model.predict(q).tolist(), km.cluster_centers_.tolist(), km.n_steps_]))
"""
    child = subprocess.run([sys.executable, "-c", code], input=saved, capture_output=True,
                           timeout=30, check=True)
    old, new, centers, steps = json.loads(child.stdout)
    np.testing.assert_array_equal(before, old)
    np.testing.assert_array_equal(independent.predict(q), new)
    np.testing.assert_array_equal(after, centers)
    assert steps == 2
