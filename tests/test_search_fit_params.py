"""Can changing just the destination of a weight change a search winner?"""
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import model_selection as ref
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.preprocessing import OneHotEncoder

import sklearn_rust as rust


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("nested", [False, True])
def test_only_a_top_level_weight_reaches_validation(kind, nested):
    x, y = np.ones((6, 1)), [0, 0, 1] * 2
    model = rust.DummyClassifier(strategy="constant")
    if nested:
        model = rust.Pipeline([("inner", rust.Pipeline([("guess", model)]))])
    prefix = "inner__guess__" if nested else ""
    params = {prefix + "sample_weight": [1, 1, 5] * 2}
    space = {prefix + "constant": [0, 1]}
    opts = dict(n_iter=2, random_state=3) if kind == "RandomizedSearchCV" else {}
    actual = getattr(rust, kind)(model, space, cv=2, **opts).fit(x, y, **params)
    control = getattr(ref, kind)(model, space, cv=2, error_score="raise", **opts).fit(x, y, **params)
    expected = [2/3, 1/3] if nested else [2/7, 5/7]
    for key in ("split0_test_score", "split1_test_score", "mean_test_score"):
        assert_array_equal(actual.cv_results_[key], expected)
        assert_array_equal(actual.cv_results_[key], control.cv_results_[key])
    assert actual.best_index_ == control.best_index_ == (0 if nested else 1)
    winner = actual.best_estimator_
    if nested:
        winner = winner.named_steps["inner"].named_steps["guess"]
    assert_array_equal(winner.class_prior_, [2/7, 5/7])
    # The fit weights do not become defaults for later calls to score.
    assert actual.score(x, y) == control.score(x, y) == (2/3 if nested else 1/3)


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("storage", [np.asarray, sparse.coo_array, sparse.dok_matrix])
def test_masks_gaps_and_duplicate_rows_match_weighted_ridge(kind, storage):
    rng = np.random.default_rng(228)
    x = rng.normal(size=(31, 4))
    y = x[:, 1] + rng.normal(size=len(x))
    w = rng.integers(0, 5, size=len(y))
    rows = np.arange(len(y))
    splits = [(np.array([9, 3, 1, 1, 2, 14, 7, 18, 19, 25], dtype=np.uint16), [15, 6, 0, 22, 23]),
              (rows % 3 != 1, rows % 3 == 1)]
    grid = {"alpha": [.01, .1, 1., 10.]}
    opts = dict(n_iter=3, random_state=7) if kind == "RandomizedSearchCV" else {}

    class Weights:
        def __array__(self, dtype=None, copy=None):
            return np.asarray(w.copy() if copy else w, dtype=dtype)

    control = getattr(ref, kind)(Ridge(), grid, cv=splits, **opts).fit(x, y, sample_weight=w)
    actual = getattr(rust, kind)(rust.Ridge(), grid, cv=splits, **opts)
    actual.fit(storage(x), y, sample_weight=Weights())
    for key, values in control.cv_results_.items():
        if key.endswith("_test_score"):
            assert_allclose(actual.cv_results_[key], values, atol=1e-12, rtol=0)
    assert actual.best_params_ == control.best_params_
    saved = pickle.loads(pickle.dumps(actual))
    assert_allclose(saved.predict(x), control.predict(x), atol=1e-12, rtol=0)


def test_repeated_sparse_readings_cannot_change_the_weighted_winner():
    # The last two readings add to 300. Reducing them in uint8 gives 44,
    # selects alpha=10_000 and reverses all three refitted predictions.
    readings = np.array([30, 30, 90, 30, 30, 150], dtype=np.uint8).repeat(2)
    rows = np.arange(6).repeat(2)
    x = sparse.coo_array((readings.copy(), (rows, np.zeros_like(rows))), shape=(6, 1))
    y, w = [0, 1] * 3, [1, 2, 3] * 2
    grid = {"alpha": [1., 10_000., 1_000_000.]}
    actual = rust.GridSearchCV(rust.RidgeClassifier(), grid, cv=2).fit(x, y, sample_weight=w)
    dense = np.array([60., 60., 180., 60., 60., 300.])[:, None]
    expected = ref.GridSearchCV(RidgeClassifier(), grid, cv=2).fit(dense, y, sample_weight=w)
    assert actual.best_params_ == expected.best_params_ == {"alpha": 1_000_000.}
    for key in ("split0_test_score", "split1_test_score"):
        assert_array_equal(actual.cv_results_[key], expected.cv_results_[key])
    assert_array_equal(actual.predict([[60], [180], [300]]), [0, 1, 1])
    assert_array_equal(x.data, readings, strict=True)


def test_splitter_and_pairwise_estimator_receive_distinct_arguments_without_a_target():
    # A square side array is still metadata: select its rows, never its columns.
    x = np.arange(36).reshape(6, 6)
    ids = np.arange(6)
    groups = np.array(["a", "b", "a", "b", "b", "a"])
    weights = ids + 10
    side = sparse.coo_matrix(x)
    records = [[i] * (i + 1) for i in range(6)]
    validation = (x.copy(), ids.copy())
    train = np.array([5, 0, 2, 2])
    test = groups == "b"
    seen = []

    class Split:
        def split(self, X, y, **kwargs):
            assert y is None and list(kwargs) == ["groups"] and kwargs["groups"] is groups
            yield train, test

    class Probe(rust.KernelRidge):
        def fit(self, X, *, sample_weight, side_data, log, held, X_val, y_val, sample_weight_val):
            rows = np.asarray(sample_weight) - 10
            seen.append(rows.tolist())
            assert_array_equal(X, x[np.ix_(rows, rows)])
            assert side_data.format == "csr"
            assert_array_equal(side_data.toarray(), x[rows])
            assert log == [records[i] for i in rows]
            assert held is validation
            assert X_val is x and y_val is ids and sample_weight_val is weights
            return self

        def score(self, X, *, sample_weight):
            assert_array_equal(X, x[test][:, train])
            assert_array_equal(sample_weight, weights[test])
            return sum(sample_weight)

    model = rust.GridSearchCV(Probe(kernel="precomputed"), {"alpha": [1., 2.]}, cv=Split())
    model.fit(x, groups=groups, sample_weight=weights.tolist(), log=records, side_data=side,
              held=validation, X_val=x, y_val=ids, sample_weight_val=weights)
    assert seen == [train.tolist(), train.tolist(), ids.tolist()]
    assert model.best_score_ == weights[test].sum()
    assert side.format == "coo"


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("vote", [True, False])
@pytest.mark.parametrize("first", [0, -1])
def test_perfect_weighted_score_does_not_hide_rounded_class_ids(kind, vote, first):
    labels = [first, 2**63, 2**63 + 1]
    # With adjacent classes in blocks, stratifying on rounded keys would
    # omit one of the two large labels from each training fold.
    x = np.repeat(np.eye(3), 4, axis=0)
    y = [v for v in labels for _ in range(4)]
    opts = dict(n_iter=2, random_state=1) if kind == "RandomizedSearchCV" else {}
    base = rust.RidgeClassifier()
    member = rust.VotingClassifier([("one", base)]) if vote else base
    key = "one__alpha" if vote else "alpha"
    model = getattr(rust, kind)(member, {key: [.1, 1.]}, cv=2, **opts)
    model.fit(x, y, sample_weight=[1, 2, 4] * 4)
    assert model.best_score_ == 1.
    # Comparing an ndarray to the original list can itself promote both to float.
    assert model.classes_.tolist() == model.predict(np.eye(3)).tolist() == labels


@pytest.mark.parametrize("first", [0, -1])
@pytest.mark.parametrize("typed", [False, True])
def test_wrappers_preserve_class_ids_before_splitting_or_slicing_outputs(first, typed):
    x = np.repeat(np.eye(3), 2, axis=0)
    labels = [first, 2**63, 2**63 + 1]
    y = [v for v in labels for _ in range(2)]
    targets = [[v, v] for v in y]
    if typed:
        dtype = object if first < 0 else np.uint64
        y = np.array(y, dtype=dtype)
        targets = np.array(targets, dtype=dtype)
    near = rust.KNeighborsClassifier(1)
    for estimator in (rust.StackingClassifier([("one", near)], cv=2),
                      rust.CalibratedClassifierCV(near, cv=2),
                      rust.DummyClassifier()):
        fitted = estimator.fit(x, y)
        assert fitted.classes_.tolist() == labels
        assert fitted.predict_proba(x).shape == (6, 3)
    with pytest.raises(ValueError, match="binary"):
        rust.TunedThresholdClassifierCV(near, cv=2, thresholds=[.25, .75]).fit(x, y)
    multi = rust.MultiOutputClassifier(near, n_jobs=2).fit(x, targets)
    assert [c.tolist() for c in multi.classes_] == [labels, labels]
    assert multi.predict(np.eye(3)).tolist() == [[v, v] for v in labels]
    assert multi.score(x, targets) == 1.
    constant = rust.DummyClassifier(strategy="constant", constant=labels[1:]).fit(x, targets)
    assert constant.predict(x[:1]).tolist() == [labels[1:]]
    assert constant.score(x, targets) == 0.


@pytest.mark.parametrize("suffix", [[], ["sale"]])
def test_weighted_search_uses_the_same_category_keys_at_fit_and_prediction(suffix):
    # Without the text field, converting this table to one array aliases
    # the last two IDs. With it, conversion silently stringifies every ID.
    keys = [0, 2**63, 2**63 + 1]
    x = [[key, *suffix] for key in keys] * 4
    y, weights = [0, 1, 2] * 4, [1., 2., 4.] * 4
    pipe = rust.Pipeline([("item", rust.OneHotEncoder(handle_unknown="ignore")),
                          ("reg", rust.RidgeClassifier())])
    grid = {"reg__alpha": [.1, 1.]}
    actual = rust.GridSearchCV(pipe, grid, cv=2).fit(x, y, reg__sample_weight=weights)
    control = ref.GridSearchCV(pipe, grid, cv=2).fit(x, y, reg__sample_weight=weights)
    assert actual.best_score_ == control.best_score_ == 1.
    saved = pickle.loads(pickle.dumps(actual))
    assert saved.best_estimator_.named_steps["item"].categories_[0].tolist() == keys
    assert_array_equal(saved.predict(x), y)
    assert_array_equal(saved.decision_function(x), control.decision_function(x))


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_search_preserves_named_rows_through_weighted_sparse_pipeline(kind):
    pd = pytest.importorskip("pandas")
    x = pd.DataFrame({"hue": ["sky", "ash"] * 6, "tone": ["dark", "light", "mid"] * 4},
                     index=[4, 4, 7, 1, 6, 2] * 2)
    y = pd.Series([1, 0] * 6, name="answer", index=np.arange(12)[::-1])
    w = pd.Series([1., 2., 3., 0.] * 3, index=y.index)
    query = pd.DataFrame({"hue": ["unknown", "sky"], "tone": ["mid", "new"]})

    class Checked(rust.LinearSVC):
        def fit(self, X, y, sample_weight=None):
            assert sparse.issparse(X)
            assert y.name == "answer" and y.index.equals(sample_weight.index)
            return super().fit(X, y, sample_weight=sample_weight)

    class Split(ref.KFold):
        def split(self, X, target, groups=None):
            assert X is x and target is y
            return super().split(X, target, groups)

    # Use an encoder which records the input names to isolate the outer search.
    encode = rust.Pipeline([("kind", OneHotEncoder(handle_unknown="ignore"))])
    pipe = rust.Pipeline([("features", encode), ("svm", Checked())])
    opts = dict(n_iter=2, random_state=3) if kind == "RandomizedSearchCV" else {}
    grid = {"svm__C": [.025, .1]}
    cv = Split(3, shuffle=True, random_state=3)
    actual = getattr(rust, kind)(pipe, grid, cv=cv, **opts).fit(x, y, svm__sample_weight=w)
    control = getattr(ref, kind)(pipe, grid, cv=cv, error_score="raise", **opts)
    control.fit(x, y, svm__sample_weight=w)
    assert_array_equal(actual.feature_names_in_, ["hue", "tone"])
    features = actual.best_estimator_.named_steps["features"]
    assert_array_equal(features.get_feature_names_out(),
                       ["hue_ash", "hue_sky", "tone_dark", "tone_light", "tone_mid"])
    assert_array_equal(actual.decision_function(query), control.decision_function(query))
    assert_array_equal(actual.cv_results_["mean_test_score"], control.cv_results_["mean_test_score"])
    actual.set_params(refit=False).fit(x, y, svm__sample_weight=w)
    assert not hasattr(actual, "feature_names_in_")


def test_series_and_pairwise_frames_use_positions_even_when_labels_look_like_row_numbers():
    pd = pytest.importorskip("pandas")
    x = np.arange(8.)[:, None]
    y = x.ravel() ** 2
    w = pd.Series(np.arange(1., 9.), index=np.arange(8)[::-1])
    gram = x @ x.T
    frame = pd.DataFrame(gram, index=w.index, columns=w.index)
    train, test = [2, 0, 3, 1, 1], [7, 4, 5]
    pipe = rust.Pipeline([("center", rust.KernelCenterer()), ("reg", rust.Ridge())])
    model = rust.GridSearchCV(pipe, {}, cv=[(train, test)]).fit(frame, y, reg__sample_weight=w)
    pipe.fit(gram[train][:, train], y[train], reg__sample_weight=w.to_numpy()[train])
    expected = pipe.score(gram[test][:, train], y[test])
    assert_allclose(model.best_score_, expected, rtol=0, atol=1e-12)


def test_pairwise_lists_keep_training_column_order_for_a_masked_holdout():
    x = np.arange(8.)[:, None]
    gram = x @ x.T
    y = x.ravel() ** 2
    train, test = [2, 0, 3, 1, 1], np.arange(8) >= 4
    search = rust.GridSearchCV(rust.KernelRidge(kernel="precomputed"), {}, cv=[(train, test)])
    search.fit(gram.tolist(), y.tolist())
    fit = rust.KernelRidge(kernel="precomputed").fit(gram[train][:, train], y[train])
    assert search.best_score_ == pytest.approx(fit.score(gram[test][:, train], y[test]))
    with pytest.raises(ValueError, match="square"):
        search.fit(gram[:, :-1].tolist(), y)


def test_warn_once_if_score_cannot_use_fit_weights():
    class UnweightedScore(rust.DummyClassifier):
        def score(self, X, y):
            return super().score(X, y)

    x, y = np.ones((6, 1)), [0, 0, 1] * 2
    model = rust.GridSearchCV(UnweightedScore(), {"strategy": ["prior", "most_frequent"]}, cv=2)
    with pytest.warns(UserWarning, match="does not support sample_weight") as caught:
        model.fit(x, y, sample_weight=[1, 1, 5] * 2)
    assert len(caught) == 1
    assert model.best_score_ == 1/3


@pytest.mark.parametrize("nested", [False, True])
def test_fold_length_weight_fails_before_drawing_or_consuming_splits(nested):
    rng, control = np.random.RandomState(4), np.random.RandomState(4)
    folds = iter([([0, 1, 2], [3, 4, 5])])
    model = rust.Pipeline([("reg", rust.Ridge())]) if nested else rust.Ridge()
    prefix = "reg__" if nested else ""
    search = rust.RandomizedSearchCV(model, {prefix + "alpha": [1., 2., 3.]}, n_iter=1,
                                     random_state=rng, cv=folds, refit=False)
    with pytest.raises(ValueError, match="sample_weight"):
        search.fit(np.ones((6, 1)), np.arange(6), **{prefix + "sample_weight": [1, 2, 3]})
    assert next(folds)[0] == [0, 1, 2]
    assert_array_equal(rng.rand(10), control.rand(10))


def test_failed_weighted_refit_preserves_previous_predictions_and_scores():
    class Checked(rust.Ridge):
        def fit(self, X, y, sample_weight=None):
            if len(X) == 8 and sample_weight is not None:
                raise ValueError("full refit refused")
            return super().fit(X, y, sample_weight=sample_weight)

    x = np.arange(8.)[:, None]
    search = rust.GridSearchCV(Checked(), {}, cv=2).fit(x, x.ravel())
    scores, y = search.cv_results_, search.predict(x)
    with pytest.raises(ValueError, match="full refit refused"):
        search.fit(x, -x.ravel(), sample_weight=np.arange(1., 9.))
    assert search.cv_results_ is scores
    assert_array_equal(search.predict(x), y)
