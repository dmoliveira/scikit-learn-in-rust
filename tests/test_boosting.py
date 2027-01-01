"""Compare each boosting iteration with scikit-learn on unseen rows."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import ensemble
from scipy import sparse
from sklearn.base import clone, get_tags
from sklearn.exceptions import NotFittedError

import sklearn_rust as rust


@pytest.mark.parametrize("loss,alpha", [("absolute_error", .9), ("quantile", .25), ("quantile", .75)])
@pytest.mark.parametrize("weighted", [False, True])
def test_boosting_quantile_stages_and_recovery(loss, alpha, weighted, restore):
    x = np.arange(16.).reshape(-1, 1)
    y = x[:, 0] ** 2
    w = np.tile([1., 2., 0., 3.], 4) if weighted else None
    opts = dict(loss=loss, alpha=alpha, max_depth=1, n_estimators=4,
                learning_rate=.25, random_state=11)
    ref = ensemble.GradientBoostingRegressor(**opts).fit(x, y, sample_weight=w)
    model = clone(rust.GradientBoostingRegressor(**opts)).fit(sparse.csr_matrix(x), y, sample_weight=w)
    fit = restore(model)
    query = x + .1
    assert_allclose(fit.train_score_, ref.train_score_)
    assert_allclose(list(fit.staged_predict(query)), list(ref.staged_predict(query)))
    assert_allclose(fit.predict(sparse.csr_matrix(query)), ref.predict(query))
    with pytest.raises(ValueError, match="alpha"):
        fit.set_params(alpha=1.).fit(x, y)
    assert_allclose(fit.predict(query), ref.predict(query))
    assert "alpha" not in rust.GradientBoostingClassifier().get_params()


def test_subsampled_pinball_loss_uses_in_bag_rows_only():
    x = np.zeros((12, 1))
    y = np.arange(1., 13.)
    model = rust.GradientBoostingRegressor(loss="quantile", alpha=.25, init="zero",
                                          subsample=.1, learning_rate=1., n_estimators=1,
                                          random_state=3).fit(x, y)
    prediction = model.predict(x)
    assert prediction[0] in y
    assert model.train_score_[0] == 0.
    residual = y - prediction
    cost = np.maximum(.25 * residual, -.75 * residual)
    assert_allclose(model.oob_score_, cost.sum() / 11)


@pytest.mark.parametrize("classes", [0, 2, 3])
@pytest.mark.parametrize("compressed", [False, True])
def test_restored_boosting_uses_fitted_stages_and_rate(restore, classes, compressed):
    rng = np.random.default_rng(967)
    x = rng.integers(-2, 3, (60, 4)).astype(float)
    query = x[::5].copy()
    y = (np.arange(len(x)) % classes).astype(str) if classes else x[:, 0] + .5 * x[:, 2]
    if compressed:
        x = sparse.csr_matrix(x)
    else:
        x[::6, 1] = np.nan
        query = sparse.csr_array(query)
    cls = rust.GradientBoostingClassifier if classes else rust.GradientBoostingRegressor
    fit = cls(n_estimators=5, learning_rate=.3, subsample=.8, random_state=4).fit(x, y)
    fit.set_params(learning_rate=.1, n_estimators=2, subsample=1.)
    saved = restore(fit)
    assert saved._model is not fit._model
    assert saved._model.stats() == fit._model.stats()
    assert saved.n_estimators_ == 5 and saved.n_estimators == 2
    assert saved.n_trees_per_iteration_ == (classes if classes > 2 else 1)
    for name in ("feature_importances_", "train_score_", "oob_scores_", "oob_improvement_"):
        assert_array_equal(getattr(saved, name), getattr(fit, name))
    assert_array_equal(saved.apply(query), fit.apply(query))
    assert_array_equal(saved.predict(query), fit.predict(query))
    if classes:
        assert_array_equal(saved.classes_, fit.classes_)
        assert_array_equal(saved.decision_function(query), fit.decision_function(query))
        assert_array_equal(saved.predict_proba(query), fit.predict_proba(query))
        assert_array_equal(list(saved.staged_predict_proba(query)), list(fit.staged_predict_proba(query)))
    stages = saved.staged_predict(query)
    saved.fit(x, y)
    assert saved.n_estimators_ == 2 and not hasattr(saved, "oob_scores_")
    assert_array_equal(list(stages), list(fit.staged_predict(query)))


def test_boosting_reader_rejects_damaged_and_nonfinite_records():
    fit = rust.GradientBoostingRegressor(n_estimators=2, learning_rate=.5).fit(
        [[0.], [1.]], [-1., 1.]
    )
    rebuild, (version, cls, data) = fit._model.__reduce__()
    assert rebuild(version, cls, data).stats() == fit._model.stats()
    with pytest.raises(ValueError, match="version"):
        rebuild(version + 1, cls, data)
    # The v1 CBOR writer represents 0.5 exactly as a half-precision float.
    rate = b"drate\xf9\x38\x00"
    assert data.count(rate) == 1
    for bad in (data[:-1], data + b"\x00", data.replace(rate, b"drate\xf9\x7c\x00")):
        with pytest.raises(ValueError, match="fitted model"):
            rebuild(version, cls, bad)


@pytest.mark.parametrize("classes", [0, 2, 3])
def test_weighted_gradient_boosting_stages(classes):
    rng = np.random.default_rng(324)
    x = rng.normal(size=(600, 5))
    w = rng.uniform(.2, 2, len(x))
    y = x[:, 0] - .43*x[:, 1] + np.sin(x[:, 2]) + rng.normal(size=len(x))*.6
    if classes:
        y = np.digitize(y, [0] if classes == 2 else [-.6, .8]).astype(str)
    query = rng.normal(size=(120, 5))
    name = "GradientBoostingClassifier" if classes else "GradientBoostingRegressor"
    params = dict(max_depth=2, n_estimators=15, random_state=0, min_samples_leaf=10)
    model = getattr(rust, name)(**params).fit(x, y, sample_weight=w)
    ref = getattr(ensemble, name)(**params).fit(x, y, sample_weight=w)
    assert clone(model).get_params() == model.get_params()
    assert model.n_trees_per_iteration_ == ref.n_trees_per_iteration_
    assert model.n_estimators_ == ref.n_estimators_
    assert_allclose(model.train_score_, ref.train_score_, atol=1e-12)
    assert_allclose(model.feature_importances_, ref.feature_importances_, atol=1e-12)
    assert_array_equal(model.apply(query), ref.apply(query))
    compare = assert_array_equal if classes else assert_allclose
    compare(model.predict(query), ref.predict(query))
    for actual, expected in zip(model.staged_predict(query), ref.staged_predict(query), strict=True):
        compare(actual, expected)
    if classes:
        assert_array_equal(model.classes_, ref.classes_)
        assert_allclose(model.decision_function(query), ref.decision_function(query), atol=1e-12)
        assert_allclose(model.predict_log_proba(query), ref.predict_log_proba(query), atol=1e-12)
        assert_allclose(model.predict_proba(query), ref.predict_proba(query), atol=1e-12)
        for method in ("staged_decision_function", "staged_predict_proba"):
            actual, expected = getattr(model, method)(query), getattr(ref, method)(query)
            for a, b in zip(actual, expected, strict=True):
                assert_allclose(a, b, atol=1e-12)


def test_subsampled_fit_preserves_stages_after_refit():
    x = np.linspace(-2., 2., 200)[:, None]
    y = np.where(np.abs(x[:, 0]) < .6, "near", "far")
    model = rust.GradientBoostingClassifier(subsample=.65, n_estimators=25, random_state=61).fit(x, y)
    assert_allclose(model.oob_improvement_[1:], -np.diff(model.oob_scores_))
    assert model.oob_score_ == model.oob_scores_[-1]
    assert model.score(x, y) > .98
    assert_array_equal(model.oob_scores_, clone(model).fit(x, y).oob_scores_)
    original = model.predict_proba(x)
    seq = model.staged_predict_proba(x)
    first = next(seq)
    first[:] = -1.
    model.set_params(subsample=1.).fit(x, np.arange(len(x)) % 3)
    assert not hasattr(model, "oob_scores_")
    assert_array_equal(list(seq)[-1], original)


@pytest.mark.parametrize("rows", [np.asarray, sparse.csr_array])
@pytest.mark.parametrize("target, weight", [(4., 4e307), (1., np.nextafter(0., 1.)), (1e154, 8.)])
def test_stage_losses_do_not_depend_on_common_weight_scale(rows, target, weight):
    x = rows([[0.], [1.], [2.], [3.]])
    fit = rust.GradientBoostingRegressor(
        n_estimators=2, learning_rate=.5, init="zero", subsample=.5, random_state=42
    ).fit(x, np.full(4, target), sample_weight=np.full(4, weight))
    losses = target**2 / np.array([1., 4., 16.])
    assert_allclose(fit.train_score_, losses[1:], rtol=1e-14)
    assert_allclose(fit.oob_scores_, losses[1:], rtol=1e-14)
    assert_allclose(fit.oob_improvement_, -np.diff(losses), rtol=1e-14)
    assert fit.oob_score_ == fit.oob_scores_[-1]


def test_zero_init_and_stable_binary_log_probabilities():
    x = [[0], [1], [2], [3]]
    y = [10, 10, 10, 30]
    model = rust.GradientBoostingClassifier(init="zero", n_estimators=1, learning_rate=500).fit(x, y)
    assert_allclose(model.decision_function(x), [-1000., -1000., -1000., 1000.])
    assert np.isfinite(model.predict_log_proba(x)).all()
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=[1., 1., 1., 0.])
    assert_array_equal(model.predict(x), y)
    with pytest.raises(ValueError):
        rust.GradientBoostingRegressor(subsample=0.).fit(x, y)


@pytest.mark.parametrize("classes", [0, 2, 3])
@pytest.mark.parametrize("layout", [sparse.csr_array, sparse.csc_matrix, sparse.coo_array])
def test_sparse_stages_hold_their_query_and_original_fit(classes, layout):
    rng = np.random.default_rng(162)
    x = rng.integers(-5, 6, (137, 19)).astype(float)
    x[rng.random(x.shape) < .85] = 0.
    x[::9] = 0.
    x[:, [3, 7]] = 0.
    w = rng.integers(0, 10, len(x)) * .25
    y = 2**53 + np.arange(len(x)) % classes if classes else x[:, 0] - x[:, 9] / 3
    q = x[::4] * 1.25
    cls = rust.GradientBoostingClassifier if classes else rust.GradientBoostingRegressor
    model = cls(n_estimators=9, subsample=.75, max_features=.4, min_samples_leaf=.04,
                max_depth=4, random_state=6)
    assert get_tags(model).input_tags.sparse
    rows = layout(x)
    with pytest.raises(NotFittedError):
        model.staged_predict(rows)
    dense = clone(model).fit(x, y, sample_weight=w)
    model.fit(rows, y, sample_weight=w)
    rows.data[:] = 0.
    for attr in ("train_score_", "feature_importances_", "oob_improvement_", "oob_scores_"):
        assert_array_equal(getattr(model, attr), getattr(dense, attr))
    assert model.oob_score_ == dense.oob_score_
    assert model.score(layout(x), y, w) == dense.score(x, y, w)
    query = layout(q)
    methods = ["apply", "predict"]
    stages = ["staged_predict"]
    if classes:
        methods += ["decision_function", "predict_proba", "predict_log_proba"]
        stages += ["staged_decision_function", "staged_predict_proba"]
    for method in methods:
        assert_array_equal(getattr(model, method)(query), getattr(dense, method)(q), strict=True)
        assert_array_equal(getattr(model, method)(q), getattr(dense, method)(query), strict=True)
    for bad in [np.inf, np.nan, np.finfo(float).max, 1j]:
        broken = layout(([bad], ([5], [2])), shape=x.shape)
        with pytest.raises(ValueError):
            model.fit(broken, y)
        for method in methods + stages:
            with pytest.raises(ValueError):
                getattr(model, method)(broken)
    for method in methods + stages:
        with pytest.raises(ValueError, match="features"):
            getattr(model, method)(layout(q[:, :-1]))
    # Before consuming even the first item, replace both query and model.
    streams = {method: getattr(model, method)(query) for method in stages}
    query.data[:] = 42.
    model.set_params(n_estimators=2, subsample=1.).fit(x, np.arange(len(x)) % 4)
    assert not hasattr(model, "oob_scores_")
    for method, stream in streams.items():
        for actual, expected in zip(stream, getattr(dense, method)(q), strict=True):
            assert_array_equal(actual, expected, strict=True)
            actual[:] = 0


@pytest.mark.parametrize("name", ["GradientBoostingClassifier", "GradientBoostingRegressor"])
def test_observed_zero_matches_reference_at_each_stage(name):
    x = sparse.csr_matrix([[-3.], [0.], [0.], [2.]])
    y = [4, 4, 4, 9]
    fit = getattr(rust, name)(n_estimators=3, random_state=0).fit(x, y)
    ref = getattr(ensemble, name)(n_estimators=3, random_state=0).fit(x, y)
    assert_array_equal(fit.apply(x), ref.apply(x))
    assert_allclose(fit.predict(x), ref.predict(x), atol=1e-13, rtol=0.)
    for actual, expected in zip(fit.staged_predict(x), ref.staged_predict(x), strict=True):
        assert_allclose(actual, expected, atol=1e-13, rtol=0.)
    if name.endswith("Classifier"):
        for actual, expected in zip(fit.staged_predict_proba(x), ref.staged_predict_proba(x), strict=True):
            assert_allclose(actual, expected, atol=1e-13, rtol=0.)
    else:
        assert_allclose(fit.predict(x), [4.91125, 4.91125, 4.91125, 6.26625], atol=1e-13, rtol=0.)


def test_duplicate_entries_are_summed_in_float_without_expanding_rows(monkeypatch):
    x = sparse.coo_matrix((np.array([150, 150, 100], dtype=np.uint8),
                           ([1, 1, 0], [0, 0, 0])), shape=(4, 1))

    def fail(*args, **kwargs):
        raise AssertionError("expanded the query")

    monkeypatch.setattr(sparse.coo_matrix, "toarray", fail)
    monkeypatch.setattr(sparse.csr_matrix, "toarray", fail)
    fit = rust.GradientBoostingRegressor(n_estimators=2, learning_rate=.5,
                                         init="zero", random_state=0).fit(x, [1., 3., 0., 0.])
    stages = list(fit.staged_predict(x))
    assert_array_equal(stages[0], [.5, 1.5, 0., 0.])
    assert_array_equal(stages[1], [.75, 2.25, 0., 0.])
    assert_array_equal(fit.predict([[100.], [300.], [0.], [0.]]), stages[1])
    assert_array_equal(x.data, [150, 150, 100])
