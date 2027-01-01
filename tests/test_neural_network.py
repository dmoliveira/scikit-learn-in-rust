"""Both compiled configurations must expose the native neural estimators."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import neural_network as ref
from sklearn.exceptions import NotFittedError
from sklearn.utils import get_tags

import sklearn_rust as rust


def compare_mlp(a, b, q):
    assert type(a._model).__name__ == "Mlp"
    for key in ("n_layers_", "n_outputs_", "out_activation_", "n_iter_", "t_"):
        assert getattr(a, key) == getattr(b, key), key
    for name in ("loss_curve_", "best_loss_", "loss_", "validation_scores_", "best_validation_score_"):
        if getattr(b, name) is None:
            assert getattr(a, name) is None
        else:
            assert_allclose(getattr(a, name), getattr(b, name), rtol=0, atol=1e-10, err_msg=name)
    for wa, wb in zip(a.coefs_ + a.intercepts_, b.coefs_ + b.intercepts_, strict=True):
        assert_allclose(wa, wb, atol=1e-10, rtol=0)
    if hasattr(b, "classes_"):
        assert_array_equal(a.classes_, b.classes_)
        assert_array_equal(a.predict(q), b.predict(q))
        assert_allclose(a.predict_proba(q), b.predict_proba(q), atol=1e-10, rtol=0)
        assert_allclose(a.predict_log_proba(q), b.predict_log_proba(q), atol=1e-10, rtol=0)
    else:
        assert_allclose(a.predict(q), b.predict(q), atol=1e-10, rtol=0)


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_array])
@pytest.mark.parametrize("out", ["binary", "multiclass", "regression", "multilabel", "multiple"])
@pytest.mark.parametrize("settings", [
    dict(),
    dict(solver="adam", beta_1=.7, beta_2=.93, epsilon=1e-5, early_stopping=True),
    dict(solver="sgd", learning_rate="invscaling", power_t=.3, momentum=.7, shuffle=False),
    dict(solver="sgd", learning_rate="adaptive", nesterovs_momentum=False, tol=1e3),
])
def test_mlp_weighted_minibatches_and_validation(out, storage, settings):
    rng = np.random.default_rng(158)
    x = rng.normal(size=(269, 17))
    x[rng.random(x.shape) < .72] = 0
    q = storage(rng.normal(size=(89, x.shape[1])))
    y = x[:, 1] - .3 * x[:, 5] + rng.normal(size=len(x))
    name = "MLPRegressor" if out in ("regression", "multiple") else "MLPClassifier"
    if out == "binary":
        y = np.where(y > .2, "wet", "dry")
    if out == "multiclass":
        y = np.where(y < -.4, 9, np.where(y < .2, -1, 42))
    if out == "multilabel":
        y = np.column_stack([y > 0, y < .5, x[:, 2] > .1])
    if out == "multiple":
        y = np.column_stack([y, x[:, 2], y * .25 + 1])
    weights = rng.uniform(.25, 2., len(x))
    x = storage(x)
    kw = dict(hidden_layer_sizes=(9, 4), activation="tanh", max_iter=9,
              n_iter_no_change=2, batch_size=31, random_state=41, **settings)
    a, b = (getattr(lib, name)(**kw).fit(x, y, sample_weight=weights) for lib in (rust, ref))
    compare_mlp(a, b, q)
    if y.ndim == 2:
        assert_allclose(a.score(x, y, sample_weight=weights), b.score(x, y, sample_weight=weights), atol=1e-10)
        assert get_tags(a).target_tags == get_tags(b).target_tags
        assert get_tags(a).classifier_tags == get_tags(b).classifier_tags


@pytest.mark.parametrize("name", ["MLPRegressor", "MLPClassifier"])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("solver", ["sgd", "adam"])
def test_mlp_matrix_targets_keep_optimizer_and_column_order_after_reload(restore, name, warm, solver):
    rng = np.random.default_rng(17)
    rows = sparse.csr_array(rng.normal(size=(57, 4)))
    response = rng.normal(size=(57, 3))
    classifier = name == "MLPClassifier"
    y = response > 0 if classifier else response
    y[:19, 2] = 0
    kw = dict(hidden_layer_sizes=(7, 4), batch_size=11, max_iter=2,
              random_state=5, solver=solver, warm_start=warm)
    a, b = (getattr(lib, name)(**kw) for lib in (rust, ref))
    for start in (0, 19, 38):
        block = slice(start, start + 19)
        for model in (a, b):
            if warm:
                model.fit(rows[block], y[block])
            else:
                extra = dict(classes=[1, 2, 0]) if classifier and not start else {}
                model.partial_fit(rows[block], y[block], **extra)
        a = restore(a)
        compare_mlp(a, b, rows)
        for invalid in (y[block, 0], y[block, :2], y[block][1:]):
            with pytest.raises(ValueError):
                a.partial_fit(rows[block], invalid)
        compare_mlp(a, b, rows)


def test_mlp_indicator_contract_and_single_column_refit():
    x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    m = rust.MLPClassifier(hidden_layer_sizes=(), solver="sgd", learning_rate_init=.1,
                           momentum=0., alpha=0., max_iter=1, shuffle=False, random_state=5)
    with pytest.raises(ValueError, match="classes"):
        m.partial_fit(x, x)
    with pytest.raises(ValueError, match="classes"):
        m.partial_fit(x, x, classes=[2, 3])
    m.partial_fit(x, x, classes=[0, 1])
    assert_allclose(m.loss_, 1.6133502752781497, atol=1e-14, rtol=0)
    assert_allclose(m.predict_proba(x)[0], [.4970432556605938, .5617380894893895], atol=1e-14, rtol=0)
    exact = m.predict(x)
    exact[0, 1] ^= 1
    assert m.score(x, exact, sample_weight=[3., 1., 1., 1.]) == .5
    for invalid in (-1., 2., .5, np.nan, np.inf):
        bad = x.copy()
        bad[1, 0] = invalid
        with pytest.raises(ValueError, match="indicator"):
            m.partial_fit(x, bad)
        with pytest.raises(ValueError, match="indicator"):
            m.score(x, bad)
    assert m.t_ == 4
    m.fit(x, x[:, :1])
    assert m.n_outputs_ == 1 and m.predict(x).shape == (4,)
    assert m.predict_proba(x).shape == (4, 2)
    with pytest.raises(ValueError):
        m.partial_fit(x, x)
    r = rust.MLPRegressor(hidden_layer_sizes=(), solver="sgd", learning_rate_init=.1,
                          momentum=0., alpha=0., max_iter=1, shuffle=False, random_state=5)
    assert_allclose(r.fit(x, x).loss_, .7745491071982906, atol=1e-14, rtol=0)
    assert r.fit(x, x[:, :1]).predict(x).shape == (4,)


@pytest.mark.parametrize("solver", ["sgd", "adam"])
@pytest.mark.parametrize("name", ["MLPRegressor", "MLPClassifier"])
@pytest.mark.parametrize("warm", [True, False])
def test_mlp_continuation_restores_optimizer_only_for_partial_fit(solver, name, warm):
    rng = np.random.default_rng(501)
    x = rng.normal(size=(117, 6))
    q = rng.normal(size=(51, 6))
    kw = dict(hidden_layer_sizes=8, solver=solver, batch_size=11, warm_start=warm,
              max_iter=3, random_state=8, learning_rate_init=.008)
    a, b = (getattr(lib, name)(**kw) for lib in (rust, ref))
    y = x[:, 0] + x[:, 1]
    classifier = name == "MLPClassifier"
    if classifier:
        y = np.where(y > .3, 9, np.where(y < -.3, 7, 2))
        if not warm:
            y[:29] = 7
    with pytest.raises(NotFittedError):
        a.predict(q)
    for i, j in [(0, 29), (29, 69), (69, 117)]:
        for model in (a, b):
            if warm:
                model.fit(x[i:j], y[i:j])
            else:
                extra = dict(classes=[9, 2, 7]) if classifier and i == 0 else {}
                model.partial_fit(sparse.csr_matrix(x[i:j]), y[i:j], **extra)
        compare_mlp(a, b, q)
        before = a.predict(q)
        with pytest.raises(ValueError):
            a.partial_fit(x[i:j], y[i:j], sample_weight=np.zeros(j - i))
        assert_array_equal(before, a.predict(q))


@pytest.mark.parametrize("name", ["MLPRegressor", "MLPClassifier"])
@pytest.mark.parametrize("improve", [False, True])
def test_warm_validation_selects_a_new_record_or_the_last_update(restore, name, improve):
    # One scalar weight and one bias. The classifier sees one sample per
    # class on either side of the split. Regression holds out rows 1 and 3.
    classifier = name == "MLPClassifier"
    x = np.zeros((4, 1))
    y = np.array([7, 41] * 2 if classifier else [0., -1., 0., 1.])
    opts = dict(hidden_layer_sizes=(), solver="sgd", learning_rate_init=.5, momentum=0.,
                alpha=0., max_iter=2, shuffle=False, random_state=42, tol=.2,
                warm_start=True, early_stopping=True, validation_fraction=.5)
    live, expected = (getattr(lib, name)(**opts).fit(x, y) for lib in (rust, ref))
    saved = restore(live)
    compare_mlp(saved, expected, x)
    if classifier:
        if improve:
            x = np.array([[-3.], [3.]] * 2)
    else:
        y = np.array([4., 1., 4., 3.] if improve else [4., -1., 4., 1.])
    batch = sparse.csr_matrix(x)
    for call in range(2):
        previous = expected.best_validation_score_
        expected.fit(batch, y)
        first, last = expected.validation_scores_[-2:]
        assert (first > previous) == (improve and call == 0)
        assert first == last if classifier else first > last
        if improve and not classifier and call == 0:
            # tol governs stopping, not which parameters to save.
            assert 0 < first - previous < expected.tol
        for model in (live, saved):
            compare_mlp(model.fit(batch, y), expected, x)
        saved = restore(saved)


def test_rejected_warm_fit_cannot_publish_a_validation_update():
    x = np.zeros((4, 1))
    y = np.array([4., -1., 4., 1.])
    opts = dict(hidden_layer_sizes=(), solver="sgd", learning_rate_init=.5, momentum=0.,
                alpha=0., max_iter=2, shuffle=False, random_state=42, warm_start=True,
                early_stopping=True, validation_fraction=.5)
    actual, expected = (lib.MLPRegressor(**opts).fit(x, np.zeros(4)) for lib in (rust, ref))
    # A valid training step precedes the zero-mass holdout.
    with pytest.raises(ValueError, match="validation weights"):
        actual.fit(x, y, sample_weight=[1., 0., 1., 0.])
    compare_mlp(actual, expected, x)
    compare_mlp(actual.fit(x, y), expected.fit(x, y), x)


def test_mlp_plateau_first_loss_and_rejected_class():
    x = np.zeros((4, 2))
    y = np.array([1., 3., 1., 3.])
    kw = dict(hidden_layer_sizes=(), solver="sgd", momentum=0., learning_rate_init=1.,
              max_iter=12, alpha=0., shuffle=False, random_state=7, tol=.1, n_iter_no_change=2)
    a = rust.MLPRegressor(**kw).fit(x, y)
    assert a.n_iter_ == 5
    compare_mlp(a, ref.MLPRegressor(**kw).fit(x, y), x)
    c = rust.MLPClassifier(**kw)
    with pytest.raises(ValueError, match="classes"):
        c.partial_fit(x, y)
    c.partial_fit(x, y, classes=[3, 1])
    with pytest.raises(ValueError):
        c.partial_fit(x, [1, 1, 3, 2])
    with pytest.raises(ValueError):
        c.set_params(early_stopping=True).partial_fit(x, y)
    assert c.t_ == 4


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_matrix, sparse.csc_array])
@pytest.mark.parametrize("initial", ["fit", "partial_fit"])
def test_rbm_keeps_chain_and_has_independent_scores(initial, storage):
    rng = np.random.default_rng(158)
    x = storage((rng.random((129, 35)) < 0.18).astype(float))
    q = storage((rng.random((37, 35)) < 0.14).astype(float))
    kw = dict(n_components=9, n_iter=3, batch_size=16, random_state=14)
    a, b = rust.BernoulliRBM(**kw), ref.BernoulliRBM(**kw)
    assert not hasattr(a, "components_")
    with pytest.raises(NotFittedError):
        a.gibbs(x)
    for model in (a, b):
        assert getattr(model, initial)(x) is model
    assert type(a._model).__name__ == "Rbm"
    for batch in [None, x[:19], x[19:]]:
        if batch is not None:
            for model in (a, b):
                model.set_params(batch_size=7, learning_rate=0.035).partial_fit(batch)
        for name in ("components_", "intercept_hidden_", "intercept_visible_", "h_samples_"):
            assert_allclose(getattr(a, name), getattr(b, name), atol=1e-12, rtol=0)
        assert_array_equal(a.get_feature_names_out(), b.get_feature_names_out())
        assert_allclose(a.transform(q), b.transform(q), atol=1e-12, rtol=0)
        scores = a.score_samples(q)
        assert_allclose(scores, b.score_samples(q), atol=1e-11, rtol=0)
        assert_array_equal(scores, a.score_samples(q))
        with pytest.raises(ValueError):
            a.partial_fit(np.ones((2, 34)))
        draw = a.gibbs(q)
        assert draw.dtype == np.bool_
        assert_array_equal(draw, b.gibbs(q))


@pytest.mark.parametrize("make", [np.asarray, sparse.csr_matrix])
@pytest.mark.parametrize("initial", ["fit", "partial_fit"])
def test_rbm_parameter_and_score_precision(make, initial):
    rng = np.random.default_rng(162)
    x = (rng.random((32, 8)) < .4).astype(np.float32)
    options = dict(n_components=3, random_state=7, n_iter=2, batch_size=8)
    fit = getattr(rust.BernoulliRBM(**options), initial)(make(x))
    expected = getattr(ref.BernoulliRBM(**options), initial)(make(x))
    for batch in (None, x[:8].astype(float)):
        if batch is not None:
            fit.partial_fit(batch)
            expected.partial_fit(batch)
        for name in ("components_", "intercept_hidden_", "intercept_visible_", "h_samples_"):
            assert getattr(fit, name).dtype == getattr(expected, name).dtype
        for q in (make(x), make(x.astype(float))):
            assert fit.transform(q).dtype == expected.transform(q).dtype
            assert fit.score_samples(q).dtype == expected.score_samples(q).dtype
            logits = x.astype(float) @ fit.components_.T + fit.intercept_hidden_
            assert_allclose(fit.transform(q), 1 / (1 + np.exp(-logits)), rtol=1e-7)
            assert_allclose(fit.score_samples(q), expected.score_samples(q), atol=1e-5)
    assert fit.gibbs(x).dtype == np.bool_
    assert fit.fit_transform(x.astype(float)).dtype == np.float64


def test_rbm_zero_epochs_initializes_even_single_bit_inputs():
    x = np.array([[0.], [1.], [0.]])
    kw = dict(n_components=3, n_iter=0, random_state=39)
    a = rust.BernoulliRBM(**kw).fit(x)
    b = ref.BernoulliRBM(**kw).fit(x)
    assert_allclose(a.components_, b.components_, atol=1e-15)
    assert_allclose(a.score_samples(x), b.score_samples(x), atol=1e-14)
    with pytest.raises(ValueError):
        a.set_params(learning_rate=-1.).partial_fit(x)
    assert_array_equal(a.gibbs(x), b.gibbs(x))
