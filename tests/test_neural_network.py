"""Both compiled configurations must expose the native neural estimators."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import neural_network as ref
from sklearn.exceptions import NotFittedError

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
@pytest.mark.parametrize("out", ["binary", "multiclass", "regression"])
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
    name = "MLPRegressor" if out == "regression" else "MLPClassifier"
    if out == "binary":
        y = np.where(y > .2, "wet", "dry")
    if out == "multiclass":
        y = np.where(y < -.4, 9, np.where(y < .2, -1, 42))
    weights = rng.uniform(.25, 2., len(x))
    x = storage(x)
    kw = dict(hidden_layer_sizes=(9, 4), activation="tanh", max_iter=9,
              n_iter_no_change=2, batch_size=31, random_state=41, **settings)
    a, b = (getattr(lib, name)(**kw).fit(x, y, sample_weight=weights) for lib in (rust, ref))
    compare_mlp(a, b, q)


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_array])
@pytest.mark.parametrize("weighted", [False, True])
def test_single_label_validation_restores_the_first_epoch(storage, weighted):
    x = storage(np.zeros((12, 1)))
    y = np.full(12, 13)
    w = np.arange(1., 13.) if weighted else None
    kw = dict(hidden_layer_sizes=(), solver="sgd", learning_rate_init=.5, momentum=0.,
              early_stopping=True, validation_fraction=.25, n_iter_no_change=2, random_state=0)
    # The positive logit starts above zero and crosses it during training.
    # Only one label is legal throughout, so every epoch is a perfect tie.
    fit = rust.MLPClassifier(max_iter=7, **kw).fit(x, y, sample_weight=w)
    first = rust.MLPClassifier(max_iter=1, **kw).fit(x, y, sample_weight=w)
    assert first.predict_proba(x)[0, 1] > .5
    assert_array_equal(fit.validation_scores_, np.ones(4))
    assert_array_equal(fit.predict_proba(x), first.predict_proba(x))
    compare_mlp(fit, ref.MLPClassifier(max_iter=7, **kw).fit(x, y, sample_weight=w), x)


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


@pytest.mark.parametrize("cls", [rust.MLPClassifier, rust.MLPRegressor])
@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
def test_mlp_repeated_entries_are_one_logical_reading(cls, fmt):
    x = np.array([[-2.], [-1.], [0.], [1.], [2.]])
    data = np.column_stack((np.full(5, 2.**60), x, np.full(5, -2.**60))).ravel()
    repeated = sparse.csr_matrix((data, np.zeros(15, int), np.arange(0, 16, 3)), shape=x.shape).asformat(fmt)
    assert repeated.nnz == 15
    before = repeated.data.copy()
    y = [0, 1, 1, 0, 0]
    kw = dict(hidden_layer_sizes=(), max_iter=4, batch_size=2, random_state=22)
    expected = cls(**kw).fit(x, y)
    actual = cls(**kw).fit(repeated, y)
    compare_mlp(actual, expected, x)
    assert_array_equal(actual.predict(repeated), expected.predict(x))
    if cls is rust.MLPClassifier:
        assert_array_equal(actual.predict_proba(repeated), expected.predict_proba(x))
    compare_mlp(actual.partial_fit(repeated, y), expected.partial_fit(x, y), x)
    assert_array_equal(repeated.data, before)


@pytest.mark.parametrize("cls", [rust.MLPClassifier, rust.MLPRegressor])
def test_mlp_validates_before_taking_the_next_seed(cls):
    x, y = np.arange(6.)[:, None], np.array([0, 1, 1, 0, 1, 0])
    stream = np.random.RandomState(61)
    control = np.random.RandomState(61)
    model = cls(hidden_layer_sizes=(), max_iter=2, random_state=stream, warm_start=True).fit(x, y)
    control.randint(2**32, dtype=np.int64)
    for features, target, weights in [
        (np.tile(x, (1, 2)), y, None), (x, y[:-1], None), (x * np.nan, y, None),
        (x, y * np.nan, None), (x, y, [1.]), (x, y, np.zeros_like(y)), (x, y, y * np.nan),
    ]:
        with pytest.raises(ValueError):
            model.partial_fit(features, target, sample_weight=weights)
    for key, bad in [("hidden_layer_sizes", 3), ("solver", "bad"), ("activation", "bad"),
                     ("alpha", -1.), ("learning_rate_init", np.inf), ("tol", -1.)]:
        good = getattr(model, key)
        with pytest.raises(ValueError):
            model.set_params(**{key: bad}).fit(x, y)
        model.set_params(**{key: good})
    assert stream.randint(2**32) == control.randint(2**32)


@pytest.mark.parametrize("cls", [rust.MLPClassifier, rust.MLPRegressor])
def test_mlp_rejects_complex_values_before_the_float_cast(cls):
    x, y = np.arange(4.)[:, None], np.array([0, 1, 0, 1])
    model = cls(hidden_layer_sizes=(), max_iter=2, random_state=18).fit(x, y)
    before = model.predict(x)
    for bad in [x + 1j, sparse.csr_array(x + 1j), np.full(x.shape, np.complex128(1j), object)]:
        with pytest.raises(ValueError, match="Complex"):
            model.partial_fit(bad, y)
        with pytest.raises(ValueError, match="Complex"):
            model.predict(bad)
    for weight in [1. + 0.j, y + 1j, np.full(len(y), np.complex128(1j), object)]:
        with pytest.raises(ValueError, match="Complex"):
            model.fit(x, y, sample_weight=weight)
    with pytest.raises(ValueError, match="Complex"):
        model.fit(x, y + 1j)
    with pytest.raises(ValueError, match="Complex"):
        model.partial_fit(x, y + 0j)
    assert_array_equal(model.predict(x), before)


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
