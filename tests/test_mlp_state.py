"""A saved MLP needs its optimizer as well as its weights."""
import os

import joblib
import numpy as np
from numpy.testing import assert_array_equal
import pytest
from scipy import sparse

import sklearn_rust as rust


def same_fit(a, b, query):
    assert a.t_ == b.t_ and a.n_iter_ == b.n_iter_
    assert a.loss_curve_ == b.loss_curve_
    assert a.validation_scores_ == b.validation_scores_
    for x, y in zip(a.coefs_ + a.intercepts_, b.coefs_ + b.intercepts_, strict=True):
        assert_array_equal(x, y)
    assert_array_equal(a.predict(query), b.predict(query))
    if hasattr(a, "classes_"):
        assert_array_equal(a.classes_, b.classes_)
        assert_array_equal(a.predict_proba(query), b.predict_proba(query))


@pytest.mark.parametrize("solver", ["sgd", "adam"])
@pytest.mark.parametrize("classifier", [True, False])
def test_weighted_update_after_independent_transfer(restore, solver, classifier):
    rng = np.random.default_rng(511)
    rows = rng.normal(size=(39, 5))
    rows[abs(rows) < .65] = 0.
    query = sparse.csr_array(rows[-5:])
    y = rows[:, 0] - rows[:, 1]
    extra = {}
    cls = rust.MLPRegressor
    if classifier:
        cls = rust.MLPClassifier
        y = np.where(y > 0, "rain", "rose")
        y[13:16] = "goal"
        extra = {"classes": ["rose", "rain", "goal"]}
    model = cls(hidden_layer_sizes=(4, 3), solver=solver, activation="tanh",
                random_state=np.random.RandomState(42), batch_size=6,
                learning_rate="invscaling", momentum=.7)
    model.partial_fit(sparse.csr_matrix(rows[:13]), y[:13], **extra)
    before = model.predict(query)
    copied, shared = restore((model, model._model))
    assert copied._model is shared and shared is not model._model
    same_fit(model, copied, query)
    for fit in (copied, model):
        fit.partial_fit(rows[13:34], y[13:34], sample_weight=np.linspace(.2, 2., 21))
        if fit is copied:
            assert model.t_ == 13
            assert_array_equal(model.predict(query), before)
    assert copied.t_ == 34
    same_fit(model, copied, query)


def test_zero_gradient_still_moves_the_reloaded_bias(restore):
    x = [[0.], [0.]]
    y = [2., 2.]
    model = rust.MLPRegressor(hidden_layer_sizes=(), solver="sgd", momentum=.5,
                              nesterovs_momentum=False, learning_rate_init=1., alpha=0.,
                              random_state=42, warm_start=True, max_iter=1).fit(x, y)
    assert_array_equal(model.predict(x), y)
    # One weight draw precedes the initial bias. The first step took it to 2.
    bias = np.random.RandomState(42).uniform(-np.sqrt(3.), np.sqrt(3.), 2)[1]
    resumed, refit = restore(model), restore(model)
    assert_array_equal(resumed.partial_fit(x, y).predict(x), np.full(2, 2. + .5 * (2. - bias)))
    assert_array_equal(refit.fit(x, y).predict(x), y)


@pytest.mark.parametrize("validation", [False, True])
def test_weighted_continuation_survives_a_worker_restart(validation):
    def continue_training(model, x, y, weights, query):
        update = model.fit if validation else model.partial_fit
        return os.getpid(), model.predict_proba(query), update(x, y, sample_weight=weights)

    rng = np.random.default_rng(817)
    x = rng.normal(size=(87, 5))
    y = np.where(x[:, 0] > 0, 41, -7)
    weights = rng.uniform(.1, 2., len(y))
    model = rust.MLPClassifier(hidden_layer_sizes=6, random_state=np.random.RandomState(83),
                               batch_size=8, early_stopping=validation, warm_start=True,
                               validation_fraction=.25, max_iter=5).fit(x[:40], y[:40])
    query = x[79:]
    args = (sparse.csr_matrix(x[40:79]), y[40:79], weights[40:79], query)
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        (pid, before, saved), = joblib.Parallel(n_jobs=2)(
            [joblib.delayed(continue_training)(model, *args)])
    assert pid != os.getpid()
    assert_array_equal(before, model.predict_proba(query))
    continue_training(model, *args)
    if validation:
        assert len(saved.validation_scores_) == 10
    else:
        assert saved.validation_scores_ is None and saved.t_ == 5 * 40 + 39
    same_fit(model, saved, query)


def test_mlp_reducer_rejects_wrong_version_layout_and_trailing_data():
    model = rust.MLPClassifier(hidden_layer_sizes=(), max_iter=1, random_state=42)
    model.fit([[-1.], [1.]], ["rose", "rain"])
    restore, (version, native, payload) = model._model.__reduce__()
    assert version == 1 and native is rust._native.Mlp
    with pytest.raises(ValueError, match="unsupported fitted model version"):
        restore(version + 1, native, payload)
    # Sorted native labels [1, 2] could be valid in Rust, but cannot index
    # a two-element Python classes_ array. The v1 record stores [0, 1].
    shifted = payload.replace(b"classes\x82\x00\x01", b"classes\x82\x01\x02")
    for bad in (payload[:-1], payload + b"\0", shifted, payload.replace(b"Classifier", b"Regressor")):
        with pytest.raises(ValueError):
            restore(version, native, bad)


@pytest.mark.parametrize("cls", [rust.MLPClassifier, rust.MLPRegressor])
@pytest.mark.parametrize("partial", [False, True])
def test_native_prefix_owns_the_next_iteration_count(restore, cls, partial, capsys):
    x = np.arange(6.)[:, None]
    y = np.array([0, 1, 1, 0, 1, 0])
    first = cls(hidden_layer_sizes=(), warm_start=True, random_state=2, max_iter=3).fit(x, y)
    edited = restore(first)
    edited.loss_curve_[:] = [42.] * 10
    edited.n_features_in_, edited.n_iter_, edited.t_ = 9, 10, 100
    edited.verbose = True
    for model in (first, edited):
        (model.partial_fit if partial else model.fit)(x, y)
    same_fit(first, edited, x)
    assert edited.n_iter_ == (1 if partial else 3)
    assert edited.n_features_in_ == 1
    assert capsys.readouterr().out.splitlines() == [
        f"Iteration {i}, loss = {v:.8f}" for i, v in enumerate(first.loss_curve_[3:], 1)
    ]


def test_class_report_cannot_reassign_a_saved_output_column(restore):
    x = np.arange(6.)[:, None]
    y = np.array([2**53, 2**53 + 1] * 3, dtype=np.uint64)
    fit = rust.MLPClassifier(hidden_layer_sizes=(), warm_start=True, random_state=2, max_iter=2)
    fit.partial_fit(x, y, classes=y[:2])
    expected = restore(fit)
    fit.classes_[:] = [0, 1]
    saved = restore(fit)
    assert_array_equal(saved.predict(x), expected.predict(x), strict=True)
    with pytest.raises(ValueError):
        saved.partial_fit(x, np.arange(6) % 2, classes=[0, 1])
    with pytest.raises(ValueError, match="same classes"):
        saved.fit(x, np.arange(6) % 2)
    for model in (saved, expected):
        model.partial_fit(x, y, classes=y[:2][::-1])
        model.fit(x, y)
    same_fit(saved, expected, x)


@pytest.mark.parametrize("cls", [rust.MLPClassifier, rust.MLPRegressor])
def test_failed_verbose_report_does_not_publish_the_update(cls, monkeypatch, restore):
    x, y = np.arange(6.)[:, None], [0, 1, 1, 0, 1, 0]
    model = cls(hidden_layer_sizes=(), max_iter=2, random_state=71).fit(x, y)
    previous = restore(model)

    def broken_output(*args, **kwargs):
        raise BrokenPipeError

    with monkeypatch.context() as patch:
        patch.setattr("builtins.print", broken_output)
        with pytest.raises(BrokenPipeError):
            model.set_params(verbose=True).partial_fit(x, y)
    same_fit(model, previous, x)
    same_fit(model.set_params(verbose=False).partial_fit(x, y), previous.partial_fit(x, y), x)
