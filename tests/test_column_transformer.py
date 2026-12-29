"""Column selections and the fitted remainder must survive held-out transforms."""
import inspect
from threading import Barrier, Event, get_ident

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import preprocessing
from sklearn.base import clone
from sklearn.compose import ColumnTransformer as Reference
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import KFold
from sklearn.utils import get_tags

import sklearn_rust as rust


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_matrix])
@pytest.mark.parametrize("indirect", [False, True])
def test_column_selectors_keep_position_and_boolean_types(storage, indirect):
    x = storage([[10, 20, 30]])

    def select(cols):
        selector = (lambda _: cols) if indirect else cols
        return rust.ColumnTransformer([("pick", "passthrough", selector)]).fit_transform(x)

    for wrong in ([1.9], [-.1], ["1"], [True, 0], [0, np.bool_(False)], 1.5, True, [[1]], [False],
                  np.array([], dtype=bool)):
        with pytest.raises(ValueError):
            select(wrong)
    for cols, expected in [(np.int32(-1), [30]), ([-1, 0], [30, 10]), (np.array([2, 1]), [30, 20]),
                           (slice(None, None, -1), [30, 20, 10]), ([], []),
                           ([True, False, True], [10, 30]), (np.array([False, True, False]), [20])]:
        z = select(cols)
        assert_array_equal(z.toarray() if sparse.issparse(z) else z, [expected])


@pytest.mark.parametrize("name", ["remainder", "n_jobs", "left", "bad__step", "transformer_weights"])
def test_ambiguous_names_fail_before_fitting_and_keep_previous_lineage(name):
    class MustNotFit:
        def fit(self, x, y):
            pytest.fail("branch fit ran before name validation")

    x = [[3, 7]]
    model = rust.ColumnTransformer([("left", "passthrough", [0])], remainder="passthrough",
                                   transformer_weights={"remainder": 0.})
    assert_array_equal(model.fit_transform(x), [[3, 0]])
    lineage = model.lineage_
    model.set_params(transformers=[("left", MustNotFit(), [0]), (name, "passthrough", [1])])
    with pytest.raises(ValueError, match=name):
        model.fit(x)
    assert model.lineage_ is lineage
    assert_array_equal(model.transform(x), [[3, 0]])


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_remainder_fits_remaining_columns_in_input_order(method):
    x = np.array([[1., 5., 7., 4.], [2., 7., 3., 8.], [3., 9., 5., 12.]])
    query = [[4., 11., 0., 8.]]

    def make(cls, template):
        return cls([("first", template, [-1]), ("omit", "drop", [1])], remainder=template)

    template = rust.StandardScaler().fit([[11.], [13.]])
    model = make(rust.ColumnTransformer, template)
    ref = make(Reference, preprocessing.StandardScaler())
    train, expected = getattr(model, method)(x), getattr(ref, method)(x)
    if method == "fit_transform":
        assert_allclose(train, expected, atol=1e-14)
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-14)
    name, other, columns = model.transformers_[-1]
    assert (name, columns) == ("remainder", [0, 2])
    assert other is not template and other is not model.transformers_[0][1]
    assert_array_equal(template.mean_, [12.])
    model.set_params(remainder="drop")
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-14)
    assert model.fit_transform(x).shape == (3, 1)


def test_remainder_clones_templates_but_respects_a_frozen_mapping():
    x = np.array([[1., 10.], [2., 20.], [3., 30.]])
    columns = [("id", "passthrough", [0])]
    template = rust.StandardScaler()
    model = rust.ColumnTransformer(columns, remainder=template).fit(x)
    assert not hasattr(template, "mean_")
    assert_allclose(model.transform([[4., 40.]]), [[4., np.sqrt(6.)]])

    # A frozen remainder should use its existing mean of 5, not learn 20.
    frozen = rust.FrozenEstimator(template.fit([[4.], [6.]]))
    model.set_params(remainder=frozen).fit(x)
    assert_array_equal(model.transform([[4., 40.]]), [[4., 35.]])
    # With no columns left the remainder must not even be asked to fit.
    unused = rust.FrozenEstimator(rust.StandardScaler())
    assert_array_equal(model.set_params(remainder=unused).fit_transform(x[:, :1]), x[:, :1])
    assert len(model.transformers_) == 1


def test_sparse_remainder_uses_training_density_and_skips_empty_selection():
    def make(cls, lib):
        return cls([("unused", lib.StandardScaler(), []), ("id", "drop", [0])],
                   remainder=lib.OneHotEncoder(handle_unknown="ignore"))

    x = np.arange(16).reshape(8, 2)
    model = make(rust.ColumnTransformer, rust)
    ref = make(Reference, preprocessing)
    a, b = model.fit_transform(x), ref.fit_transform(x)
    assert model.sparse_output_ and a.format == b.format == "csr"
    assert_array_equal(a.toarray(), b.toarray())
    q = [[2, 9], [0, 30]]
    assert_array_equal(model.transform(q).toarray(), ref.transform(q).toarray())
    assert not hasattr(model.transformers_[0][1], "n_features_in_")


def test_supervised_remainder_keeps_cross_fitted_training_rows():
    x = np.array([[1, 0], [2, 1], [3, 0], [4, 1]])
    y = np.array([1., 2., 7., 8.])
    opts = dict(cv=KFold(2), target_type="continuous", smooth=0.)
    steps = [("original", "passthrough", [0])]
    model = rust.ColumnTransformer(steps, remainder=rust.TargetEncoder(**opts))
    ref = Reference(steps, remainder=preprocessing.TargetEncoder(**opts))
    training = model.fit_transform(x, y)
    assert_allclose(training, ref.fit_transform(x, y))
    assert_allclose(model.transform(x), ref.transform(x))
    assert not np.array_equal(training[:, 1], model.transform(x)[:, 1])


def test_invalid_remainder_or_query_cannot_change_the_fitted_schema():
    x = np.arange(12.).reshape(4, 3)
    model = rust.ColumnTransformer([("keep", "passthrough", [2])], remainder="passthrough")
    with pytest.raises(NotFittedError):
        model.transform(x)
    old = model.fit_transform(x)
    for bad in (None, "typo", rust.Ridge(), rust.OneHotEncoder(handle_unknown="bad")):
        with pytest.raises((ValueError, TypeError)):
            model.set_params(remainder=bad).fit(x)
        assert_array_equal(model.transform(x), old)
    for invalid in (x[:, :2], np.c_[x, x], x[0]):
        with pytest.raises(ValueError):
            model.transform(invalid)


@pytest.mark.parametrize("storage", [sparse.csr_matrix, sparse.csc_array, sparse.coo_matrix])
@pytest.mark.parametrize("threshold", [0., .25, 1.])
@pytest.mark.parametrize("jobs", [None, 2])
def test_weighted_sparse_columns_and_remainder_match_reference(storage, threshold, jobs):
    x = np.eye(8, 4)
    q = np.arange(12.).reshape(3, 4)
    weights = {"scale": .5, "remainder": -2., "id": 3}

    def make(cls, lib, jobs):
        branches = [("scale", lib.StandardScaler(with_mean=False), [3, 0]),
                    ("empty", "passthrough", []), ("id", "passthrough", [2])]
        return cls(branches, remainder=lib.MaxAbsScaler(), n_jobs=jobs,
                   sparse_threshold=threshold, transformer_weights=weights)

    ref = make(Reference, preprocessing, None)
    model = clone(make(rust.ColumnTransformer, rust, jobs))
    inputs = storage(x)
    a = model.fit_transform(inputs)
    b = ref.fit_transform(sparse.csr_matrix(x))
    assert model.sparse_output_ == ref.sparse_output_ == (threshold > .125)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    assert [branch.inputs for branch in model.lineage_] == [(3, 0), (), (2,), (1,)]
    for got, want in ((a, b), (model.transform(storage(q)), ref.transform(sparse.csr_matrix(q)))):
        if model.sparse_output_:
            assert got.format == want.format == "csr"
            got, want = got.toarray(), want.toarray()
        assert_allclose(got, want, rtol=1e-13)
    assert_allclose(model.inverse_transform(a).astype(float), x, atol=1e-14)
    assert_array_equal(inputs.toarray(), x)


def test_sparse_tags_follow_branches_and_the_remainder():
    def signature(cls):
        return [(p.name, p.kind, p.default) for p in inspect.signature(cls).parameters.values()]

    assert signature(rust.ColumnTransformer) == signature(Reference)
    model = rust.ColumnTransformer([("scale", rust.StandardScaler(), [0])], remainder="passthrough")
    assert not get_tags(model).input_tags.sparse
    assert get_tags(model.set_params(scale__with_mean=False)).input_tags.sparse
    assert not get_tags(model.set_params(remainder=rust.StandardScaler())).input_tags.sparse
    assert get_tags(model.set_params(remainder="drop", scale="passthrough")).input_tags.sparse
    assert get_tags(model.set_params(scale=preprocessing.MaxAbsScaler())).input_tags.sparse


def test_sparse_selection_keeps_integer_ids_and_widens_duplicate_entries(monkeypatch):
    model = rust.ColumnTransformer([("id", "passthrough", [1])], remainder="passthrough",
                                   sparse_threshold=1., n_jobs=2)
    x = sparse.coo_matrix((np.array([100, 100, -2], dtype=np.int8),
                           ([0, 0, 1], [1, 1, 0])), shape=(4, 2))
    ids = sparse.csr_matrix(np.array([[0, 2**63 + 1], [0, 0]], dtype=np.uint64))

    def fail(*args, **kwargs):
        pytest.fail("expanded a sparse input or branch")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", fail)
    monkeypatch.setattr(sparse.csr_matrix, "todense", fail)
    for f in (model.fit_transform, model.transform):
        assert_array_equal(f(x).data, [200., -2.])
        assert_array_equal(f(ids).data, ids.data)
    assert_array_equal(x.data, [100, 100, -2])
    model.set_params(remainder=rust.MaxAbsScaler())
    with pytest.raises(ValueError, match="id.*lose integer precision"):
        model.fit(ids)


def test_parallel_branches_reassemble_in_declaration_order_and_preserve_fitted_state(capsys):
    events = [Event(), Event()]
    barrier = Barrier(2, timeout=10)
    caller = get_ident()

    class Branch:
        def fit(self, X, y):
            self.index = X[0, 0]
            self.worker = get_ident()
            self.calls = 0
            return self

        def transform(self, X):
            # Both operations must overlap, and the second branch finishes first.
            assert X.format == "csr"
            barrier.wait()
            event = events[self.calls]
            self.calls += 1
            if self.index:
                event.set()
            else:
                assert event.wait(timeout=10)
            return X

    template = Branch()
    model = rust.ColumnTransformer([("first", template, [0]), ("last", template, [1]),
                                    ("omit", "drop", [2])], n_jobs=2, verbose=True)
    x = np.arange(18).reshape(6, 3)
    assert_array_equal(model.fit_transform(sparse.coo_array(x)), x[:, :2])
    log = capsys.readouterr().out
    assert log.count("[ColumnTransformer]") == 2 and "first" in log and "last" in log and "omit" not in log
    assert not hasattr(template, "worker")
    assert len({caller, *(branch.worker for _, branch, _ in model.transformers_[:2])}) == 3
    old = model.transformers_
    for opts, error in [(dict(n_jobs=0), "n_jobs"), (dict(verbose=1), "verbose"),
                        (dict(transformer_weights={"remainder": np.nan}), "finite scalar"),
                        (dict(transformer_weights=[]), "transformer_weights")]:
        model.set_params(n_jobs=2, verbose=False, transformer_weights=None,
                         transformers=[], remainder="passthrough").set_params(**opts)
        with pytest.raises(ValueError, match=error):
            model.fit(x)
    assert model.transformers_ is old
    model.set_params(transformer_weights=None)
    assert_array_equal(model.transform(sparse.csc_matrix(x[::-1])), x[::-1, :2])


@pytest.mark.parametrize("weight", [-2., 49., 1.e-318])
def test_live_weights_and_zero_weight_recovery_keep_unaffected_fields(weight):
    x = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
    steps = [("city", rust.OneHotEncoder(), [0])]
    weights = {"city": weight, "remainder": .5}
    model = rust.ColumnTransformer(steps, remainder="passthrough", sparse_threshold=1.,
                                   transformer_weights=weights)
    values = model.fit_transform(x)
    assert values.format == "csr"
    before = values.data.copy()
    assert_array_equal(model.inverse_transform(values), x)
    assert_array_equal(values.data, before)
    zeroed = model.set_params(transformer_weights={"city": 0.}).transform(x)
    assert_array_equal(zeroed.toarray()[:, :-1], 0.)
    part = model.inverse_transform(zeroed, partial=True)
    assert_array_equal(part.missing, [[True, False]] * 4)
    assert_array_equal(part.values[:, 1], x[:, 1])
    with pytest.raises(ValueError, match="city.*zero weight"):
        model.inverse_transform(zeroed)


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_array])
def test_integer_weight_preserves_wide_ids_and_rejects_overflow(storage):
    model = rust.ColumnTransformer([], remainder="passthrough", sparse_threshold=1.,
                                   transformer_weights={"remainder": -2})
    x = np.array([[2**55 + 1], [0]], dtype=np.int64)
    output = model.fit_transform(storage(x))
    assert isinstance(output, storage if storage is sparse.csr_array else np.ndarray)
    assert model.inverse_transform(output).tolist() == x.tolist()
    with pytest.raises(ValueError, match="overflow"):
        model.transform(storage(np.array([[90]], dtype=np.int8)))
