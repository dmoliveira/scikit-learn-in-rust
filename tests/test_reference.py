"""Numerical checks against the independent Python implementations."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import cluster, feature_selection, impute, linear_model, naive_bayes, neighbors, preprocessing
from sklearn.metrics import adjusted_rand_score
from sklearn import dummy, metrics
from sklearn.base import clone

import sklearn_rust as rust


@pytest.mark.parametrize("values", [
    np.array([True, False, False, True]),
    np.array([b"\xff", b"a", b"\x00x", b"a"], dtype="S2"),
    np.array([1., -1., 1., 0.], dtype=np.float32),
    np.array([2**64 - 1, 2**63, 2**64 - 2, 2**63 + 1, 2**63 - 1, 1, 2**64 - 1], dtype=np.uint64),
])
def test_label_encoder_keeps_exact_vocabulary_and_dtype(values):
    ours = rust.LabelEncoder().fit(values[::-1])
    ref = preprocessing.LabelEncoder().fit(values[::-1])
    assert_array_equal(ours.classes_, ref.classes_, strict=True)
    codes = ref.transform(values)
    assert_array_equal(ours.transform(values), codes, strict=True)
    assert_array_equal(ours.inverse_transform(codes), values, strict=True)
    assert_array_equal(ours.fit_transform(values), codes, strict=True)
    if values.dtype.kind == "u":
        with pytest.raises(ValueError):
            ours.transform(np.array([2**63 + 2], dtype=np.uint64))


def test_upper_unsigned_categories_compare_exactly_with_floats():
    # The first two integers would tie in f64. The final float lies just
    # beyond the full u64 range, not at its largest valid integer.
    rows = [[2**63 + 1], [float(2**63)], [2**63], [2**64 - 1], [float(2**64)], [-1]]
    codes = [2, 1, 1, 3, 4, 0]
    assert_array_equal(rust.OrdinalEncoder().fit_transform(rows)[:, 0], codes)
    hot = rust.OneHotEncoder(sparse_output=False).fit_transform(rows)
    assert_array_equal(hot, np.eye(5)[codes])


@pytest.mark.parametrize("keys", [
    [b"", b"\0", b"\0\0"], [b"x", b"x\0", b"x\0\0"],
    [1, b"1", b"2"], [1, b"\xff", "é"],
])
def test_reported_vocabulary_identifies_each_actual_indicator(keys):
    rows = [[key] for key in keys[::-1]]
    for model in (rust.OneHotEncoder(), rust.OrdinalEncoder(), rust.MultiLabelBinarizer()):
        out = model.fit_transform(rows)
        public = model.classes_ if hasattr(model, "classes_") else model.categories_[0]
        assert public.tolist() == keys
        assert [row[0] for row in model.inverse_transform(out)] == keys[::-1]
    hot = rust.OneHotEncoder(drop="first").fit(rows)
    assert hot.get_feature_names_out().tolist() == [f"x0_{v}" for v in keys[1:]]
    assert_array_equal(hot.transform(rows).toarray(), [[0, 1], [1, 0], [0, 0]])


def test_a_separate_bytes_column_cannot_turn_numeric_categories_into_bytes():
    rows = [[5, b"a"], [7, b"b"]]
    for model in (rust.OneHotEncoder(), rust.OrdinalEncoder()):
        encoded = model.fit_transform(rows)
        assert [column.tolist() for column in model.categories_] == [[5, 7], [b"a", b"b"]]
        assert model.inverse_transform(encoded).tolist() == rows


@pytest.mark.parametrize("flag", [bool, np.bool_])
@pytest.mark.parametrize("number", [20, 2.5, 2**63 + 1])
def test_mixed_categories_preserve_boolean_representatives(flag, number):
    rows = [[flag(True), number], [flag(False), number]]
    hot = rust.OneHotEncoder().fit(rows)
    assert hot.get_feature_names_out().tolist() == ["x0_False", "x0_True", f"x1_{number}"]
    for model in (hot, rust.OrdinalEncoder().fit(rows), rust.MultiLabelBinarizer().fit(rows)):
        keys = model.classes_ if hasattr(model, "classes_") else model.categories_[0]
        assert keys.tolist()[0] is False and keys.tolist()[1] is True
        # Numeric comparisons still accept 0 and 1, but fitted values decode as flags.
        out = model.transform([[1, number], [0, number]])
        values = model.inverse_transform(out)
        assert values[0][0] is True and values[1][0] is False


@pytest.mark.parametrize("name", ["OneHotEncoder", "OrdinalEncoder"])
def test_sparse_rows_are_not_scalar_categories(name):
    sparse = pytest.importorskip("scipy.sparse")
    x = np.array([[1., 0.], [0., 2.], [1., 1.], [0., 0.]])
    for lib in (rust, preprocessing):
        for query in (sparse.csr_array(x), sparse.csc_matrix(x)):
            encoder = getattr(lib, name)().fit(x)
            for operation in (encoder.transform, encoder.fit):
                with pytest.raises(TypeError, match="[Ss]parse"):
                    operation(query)
            assert encoder.n_features_in_ == 2


@pytest.mark.parametrize("name", ["OrdinalEncoder", "OneHotEncoder"])
@pytest.mark.parametrize("rows", [
    np.array([[b"\xff"], [b"a"], [b"\x00x"]], dtype="S2"),
    np.array([[True, b"b"], [False, b"a"], [True, b"\xff"]], dtype=object),
    np.array([[2**53 + 1], [float(2**53)]], dtype=object),
    np.array([[.1], [.2]], dtype=np.float32),
])
def test_category_values_match_their_encoded_columns(name, rows):
    opts = {"sparse_output": False} if name == "OneHotEncoder" else {}
    model, ref = (getattr(lib, name)(**opts).fit(rows) for lib in (rust, preprocessing))
    for ours, expected in zip(model.categories_, ref.categories_, strict=True):
        assert_array_equal(ours, expected, strict=True)
        assert list(map(type, ours)) == list(map(type, expected))
    codes = model.transform(rows)
    assert_array_equal(codes, ref.transform(rows))
    restored = model.inverse_transform(codes)
    assert_array_equal(restored, rows)
    if rows.dtype == object:
        assert list(map(type, restored.flat)) == list(map(type, rows.flat))


@pytest.mark.parametrize("name", ["r2_score", "mean_absolute_error", "mean_squared_error", "root_mean_squared_error"])
def test_regression_scores(name, data):
    _, y, _ = data
    score = getattr(rust.metrics, name)
    ref = getattr(metrics, name)
    for actual in (y[:100], np.ones(100)):
        assert_allclose(score(actual, y[100:200]), ref(actual, y[100:200]))
    with pytest.raises(ValueError):
        score(y, y[:-1])


def test_classification_scores():
    y = ["ok"] * 8 + ["late"] * 2
    pred = ["ok"] * 7 + ["late", "ok", "late"]
    for name in ("accuracy_score", "balanced_accuracy_score", "f1_score"):
        kwargs = {"pos_label": "late"} if name == "f1_score" else {}
        assert_allclose(getattr(rust.metrics, name)(y, pred, **kwargs),
                        getattr(metrics, name)(y, pred, **kwargs))


def test_baselines_ignore_query_features(data):
    x, y, query = data
    labels = np.where(y < 0, "first", "second")
    model = rust.DummyClassifier().fit(x, labels)
    ref = dummy.DummyClassifier().fit(x, labels)
    assert_array_equal(model.predict(query), ref.predict(query))
    assert_allclose(model.predict_proba(query), ref.predict_proba(query))
    for strategy in ["mean", "median"]:
        reg = rust.DummyRegressor(strategy=strategy).fit(x, y)
        control = dummy.DummyRegressor(strategy=strategy).fit(x, y)
        assert_allclose(reg.predict(query), control.predict(query))


@pytest.fixture
def data():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(4103, 9))
    x[:, 3] = 1.0
    x[:, -1] = x[:, 1] + x[:, 2]
    y = x @ rng.normal(size=x.shape[1]) + rng.normal(size=len(x))
    return x, y, rng.normal(size=(150, 9))


@pytest.mark.parametrize("with_mean", [False, True])
@pytest.mark.parametrize("with_std", [False, True])
@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_standard_scaler_units_and_array_ownership(with_mean, with_std, copy, dtype):
    opts = dict(copy=copy, with_mean=with_mean, with_std=with_std)
    x = np.array([[1., -2., 7.], [3., 5., 7.], [6., 1., 7.]], dtype=dtype)
    model = clone(rust.StandardScaler().set_params(**opts)).fit(x)
    ref = preprocessing.StandardScaler(**opts).fit(x)
    assert model.get_params() == ref.get_params() == opts
    for attr in ("mean_", "var_", "scale_"):
        expected = getattr(ref, attr)
        if expected is None:
            assert getattr(model, attr) is None
        else:
            assert_allclose(getattr(model, attr), expected)

    # Negative row stride and unused columns interspersed with live values.
    raw = np.random.default_rng(335).normal(size=(17, 6)).astype(dtype)
    before = raw.copy()
    view = raw[::-1, ::2]
    expected = ref.transform(view.copy())
    actual = model.transform(view)
    assert (actual is view) == (not copy)
    assert actual.dtype == dtype
    assert_allclose(actual, expected, rtol=0 if dtype != np.float64 else 1e-14)
    if copy:
        assert not np.shares_memory(actual, raw)
        assert_array_equal(raw, before)
    else:
        assert_array_equal(raw[:, 1::2], before[:, 1::2])
    # Method-specific copy overrides work in both directions.
    frozen = actual.copy()
    restored = model.inverse_transform(actual, copy=not copy)
    assert (restored is actual) == copy
    assert restored.dtype == dtype
    assert_allclose(restored, ref.inverse_transform(expected), rtol=0 if dtype != np.float64 else 1e-13)
    if not copy:
        assert_array_equal(actual, frozen)
    override = model.transform(view, copy=not copy)
    assert (override is view) == copy


def test_standard_scaler_copy_fallbacks_and_rejected_writes():
    model = rust.StandardScaler(copy=False, with_mean=False).fit([[0., 1.], [4., 3.]])
    integers = np.array([[2, 3]])
    frozen = integers.astype(np.float64)
    frozen.flags.writeable = False
    for x in (integers, frozen):
        out = model.transform(x)
        assert out.flags.writeable and out.dtype == np.float64
        assert not np.shares_memory(x, out)
        assert_array_equal(out, [[1., 3.]])
        assert_array_equal(x, [[2, 3]])
    for x in (np.ones((2, 1)), np.array([[3., 2.], [5., np.inf]])):
        before = x.copy()
        with pytest.raises(ValueError):
            model.transform(x)
        assert_array_equal(x, before)
    with pytest.raises(ValueError):
        model.fit([[0., -np.inf]])
    assert_array_equal(model.transform(integers), [[1., 3.]])


def test_scaler_refit_settings_do_not_depend_on_query_dtype():
    x = np.array([[1., 5.], [3., 9.]])
    model = rust.StandardScaler(with_std=False).fit(x)
    model.set_params(with_std=True)
    for dtype in (np.float32, np.float64):
        with pytest.raises(ValueError, match="Refit"):
            model.transform(x.astype(dtype))
    assert_array_equal(model.fit_transform(x), [[-1., -1.], [1., 1.]])
    for key in ("with_mean", "with_std", "copy"):
        with pytest.raises(ValueError, match=key):
            model.set_params(**{key: "false"}).partial_fit(x)
        assert model.n_samples_seen_ == len(x)
        model.set_params(**{key: True})


def test_strided_scaling_and_independent_batches(data):
    x, _, query = data
    x = x[::-1, ::2]
    reference = preprocessing.StandardScaler().fit(x)
    scaler = rust.StandardScaler()
    for chunk in np.array_split(x, 17):
        scaler.partial_fit(chunk)
    assert_allclose(scaler.var_, reference.var_, atol=1e-12)
    z = scaler.transform(query[:, ::2])
    assert_allclose(z, reference.transform(query[:, ::2]), atol=1e-12)
    assert_allclose(scaler.inverse_transform(z), query[:, ::2], atol=1e-12)


def test_scaler_inverse_checks_width_and_tracks_only_accepted_samples():
    scaler = rust.StandardScaler()
    reference = preprocessing.StandardScaler()
    x = np.array([[8., 7.], [12., 7.], [5., 7.], [11., 8.]])
    scores = np.array([[0., -2.], [1.5, 0.5], [-3., 4.]])[::-1, ::-1]
    copy = scores.copy()
    with pytest.raises(ValueError):
        scaler.inverse_transform(scores)
    for count, batch in [(2, x[:2]), (4, x[2:])]:
        reference.partial_fit(batch)
        scaler.partial_fit(batch)
        assert scaler.n_samples_seen_ == reference.n_samples_seen_ == count
        with pytest.raises(ValueError):
            scaler.partial_fit([[1., 2.], [3., np.inf]])
        for model in (reference, scaler):
            with pytest.raises(ValueError):
                model.inverse_transform([[1.], [-2.]])
        assert scaler.n_samples_seen_ == count
        assert_allclose(scaler.inverse_transform(scores), reference.inverse_transform(scores))
        assert_array_equal(scores, copy)
    scaler.fit(x[:1])
    assert scaler.n_samples_seen_ == 1
    assert_array_equal(scaler.inverse_transform([[1., -2.]]), [[9., 5.]])


@pytest.mark.parametrize("alpha", [0.05, 10, 1000])
def test_streaming_ridge(data, alpha):
    x, y, query = data
    reference = linear_model.Ridge(alpha=alpha).fit(x, y)
    model = rust.Ridge(alpha)
    for batch in np.array_split(np.arange(len(x)), 11):
        model.partial_fit(x[batch], y[batch])
    assert_allclose(model.predict(query), reference.predict(query), atol=1e-9)
    assert_allclose(model.coef_, reference.coef_, atol=1e-9)
    assert clone(model).alpha == alpha


@pytest.mark.parametrize("name", ["RobustScaler", "MaxAbsScaler", "MinMaxScaler"])
def test_scaling_train_only_with_outliers_and_constants(name, data):
    x, _, query = data
    x = x[:200, ::-1].copy()
    x[1, 0] = -1e5
    x[:, 1] = 0
    model = getattr(rust, name)()
    ref = getattr(preprocessing, name)().fit(x)
    if name == "RobustScaler":
        model.fit(x)
        assert_allclose(model.center_, ref.center_)
    else:
        for batch in np.array_split(x, 9):
            model.partial_fit(batch)
    assert_allclose(model.scale_, ref.scale_, atol=1e-14)
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-14)
    assert_allclose(model.inverse_transform(model.transform(query)), query, atol=1e-9)


def test_minimum_norm_solution(data):
    x, y, query = data
    reference = linear_model.LinearRegression().fit(x, y)
    model = rust.LinearRegression().fit(x, y)
    assert_allclose(model.coef_, reference.coef_, atol=1e-9)
    assert_allclose(model.predict(query), reference.predict(query), atol=1e-9)


def test_class_posteriors_with_late_class(data):
    x, _, query = data
    x, query = x[:, :3], query[:, :3]
    labels = np.where(x[:, 0] > 0, "green", "blue")
    model = rust.GaussianNB()
    for cls in np.unique(labels):
        keep = labels == cls
        model.partial_fit(x[keep], labels[keep], classes=["blue", "green"])
    reference = naive_bayes.GaussianNB().fit(x, labels)
    assert_allclose(model.predict_proba(query), reference.predict_proba(query), atol=1e-10)
    assert_array_equal(model.predict(query), reference.predict(query))


def test_cluster_partition_and_inertia():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(center, 0.1, (200, 2)) for center in [-4, 0, 4]])
    model = rust.KMeans(3, random_state=5).fit(x)
    reference = cluster.KMeans(3, random_state=5).fit(x)
    assert adjusted_rand_score(reference.labels_, model.predict(x)) == 1.0
    assert_allclose(model.inertia_, reference.inertia_)


def test_density(data):
    x, _, query = data
    model = rust.KernelDensity(0.8).fit(x)
    reference = neighbors.KernelDensity(bandwidth=0.8).fit(x)
    assert_allclose(model.score_samples(query), reference.score_samples(query), atol=1e-10)


def test_nearest_centroid(data):
    x, y, query = data
    labels = np.select([y < -1, y > 1], ["low", "high"], default="mid")
    x, query = x[:, :3], query[:, :3]
    model = rust.NearestCentroid().fit(x, labels)
    ref = neighbors.NearestCentroid().fit(x, labels)
    assert_allclose(model.centroids_, ref.centroids_)
    assert_array_equal(model.predict(query), ref.predict(query))
    with pytest.raises(ValueError):
        model.fit(x, np.zeros(len(x)))


@pytest.mark.parametrize("norm", ["l1", "l2", "max"])
def test_row_transforms(norm):
    x = np.array([[0, 0, 0], [-2, 0, 3], [1, 1, 2]], dtype=float)
    assert_allclose(rust.Normalizer(norm).fit_transform(x),
                    preprocessing.Normalizer(norm).fit_transform(x))
    assert_array_equal(rust.Binarizer(threshold=1).transform(x),
                       preprocessing.Binarizer(threshold=1).transform(x))
    with pytest.raises(ValueError):
        rust.Normalizer(norm).fit(x).transform([[1]])


@pytest.mark.parametrize("strategy", ["mean", "median"])
def test_imputation_and_selection(strategy):
    x = np.array([[1., 2., np.nan], [2., 2., np.nan], [12., 2., np.nan], [np.nan, 2., np.nan]])
    test = np.array([[np.nan, 99., np.nan], [1., -4., 7.]])
    opts = dict(strategy=strategy, keep_empty_features=True)
    ours = rust.SimpleImputer(**opts).fit(x)
    ref = impute.SimpleImputer(**opts).fit(x)
    assert_allclose(ours.statistics_, ref.statistics_)
    assert_allclose(ours.transform(test), ref.transform(test))
    assert rust.SimpleImputer().fit_transform(x).shape == (4, 2)
    selector = rust.VarianceThreshold(0.1).fit(ours.transform(x))
    control = feature_selection.VarianceThreshold(0.1).fit(ref.transform(x))
    assert_array_equal(selector.get_support(), control.get_support())
    assert_allclose(selector.transform(ours.transform(test)), control.transform(ref.transform(test)))


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_neighbors_match_brute_search(data, weights):
    x, y, query = data
    x, query = x[:201, ::2], query[:21, ::2]
    y = y[:len(x)]
    labels = np.where(y < -1, "low", np.where(y > 1, "high", "middle"))
    params = dict(n_neighbors=7, weights=weights)
    cls = rust.KNeighborsClassifier(**params).fit(x, labels)
    ref = neighbors.KNeighborsClassifier(**params, algorithm="brute").fit(x, labels)
    assert_array_equal(cls.classes_, ref.classes_)
    assert_array_equal(cls.predict(query), ref.predict(query))
    assert_allclose(cls.predict_proba(query), ref.predict_proba(query), atol=1e-12)
    distances, indices = ref.kneighbors(query)
    assert_array_equal(cls.kneighbors(query, return_distance=False), indices)
    assert_allclose(cls.kneighbors(query)[0], distances, atol=1e-12)
    reg = rust.KNeighborsRegressor(**params).fit(x, y)
    ref_reg = neighbors.KNeighborsRegressor(**params, algorithm="brute").fit(x, y)
    assert_allclose(reg.predict(query), ref_reg.predict(query), atol=1e-12)
    assert_array_equal(reg.kneighbors(query)[1], indices)
    assert clone(reg).get_params() == params


def test_neighbors_duplicate_rows_and_failed_refit():
    x = [[2], [2], [4], [6]]
    y = ["z", "a", "z", "z"]
    model = rust.KNeighborsClassifier(4, weights="distance").fit(x, y)
    ref = neighbors.KNeighborsClassifier(4, weights="distance").fit(x, y)
    assert_allclose(model.predict_proba([[2]]), ref.predict_proba([[2]]))
    with pytest.raises(ValueError):
        model.fit(x, ["other"])
    assert_array_equal(model.predict([[2]]), ["a"])
    with pytest.raises(ValueError):
        rust.KNeighborsRegressor(0).fit(x, [1, 2, 3, 4])
    with pytest.raises(ValueError):
        rust.KNeighborsClassifier(1, weights="bad").fit(x, y)
    with pytest.raises(ValueError):
        model.score(x, np.asarray(y).reshape(-1, 1))


def test_reject_bad_batches_without_corrupting_model():
    model = rust.Ridge().fit([[0], [1]], [0, 1])
    before = model.predict([[2]])
    with pytest.raises(ValueError):
        model.partial_fit([[1, 2]], [3])
    assert_allclose(model.predict([[2]]), before)
    with pytest.raises(ValueError):
        rust.StandardScaler().fit([[np.inf]])
    with pytest.raises(ValueError):
        rust.GaussianNB().predict([[0]])
