"""Check fitted predictions, independent copies and the next update after reload."""
import os
import pickle

import joblib
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy.sparse import csr_matrix

import sklearn_rust as rust


X = np.random.default_rng(161).normal(size=(73, 5))
Y = 1.7 * X[:, 0] - X[:, 3] + 0.2
QUERY = np.random.default_rng(162).normal(size=(11, 5))


def test_ridge_resumes_from_the_old_statistics_without_mutating_the_original(restore):
    original = rust.Ridge(alpha=.03).partial_fit(X[:49], Y[:49])
    before = original.predict(QUERY)
    restored = restore(original)
    assert_array_equal(restored.predict(QUERY), before)
    restored.set_params(alpha=2.).partial_fit(X[49:], Y[49:])
    control = rust.Ridge(alpha=2.).partial_fit(X[:49], Y[:49]).partial_fit(X[49:], Y[49:])
    assert_array_equal(restored.predict(QUERY), control.predict(QUERY))
    assert_array_equal(original.predict(QUERY), before)
    original.set_params(alpha=2.).partial_fit(X[49:], Y[49:])
    assert_array_equal(original.predict(QUERY), control.predict(QUERY))


def test_saved_aliases_follow_the_copy_even_when_the_native_value_comes_first(restore):
    line = rust.Ridge().partial_fit(X[:49], Y[:49])
    stats, resumed, predictor = restore((line._stats, line, line._model))
    assert stats is resumed._stats and stats is not line._stats
    assert predictor is resumed._model and predictor is not line._model
    resumed.partial_fit(X[49:], Y[49:])
    coef, intercept = stats.solve(1.).parameters()
    assert_array_equal(coef, resumed.coef_)
    assert intercept == resumed.intercept_
    assert_array_equal(predictor.parameters()[0], line.coef_)


def test_linear_coefficient_export_is_a_writable_snapshot():
    line = rust.Ridge().fit(X, Y)
    before = line.predict(QUERY)
    coef, _ = line._model.parameters()
    assert isinstance(coef, np.ndarray) and coef.dtype == np.float64
    coef[:] = np.nan
    assert_array_equal(line._model.parameters()[0], line.coef_)
    assert_array_equal(line.predict(QUERY), before)


def test_ridge_reload_can_grow_past_the_initial_reservation():
    # 1,025 squared doubles exceed the reader's 8 MiB reservation.
    # Compare all statistics after updating the last column, without
    # needing a cubic solve to observe a lost entry.
    x = np.random.default_rng(318).normal(size=(4, 1025))
    stats = rust._native.NormalEquations(x[:3], Y[:3])
    resumed = pickle.loads(pickle.dumps(stats, protocol=pickle.HIGHEST_PROTOCOL))
    x[3, -1] = 100.
    resumed.update(x[3:], Y[3:4])
    assert resumed.__reduce__()[1][2] != stats.__reduce__()[1][2]
    stats.update(x[3:], Y[3:4])
    assert resumed.__reduce__()[1][2] == stats.__reduce__()[1][2]


@pytest.mark.parametrize("with_mean", [False, True])
@pytest.mark.parametrize("with_std", [False, True])
def test_scaler_keeps_moments_including_a_previously_constant_column(restore, with_mean, with_std):
    first = X[:49].copy()
    first[:, 1] = 3.
    options = dict(with_mean=with_mean, with_std=with_std)
    original = rust.StandardScaler(**options).fit(first)
    restored = restore(original)
    assert restored.get_params() == original.get_params()
    assert_array_equal(restored.transform(QUERY), original.transform(QUERY))
    restored.partial_fit(X[49:])
    control = rust.StandardScaler(**options).fit(first).partial_fit(X[49:])
    for attr in ("mean_", "var_", "scale_"):
        assert_array_equal(getattr(restored, attr), getattr(control, attr))
    assert_array_equal(restored.transform(QUERY), control.transform(QUERY))
    assert_array_equal(restored.inverse_transform(QUERY), control.inverse_transform(QUERY))
    assert original.n_samples_seen_ == 49 and restored.n_samples_seen_ == 73
    if with_std:
        assert original.var_[1] == 0. and restored.var_[1] > 0.


@pytest.mark.parametrize("scaler", [rust.MinMaxScaler, rust.MaxAbsScaler])
def test_same_unit_scale_can_hide_different_extrema(restore, scaler):
    probe = [[.25]]
    for maximum, expected in [(0., .5), (1., .25)]:
        saved = scaler().fit([[0.], [maximum]])
        assert_array_equal(saved.transform(probe), probe)
        resumed = restore(saved)
        with pytest.raises(ValueError):
            resumed.partial_fit([[4., 5.]])
        resumed.partial_fit([[.5]])
        assert_array_equal(saved.transform(probe), probe)
        assert_array_equal(resumed.transform(probe), [[expected]])
        assert_array_equal(restore(resumed).inverse_transform([[expected]]), probe)


@pytest.mark.parametrize("add_indicator", [False, True])
def test_saved_numeric_pipeline_keeps_the_training_columns_and_units(restore, add_indicator):
    train = X.copy()
    train[::4, 0], train[:, 1], train[:, 3] = np.nan, np.nan, 7.
    query = QUERY.copy()
    query[::2, 0] = np.nan
    line = rust.Pipeline([
        ("fill", rust.SimpleImputer(strategy="median", add_indicator=add_indicator)),
        ("select", rust.VarianceThreshold()),
        ("scale", rust.RobustScaler()),
        ("line", rust.Ridge()),
    ]).fit(train, Y)
    resumed = restore(line)
    assert_array_equal(resumed.predict(query), line.predict(query))
    steps = resumed.named_steps
    assert np.isnan(steps["fill"].statistics_[1])
    kept = [0, 1, 3]
    centers = np.nanmedian(train[:, [0, 2, 4]], axis=0).tolist()
    if add_indicator:
        # Only the first sensor's flag varies. The second is always missing.
        kept.append(4)
        centers.append(0.)
    assert_array_equal(steps["select"].get_support(indices=True), kept)
    assert_array_equal(steps["scale"].center_, centers)


def test_saved_sparse_mask_keeps_an_exact_cutoff_and_implicit_zeros(restore):
    train = csr_matrix([[0., np.nan, 1., 3.], [4., np.nan, 0., 0.]])
    selector = rust.VarianceThreshold(.25).fit(train)
    selector.set_params(threshold=0.)
    resumed = restore(selector)
    assert_array_equal(resumed.variances_, [4., np.nan, .25, 2.25])
    assert_array_equal(resumed.get_support(indices=True), [0, 3])
    held = csr_matrix([[np.nan, 9., 2., 0.], [0., 1., 0., 7.]])
    selected = resumed.transform(held)
    assert selected.format == "csr" and selected.nnz == 2
    assert_array_equal(resumed.inverse_transform(selected).toarray(),
                       [[np.nan, 0., 0., 0.], [0., 0., 0., 7.]])


@pytest.mark.parametrize("factory", [rust.SimpleImputer, rust.KNNImputer, rust.IterativeImputer])
def test_saved_imputer_preserves_the_fitted_mask_and_value_axes(restore, factory):
    train = [[1., np.nan, 2.], [3., np.nan, 6.], [2., np.nan, np.nan]]
    query = np.array([[np.nan, 9., np.nan], [2., np.nan, 4.]])
    model = factory(add_indicator=True).fit(train)
    model.set_params(add_indicator=False, keep_empty_features=True)
    saved = restore(model)
    assert_array_equal(saved.get_feature_names_out(["a", "b", "c"]),
                       ["a", "c", "missingindicator_b", "missingindicator_c"])
    assert_array_equal(saved.transform(query), model.transform(query))
    flags = saved.indicator_.transform(np.isnan(query))
    assert_array_equal(flags, [[False, True], [True, False]], strict=True)
    assert_array_equal(saved.transform(query)[:, -2:], flags)
    saved.fit(train)
    assert saved.indicator_ is None
    assert_array_equal(model.indicator_.features_, [1, 2])


def test_imputers_saved_before_simple_indicators_keep_their_original_schema(restore):
    train = [[1., np.nan, 3.], [2., np.nan, 4.]]
    # Recreate the Python attributes written before indicator mask support.
    simple = rust.SimpleImputer().fit(train)
    del simple.add_indicator, simple.indicator_
    saved = restore(simple)
    assert saved.indicator_ is None
    assert saved.get_params()["add_indicator"] is False
    assert_array_equal(saved.fit_transform(train), [[1., 3.], [2., 4.]])
    for factory in (rust.KNNImputer, rust.IterativeImputer):
        model = factory(add_indicator=True).fit(train)
        del model.indicator_._precomputed
        saved = restore(model)
        assert_array_equal(saved.indicator_.transform(np.isnan(train)), [[True], [True]])
        # An explicit refit switches the exposed indicator back to raw inputs.
        saved.indicator_.fit(train)
        assert_array_equal(restore(saved).indicator_.transform(train), [[True], [True]])


def test_saved_missing_indicator_rejects_a_new_missing_column(restore):
    flags = restore(rust.MissingIndicator().fit([[0., np.nan], [1., 5.]]))
    assert_array_equal(flags.transform([[3., np.nan]]), [[True]])
    with pytest.raises(ValueError):
        flags.transform([[np.nan, 4.]])


def test_saved_labels_keep_adjacent_unsigned_ids_and_empty_vocabularies(restore):
    top = 2**64 - 1
    ids = np.array([top, 2**63, top - 1, top], dtype=np.uint64)
    original = rust.LabelEncoder().fit(ids)
    resumed = restore(original)
    assert resumed._model is not original._model
    assert resumed.classes_.dtype == ids.dtype
    assert_array_equal(resumed.transform(ids), [2, 0, 1, 2])
    assert_array_equal(resumed.inverse_transform([1, 2]), ids[[2, 0]])
    with pytest.raises(ValueError):
        resumed.transform([top - 2])
    empty = restore(rust.LabelEncoder().fit(ids[:0]))
    assert empty.transform([]).size == 0
    with pytest.raises(ValueError):
        empty.inverse_transform([0])


def test_saved_label_indicators_keep_threshold_and_order(restore):
    model = rust.LabelBinarizer(neg_label=-4, pos_label=2).fit(["β", "α"])
    model.set_params(neg_label=0, pos_label=1)
    resumed = restore(model)
    assert_array_equal(resumed.transform(["β", "α", "new"]), [[2], [-4], [-4]])
    assert_array_equal(resumed.inverse_transform([-1., 0.]), ["α", "β"])
    sparse = restore(rust.LabelBinarizer(sparse_output=True).fit(["b", "c", "a"]))
    scores = csr_matrix([[-1., 0., 0.], [0., 0., 1.]])
    assert_array_equal(sparse.inverse_transform(scores), ["b", "c"])


def test_saved_multilabel_vocabulary_keeps_sparse_columns(restore):
    original = rust.MultiLabelBinarizer(sparse_output=True).fit([["c", "a"], [], ["b"]])
    resumed = restore(original)
    with pytest.warns(UserWarning, match="unknown class"):
        result = resumed.transform([["b", "b", "z"], [], ["c", "a"]])
    assert result.format == "csr" and result.shape == (3, 3)
    assert_array_equal(result.indices, [1, 0, 2])
    assert resumed.inverse_transform(result) == [("b",), (), ("a", "c")]


def test_sorted_multilabel_record_from_before_declarations_can_be_refitted():
    native = rust._native
    keys = b"\x82\xa1cInt\x01\xa1cInt\x02"
    model = rust.MultiLabelBinarizer()
    del model.classes  # This constructor field was absent in the original pickle.
    model._model = native._restore_fitted(1, native.MultiLabelBin, keys)
    assert model.get_params()["classes"] is None
    assert model.inverse_transform(model.transform([[2, 1]])) == [(1, 2)]
    assert model.fit([[4, 3]]).classes_.tolist() == [3, 4]


def test_saved_multilabel_axis_uses_the_fitted_positions_not_the_edited_declaration(restore):
    n = 2**63
    axis = [n + 1, b"k\0", n, b"k", False, None]
    model = rust.MultiLabelBinarizer(classes=axis, sparse_output=True).fit(None)
    axis.reverse()
    saved = restore(model.set_params(classes=None))
    assert saved.classes_.tolist() == axis[::-1]
    z = saved.transform([[n, n + 1, 0, n], [], ["unknown"], [None, b"k", b"k\0"]])
    assert_array_equal(z.indptr, [0, 3, 3, 3, 6])
    assert_array_equal(z.indices, [0, 2, 4, 1, 3, 5])
    rows = saved.inverse_transform(z)
    assert rows == [(n + 1, n, False), (), (), (b"k\0", b"k", None)]
    assert rows[0][2] is False
    empty = restore(rust.MultiLabelBinarizer(sparse_output=True).fit([[], []]))
    assert empty.inverse_transform(empty.transform([[7], [], [8]])) == [(), (), ()]


def test_saved_label_columns_keep_integer_ids_next_to_floats(restore):
    low, high = float(2**53), 2**53 + 1
    labels = [high, low, -1]
    for estimator in (rust.LabelEncoder, rust.LabelBinarizer):
        saved = restore(estimator().fit(iter(labels)))
        assert saved.classes_.tolist() == [-1, low, high]
        assert saved.inverse_transform(saved.transform(labels)).tolist() == labels
    multi = restore(rust.MultiLabelBinarizer().fit([[high, low], [-1]]))
    assert multi.classes_.tolist() == [-1, low, high]
    assert multi.inverse_transform(multi.transform([[high], [low]])) == [(high,), (low,)]


def test_saved_object_categories_keep_raw_bytes_and_booleans(restore):
    rows = np.array([[True, b"\x00x"], [False, b"\xff"]], dtype=object)
    for estimator in (rust.OrdinalEncoder, rust.OneHotEncoder):
        model = restore(estimator().fit(rows))
        result = model.inverse_transform(model.transform(rows[::-1]))
        assert_array_equal(result, rows[::-1])
        assert result[0, 0] is False and result[1, 0] is True
        assert model.categories_[1].tolist() == [b"\x00x", b"\xff"]


@pytest.mark.parametrize("drop", [None, "if_binary", "first"])
def test_saved_one_hot_knows_what_an_empty_block_means(restore, drop):
    train = [["red", "x", 5], ["blue", "y", 5], ["blue", "z", 5]]
    model = rust.OneHotEncoder(drop=drop, handle_unknown="ignore").fit(train)
    query = [["red", "x", 5], ["green", "new", 7]]
    model.set_params(drop=None, handle_unknown="error")
    resumed = restore(model)
    matrix = resumed.transform(query)
    assert matrix.format == "csr" and matrix.shape == (2, {None: 6, "if_binary": 5, "first": 3}[drop])
    assert_array_equal(matrix.toarray(), model.transform(query).toarray())
    unknown = ["blue" if drop else None, "x" if drop == "first" else None,
               5 if drop == "first" else None]
    assert resumed.inverse_transform(matrix).tolist() == [query[0], unknown]
    assert_array_equal(restore(resumed).set_params(sparse_output=False).transform(query), matrix.toarray())


def test_saved_ordinal_missing_is_local_even_on_all_missing_columns(restore):
    train = np.array([[np.nan, 2., 9.], [np.nan, 1., np.nan]])
    model = rust.OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(train)
    resumed = restore(model)
    q = np.array([[np.nan, np.nan, np.nan], [4., 2., 9.]])
    codes = resumed.transform(q)
    assert_array_equal(codes, [[np.nan, -1., np.nan], [-1., 1., 0.]])
    decoded = resumed.inverse_transform(codes)
    assert np.isnan(decoded[0, 0]) and decoded[0, 1] is None and np.isnan(decoded[0, 2])
    assert decoded[1].tolist() == [None, 2., 9.]
    with pytest.raises(ValueError):
        restore(rust.OrdinalEncoder().fit(train)).transform(q)


def test_saved_object_vocabulary_separates_none_nan_and_large_ids(restore):
    rows = [[None, 2**53 + 1], ["café", float(2**53)], [np.nan, 2**63]]
    model = rust.OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                encoded_missing_value=-2).fit(rows)
    resumed = restore(model)
    codes = resumed.transform(rows + [["new", 2**63 + 1]])
    assert_array_equal(codes, [[1, 1], [0, 0], [-2, 2], [-1, -1]])
    decoded = resumed.inverse_transform(codes).tolist()
    assert decoded[:2] == rows[:2] and np.isnan(decoded[2][0])
    assert decoded[2][1] == 2**63 and decoded[3] == [None, None]


def test_saved_ordinal_uses_the_fitted_lookup_table_not_the_public_copy(restore):
    train = np.array([[2.**63, 0., np.nan], [np.nan, 1., np.nan]])
    model = rust.OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(train)
    model.set_params(unknown_value=8, encoded_missing_value=9)
    model.categories_[0][0] = 3.
    saved = restore(model)
    query = [[2**63 + 1, np.nan, np.nan], [2**63, 1, 0], [np.nan, 0, None]]
    codes = saved.transform(query)
    assert_array_equal(codes, [[-1, -1, np.nan], [0, 1, -1], [np.nan, 0, -1]])
    decoded = saved.inverse_transform(codes)
    assert decoded[0, 0] is None and np.isnan(decoded[0, 2])
    assert decoded[1, 0] == 2**63 and np.isnan(decoded[2, 0])
    assert saved.categories_[0][0] == 3.


@pytest.mark.parametrize("dtype", [np.int32, np.float32, "U1", "S1"])
def test_ordinal_inverse_keeps_the_fitted_unknown_policy(restore, dtype):
    x = np.asarray([[1], [2]], dtype=dtype)
    model = rust.OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(x)
    query = np.asarray([[1], [3]], dtype=dtype)
    codes = model.transform(query)
    model.set_params(handle_unknown="error", unknown_value=None)
    resumed = restore(model)
    assert resumed.inverse_transform(codes).tolist() == [x[0].tolist(), [None]]
    resumed.fit(x).set_params(handle_unknown="use_encoded_value", unknown_value=-1)
    assert_array_equal(resumed.inverse_transform([[0], [1]]), x, strict=True)
    with pytest.raises(ValueError, match="unknown"):
        resumed.transform(query)


@pytest.mark.parametrize("sparse", [True, False])
def test_saved_encoder_is_shared_in_the_pipeline_but_isolated_from_refit(restore, sparse):
    train = [["é", 2**64 - 1, None], ["a", 2**64 - 2, None], ["é", 0, np.nan]]
    encoder = rust.OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=sparse)
    encoder.fit(train)
    pipeline = rust.Pipeline([
        ("encode", rust.FrozenEstimator(encoder)),
        ("select", rust.VarianceThreshold()),
        ("scale", rust.MaxAbsScaler()),
        ("line", rust.Ridge()),
    ]).fit(train, [1., -1., 2.])
    query = [["unknown", 0, None], ["é", 2**64 - 2, np.nan]]
    expected = pipeline.predict(query)
    native, saved, resumed = restore((encoder._model, encoder, pipeline))
    assert resumed.named_steps["encode"].estimator is saved and saved is not encoder
    assert native is saved._model and native is not encoder._model
    encoder.fit([["other"]])
    assert saved.categories_[1].tolist() == [0, 2**64 - 2, 2**64 - 1]
    actual = saved.transform(query)
    assert_array_equal(actual.toarray() if sparse else actual, [[0, 1, 0, 0, 0], [1, 0, 1, 0, 1]])
    assert_array_equal(resumed.predict(query), expected)


def test_native_vocabulary_rejects_noncanonical_keys_and_invalid_codes():
    # CBOR array of tagged keys. Equal numbers with different tags would
    # make the inverse of a successful lookup ambiguous.
    native = rust._native
    one = b"\xa1cInt\x01"
    float_one = b"\xa1eFloat\xf9\x3c\x00"
    good = b"\x81" + one
    assert native._restore_fitted(1, native.LabelEnc, good).classes() == [1]
    for bad in [b"\x82" + one + float_one, b"\x81\xa1eUpper\x01", b"\x81\xa1eFloat\xf9\x7e\x00"]:
        with pytest.raises(ValueError):
            native._restore_fitted(1, native.LabelEnc, bad)

    # Numeric ordinal column [1.0, NaN], no unknown code, missing=-2.
    prefix = b"\xa1gNumeric\x83\x81\x82"
    first, nan = b"\xf9\x3c\x00", b"\xf9\x7e\x00"
    codes = b"\xf6\xf9\xc0\x00"
    record = prefix + first + nan + codes
    assert native._restore_fitted(1, native.OrdinalEnc, record).has_missing()
    for bad in [prefix + nan + first + codes, prefix + first + first + codes,
                prefix + b"\xf9\x7c\x00" + nan + codes, record[:-2] + b"\x00\x00",
                record[:-4] + b"\xf9\x00\x00" + codes[1:]]:
        with pytest.raises(ValueError):
            native._restore_fitted(1, native.OrdinalEnc, bad)


@pytest.mark.parametrize("keep", [False, True])
def test_saved_neighbors_keep_donors_and_fallback_means(restore, keep):
    train = [[1., 2., np.nan], [1., 4., np.nan], [2., 12., np.nan]]
    model = rust.KNNImputer(weights="distance", add_indicator=True, keep_empty_features=keep)
    model.fit(train).set_params(weights="uniform", n_neighbors=1)
    resumed = restore(model)
    query = [[1., np.nan, 7.], [np.nan, np.nan, np.nan]]
    assert_array_equal(resumed.indicator_.features_, [2])
    assert_array_equal(resumed.transform(query), model.transform(query))
    assert_array_equal(resumed.transform(query)[:, 1], [3., 6.])


@pytest.mark.parametrize("keep", [False, True])
def test_saved_chain_replays_predictors_in_order_on_the_retained_axis(restore, keep):
    train = X.copy()
    train[:, 0], train[::4, 1], train[::3, 3] = np.nan, np.nan, np.nan
    q = QUERY.copy()
    q[:, 1], q[::2, 3] = np.nan, np.nan
    model = rust.IterativeImputer(max_iter=3, tol=0., random_state=31, imputation_order="random",
                                 n_nearest_features=2, skip_complete=True, add_indicator=True,
                                 min_value=-.05, max_value=.1, keep_empty_features=keep).fit(train)
    resumed = restore(model)
    assert_array_equal(resumed.transform(q), model.transform(q))
    assert resumed.n_iter_ == 3 and len(resumed.imputation_sequence_) == 6
    for a, b in zip(resumed.imputation_sequence_, model.imputation_sequence_, strict=True):
        assert a.feat_idx == b.feat_idx
        assert_array_equal(a.neighbor_feat_idx, b.neighbor_feat_idx)
        assert_array_equal(a.estimator.coef_, b.estimator.coef_)


def test_gaussian_keeps_the_declared_but_unseen_class(restore):
    classes = np.array(["cyan", "amber", "blue"])
    labels = classes[np.arange(len(Y)) % 3]
    first = labels != "blue"
    original = rust.GaussianNB().partial_fit(X[first], labels[first], classes=classes)
    restored = restore(original)
    before = original.predict_proba(QUERY)
    assert_array_equal(restored.predict_proba(QUERY), before)
    assert_array_equal(restored.classes_, ["amber", "blue", "cyan"])
    restored.partial_fit(X[~first], labels[~first])
    assert_array_equal(original.predict_proba(QUERY), before)
    original.partial_fit(X[~first], labels[~first])
    assert_array_equal(restored.predict_proba(QUERY), original.predict_proba(QUERY))


@pytest.mark.parametrize("estimator, change", [
    (rust.MultinomialNB, dict(fit_prior=False)),
    (rust.BernoulliNB, dict(binarize=2., fit_prior=False)),
    (rust.ComplementNB, dict(norm=True)),
])
def test_discrete_restart_rebuilds_scores_and_counts_only_new_rows(restore, estimator, change):
    first = csr_matrix([[1., 0., .25], [0., 4., 0.], [0., 0., 0.]])
    labels = ["wet", "dry", "wet"]
    model = estimator().partial_fit(first, labels, classes=["wet", "dry", "snow"])
    q = csr_matrix([[0., 0., 0.], [3., 1., 0.], [0., 0., .5]])
    assert_array_equal(model.classes_, ["dry", "snow", "wet"])
    assert np.isneginf(model.class_log_prior_[1])
    before = model.predict_log_proba(q)
    # New settings must not re-interpret the old rows on load.
    model.set_params(alpha=.5, **change)
    resumed = restore(model)
    assert_array_equal(resumed.predict_log_proba(q), before)
    assert_array_equal(resumed.feature_log_prob_, model.feature_log_prob_)
    assert_array_equal(resumed.class_log_prior_, model.class_log_prior_)
    assert_array_equal(resumed.feature_count_, model.feature_count_)
    batch = [[1., 0., 2.], [0., 4., 0.], [0., .5, 1.]]
    y = ["wet", "dry", "snow"]
    resumed.partial_fit(batch, y)
    assert_array_equal(model.predict_log_proba(q), before)
    assert_array_equal(model.class_count_, [1., 0., 2.])
    model.partial_fit(batch, y)
    reloaded = restore(resumed)
    assert_array_equal(reloaded.class_count_, [2., 1., 3.])
    assert_array_equal(reloaded.feature_count_, model.feature_count_)
    assert_array_equal(reloaded.feature_log_prob_, model.feature_log_prob_)
    assert_array_equal(reloaded.predict_proba(q), model.predict_proba(q))
    assert_array_equal(reloaded.predict(q.toarray()), model.predict(q))
    if estimator is rust.BernoulliNB:
        assert_array_equal(reloaded.feature_count_[2], [1., 0., 1.])


def test_category_restart_keeps_old_codes_and_implicit_gaps(restore):
    big = 1_000_000_000
    model = rust.CategoricalNB(min_categories=[0, 10]).partial_fit(
        [[big, 1], [2, 3]], [41, 7], classes=[41, 7, 12])
    model.set_params(min_categories=4, alpha=.25).partial_fit([[0, 1], [1, 1]], [7, 7])
    assert_array_equal(model.n_categories_, [4, 4])
    q = [[big, 1], [big - 1, 9], [0, 1]]
    before = model.predict_proba(q)
    resumed = restore(model)
    assert_array_equal(resumed.n_categories_, [4, 4])
    assert_array_equal(resumed.predict_proba(q), before)
    with pytest.raises(ValueError):
        resumed.predict([[big + 1, 1]])
    resumed.partial_fit([[big + 1, 0]], [12])
    assert_array_equal(model.predict_proba(q), before)
    assert_array_equal(resumed.class_count_, [3., 1., 1.])
    assert_array_equal(resumed.n_categories_, [big + 2, 4])
    model.partial_fit([[big + 1, 0]], [12])
    assert_array_equal(restore(resumed).predict_log_proba(q), model.predict_log_proba(q))


@pytest.mark.parametrize("estimator, targets", [
    (rust.LinearRegression, Y),
    (rust.LinearRegression, Y[:, None]),
    (rust.Ridge, np.c_[Y, -Y]),
    (rust.Lasso, Y),
    (rust.ElasticNet, Y),
])
def test_sparse_linear_predictions_keep_response_shape(restore, estimator, targets):
    model = estimator().fit(csr_matrix(X), targets)
    restored = restore(model)
    assert_array_equal(restored.coef_, model.coef_)
    assert_array_equal(restored.predict(QUERY), model.predict(QUERY))
    sparse = csr_matrix(QUERY)
    assert_array_equal(restored.predict(sparse), model.predict(sparse))


@pytest.mark.parametrize("estimator", [rust.LogisticRegression, rust.RidgeClassifier])
@pytest.mark.parametrize("cuts", [[0.], [-.5, .5]])
def test_decision_columns_keep_their_class_order(restore, estimator, cuts):
    labels = np.array(["red", "blue", "green"])[np.digitize(Y, cuts)]
    model = estimator().fit(X, labels)
    restored = restore(model)
    assert_array_equal(restored.classes_, model.classes_)
    assert_array_equal(restored.decision_function(QUERY), model.decision_function(QUERY))
    assert_array_equal(restored.predict(csr_matrix(QUERY)), model.predict(csr_matrix(QUERY)))
    if hasattr(model, "predict_proba"):
        assert_array_equal(restored.predict_proba(QUERY), model.predict_proba(QUERY))


def test_grid_with_frozen_preprocessing_keeps_the_trained_winner(restore):
    scaler = rust.StandardScaler().fit(X + 1.)
    pipeline = rust.Pipeline([("scale", rust.FrozenEstimator(scaler)), ("line", rust.Ridge())])
    model = rust.GridSearchCV(pipeline, {"line__alpha": [.1, 1.]}, cv=3).fit(X, Y)
    restored = restore(model)
    assert_array_equal(restored.predict(QUERY), model.predict(QUERY))
    assert_array_equal(restored.cv_results_["split1_test_score"], model.cv_results_["split1_test_score"])
    assert restored.best_params_ == model.best_params_
    frozen = restored.best_estimator_.named_steps["scale"]
    assert frozen.estimator is restored.estimator.named_steps["scale"].estimator
    assert frozen.estimator is not scaler
    assert_array_equal(frozen.transform(QUERY), scaler.transform(QUERY))


@pytest.mark.parametrize("refit", [True, False])
def test_logistic_cv_preserves_evaluated_or_refitted_predictions(refit):
    model = rust.LogisticRegressionCV(alphas=[.1, 1.], cv=3, scoring="neg_log_loss", refit=refit)
    model.fit(X, Y > 0.)
    restored = pickle.loads(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
    assert_array_equal(restored.predict_proba(QUERY), model.predict_proba(QUERY))
    assert_array_equal(restored.scores_, model.scores_)
    assert restored.score(X, Y > 0.) == model.score(X, Y > 0.)


def test_malformed_native_state_cannot_replace_a_fitted_model():
    model = rust.Ridge().fit(X, Y)
    before = model.predict(QUERY)
    rebuild, (version, cls, data) = model._stats.__reduce__()
    with pytest.raises(ValueError, match="version"):
        rebuild(version + 1, cls, data)
    for invalid in [b"", data[:-1], data + b"trailing"]:
        with pytest.raises(ValueError):
            rebuild(version, cls, invalid)
    for invalid in [type(model._model), str]:
        with pytest.raises(ValueError):
            rebuild(version, invalid, data)
    assert_array_equal(model.predict(QUERY), before)


def test_v1_record_keeps_all_three_float_widths_and_signed_zero():
    # A version-1 CBOR record, independent of the installed writer.
    # Each coefficient needs a different number of mantissa bits.
    record = (b"\xa2dcoef\xa3av\x01cdim\x81\x03ddata\x83"
              b"\xf9\x3e\x00\xfa\x3f\x80\x00\x02\xfb\x3f\xf0\x00\x00\x00\x00\x00\x01"
              b"iintercept\xf9\x80\x00")
    native = rust._native
    line = native._restore_fitted(1, native.Linear, record)
    coef, intercept = line.parameters()
    assert_array_equal(coef, [1.5, 1. + 2.**-22, 1. + 2.**-52])
    assert intercept == 0. and np.signbit(intercept)
    assert line.__reduce__()[1][2] == record
    for end in range(len(record)):
        with pytest.raises(ValueError):
            native._restore_fitted(1, native.Linear, record[:end])
    with pytest.raises(ValueError):
        native._restore_fitted(1, native.Linear, record[:-2] + b"\x7c\x00")  # infinity


def test_process_workers_can_send_fitted_models_back_to_the_caller():
    def train(alpha):
        return os.getpid(), rust.Ridge(alpha=alpha).fit(X[:49], Y[:49])

    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        fitted = joblib.Parallel(n_jobs=2)(joblib.delayed(train)(a) for a in [.1, 10.])
    for (worker, model), alpha in zip(fitted, [.1, 10.]):
        assert worker != os.getpid()
        control = rust.Ridge(alpha=alpha).fit(X[:49], Y[:49])
        assert_array_equal(model.predict(QUERY), control.predict(QUERY))
        model.partial_fit(X[49:], Y[49:])
        control.partial_fit(X[49:], Y[49:])
        assert_array_equal(model.predict(QUERY), control.predict(QUERY))


@pytest.mark.parametrize("estimator, params, targets", [
    (rust.SGDRegressor, dict(average=3, penalty="elasticnet"), Y),
    (rust.SGDClassifier, dict(average=3, loss="log_loss"), np.where(Y > 0., "hot", "cold")),
    (rust.SGDClassifier, dict(average=120, loss="log_loss"), np.digitize(Y, [-.5, .5])),
    (rust.Perceptron, {}, np.digitize(Y, [-.5, .5])),
    (rust.SGDOneClassSVM, dict(average=3, fit_intercept=False), None),
    (rust.SGDOneClassSVM, dict(average=120, nu=.3), None),
])
def test_stochastic_restart_keeps_the_hidden_iterate_and_shuffle_stream(restore, estimator, params, targets):
    line = estimator(**params, max_iter=3, tol=None, random_state=np.random.RandomState(17))
    line.fit(X[:31], None if targets is None else targets[:31])
    for a, b, average in [(31, 43, False), (43, 56, 4), (56, 65, 170), (65, 73, 2)]:
        resumed = restore(line)
        assert resumed.t_ == line.t_
        assert resumed.random_state is not line.random_state
        before = line.coef_.copy()
        assert_array_equal(resumed.predict(QUERY), line.predict(QUERY))
        for model in (resumed, line):
            if estimator is not rust.Perceptron:
                model.set_params(average=average, fit_intercept=a != 31)
            batch = csr_matrix(X[a:b]) if a in (31, 56) else X[a:b]
            model.partial_fit(batch, None if targets is None else targets[a:b],
                              sample_weight=np.linspace(.1, 1.5, b - a))
            if model is resumed:
                assert_array_equal(line.coef_, before)
        assert line.t_ == resumed.t_ == 3 * 31 + b - 31 + 1
        assert_array_equal(resumed.coef_, line.coef_)
        assert_array_equal(resumed.predict(QUERY), line.predict(QUERY))
        for method in ["decision_function", "predict_proba", "score_samples"]:
            if hasattr(line, method):
                assert_array_equal(getattr(resumed, method)(QUERY), getattr(line, method)(QUERY))
        assert resumed.random_state.randint(100000) == line.random_state.randint(100000)


def test_mini_batch_keeps_the_next_random_center_reassignment(restore):
    model = rust.MiniBatchKMeans(3, init=[[0.], [10.], [500.]], batch_size=6,
                                 random_state=42, reassignment_ratio=.9)
    model.partial_fit([[0.], [1.], [2.], [3.], [4.], [10.]])
    resumed = restore(model)
    for i in range(13):
        batch = csr_matrix([[0.], [0.], [1.], [float(i)]])
        old = model.transform(batch)
        resumed.partial_fit(batch)
        assert_array_equal(model.transform(batch), old)
        model.partial_fit(batch)
        assert_array_equal(resumed.cluster_centers_, model.cluster_centers_)
        assert_array_equal(resumed.labels_, model.labels_)
        assert_array_equal(resumed._counts, model._counts)
        assert resumed.n_steps_ == model.n_steps_


@pytest.mark.parametrize("estimator", [rust.KMeans, rust.BisectingKMeans])
@pytest.mark.parametrize("k", [1, 3])
def test_centroids_keep_the_parent_route_as_well_as_leaf_distances(restore, estimator, k):
    x = csr_matrix([[0.], [0.], [4.], [4.], [20.], [20.]])
    model = estimator(k, n_init=4, random_state=0).fit(x)
    resumed = restore(model)
    query = [[11.5]]
    assert_array_equal(resumed.cluster_centers_, model.cluster_centers_)
    assert_array_equal(resumed.predict(query), model.predict(query))
    assert_array_equal(resumed.transform(query), model.transform(query))
    assert resumed.score(query) == model.score(query)
    if estimator is rust.BisectingKMeans and k == 3:
        assert resumed.predict(query)[0] == model.labels_[4]
        assert resumed.transform(query).argmin() == model.labels_[2]
