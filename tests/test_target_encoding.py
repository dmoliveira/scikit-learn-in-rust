"""Compare cross-fitting, category statistics and new-row inference."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.preprocessing import TargetEncoder as Reference

from sklearn_rust import TargetEncoder


@pytest.mark.parametrize("start,dtype", [
    (7, np.int32), (-(2**63), np.int64), (2**53, np.uint64), (2**63, np.uint64),
])
@pytest.mark.parametrize("explicit", [False, True])
def test_integer_keys_survive_cross_fitting_and_unseen_neighbors(start, dtype, explicit):
    keys = [start, start + 1]
    x = np.array(keys * 2, dtype=dtype)[:, None]
    q = np.array([start + 1, start + 2, start], dtype=dtype)[:, None]
    y = np.array([0., 10., 2., 8.])
    opts = dict(target_type="continuous", smooth=0., cv=KFold(2))
    if explicit:
        opts["categories"] = [np.array(keys + [start + 3], dtype=dtype)]
    ref = Reference(**opts)
    oof = ref.fit_transform(x, y)
    assert_array_equal(oof[:, 0], [2., 8., 0., 10.])
    assert_array_equal(ref.transform(q)[:, 0], [9., 5., 1.])
    for train, query in [(x, q.tolist()), (x.tolist(), q)]:
        model = TargetEncoder(**opts)
        assert_array_equal(model.fit_transform(train, y), oof)
        # Compare Python integers: a float-promoted array comparison can hide the bug.
        assert model.categories_[0].tolist() == ref.categories_[0].tolist()
        assert_array_equal(model.encodings_[0], ref.encodings_[0])
        assert_array_equal(model.transform(query), ref.transform(q))
        assert_array_equal(model.fit(train, y).transform(x)[:, 0], [1., 9., 1., 9.])


@pytest.mark.parametrize("start", [2**53, 2**63, 2**64 - 3])
@pytest.mark.parametrize("kind", ["binary", "auto", "multiclass"])
def test_discrete_target_ids_are_encoded_before_float_conversion(start, kind):
    count = 3 if kind == "multiclass" else 2
    x = np.tile(np.arange(count), 2)[:, None]
    y = np.array(list(range(start, start + count)) * 2, dtype=np.uint64)
    opts = dict(target_type=kind, cv=KFold(2), smooth=0.)
    ref = Reference(**opts)
    expected = ref.fit_transform(x, y)
    assert_array_equal(expected, np.eye(count)[x[:, 0]] if count == 3 else x)
    for labels in [y, y.tolist()]:
        model = TargetEncoder(**opts)
        assert_array_equal(model.fit_transform(x, labels), expected)
        assert_array_equal(model.classes_, np.unique(labels), strict=True)
        assert model.classes_.tolist() == ref.classes_.tolist()
        assert_array_equal(model.transform(x), expected)
        assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())


def test_exact_boundary_is_not_the_next_integer_and_continuous_targets_stay_numeric():
    key = 2**53
    x = np.array([[key], [7], [key], [7]], dtype=np.int64)
    y = np.array([key, key + 8, key, key + 8], dtype=np.int64)
    model = TargetEncoder(target_type="continuous", smooth=0., cv=KFold(2))
    assert_array_equal(model.fit_transform(x, y)[:, 0], y)
    assert_array_equal(model.transform([[key], [key + 1]])[:, 0], [key, key + 4])
    with pytest.raises(ValueError, match="sorted"):
        TargetEncoder(categories=[[key + 1, key]]).fit(x, y)


@pytest.mark.parametrize("key", [-(2**63), -(2**53), 2**53, 2**63])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_key_does_not_match_an_unseen_neighboring_integer(key, dtype):
    x = np.array([key, np.nan, key, np.nan], dtype=dtype)[:, None]
    y = [0., 10., 2., 8.]
    model = TargetEncoder(target_type="continuous", cv=KFold(2), smooth=0.)
    assert_array_equal(model.fit_transform(x, y)[:, 0], [2., 8., 0., 10.])
    assert_array_equal(model.categories_[0], [key, np.nan])
    model.categories_[0][:] = 0
    for query in ([[key], [key+1]], np.array([[key], [key+1]], dtype=np.int64 if key < 0 else np.uint64)):
        assert_array_equal(model.transform(query)[:, 0], [1., 5.])
    assert_array_equal(model.transform([[np.nan], [float(key)]])[:, 0], [9., 1.])


@pytest.mark.parametrize("dtype,bits", [(np.float16, 11), (np.float32, 24), (np.float64, 53)])
@pytest.mark.parametrize("known", [False, True])
def test_declared_target_key_uses_the_correct_training_prior(dtype, bits, known):
    key = 2**bits
    x = np.array([[key], [1], [key], [1]], dtype=dtype)
    y = [0., 20., 4., 8.]
    levels = [1, key, key+1] if known else [1, key+1]
    model = TargetEncoder(target_type="continuous", cv=KFold(2), smooth=0., categories=[levels])
    z = model.fit_transform(x, y)
    assert_array_equal(z[:, 0], [4., 8., 0., 20.] if known else [6., 8., 10., 20.])
    assert model.categories_[0].tolist() == levels
    assert_array_equal(model.transform([[key], [key+1], [1]])[:, 0], [2. if known else 8., 8., 14.])
    with pytest.raises(ValueError, match="sorted"):
        model.set_params(categories=[[key+1, float(key)]]).fit(x, y)
    assert_array_equal(model.transform([[key+1], [1]])[:, 0], [8., 14.])


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_target_float_declarations_follow_training_precision(dtype):
    x = np.array([[.1], [.2]] * 2, dtype=dtype)
    options = dict(target_type="continuous", cv=KFold(2), smooth=0., categories=[[.1, .2, .3]])
    model, ref = TargetEncoder(**options), Reference(**options)
    y = [0., 10., 2., 8.]
    assert_array_equal(model.fit_transform(x, y), ref.fit_transform(x, y))
    assert_array_equal(model.categories_[0], ref.categories_[0])
    assert_array_equal(model.transform(x)[:, 0], [1., 9., 1., 9.])


def test_mixed_signed_declaration_cannot_round_an_absent_unsigned_key():
    key = 2**63
    x = np.array([[-1], [2], [-1], [2]], dtype=np.int32)
    levels = [-1, 2, key, np.uint64(key+1)]
    model = TargetEncoder(categories=[levels], target_type="continuous", cv=KFold(2), smooth=0.)
    assert_array_equal(model.fit_transform(x, [0., 10., 2., 8.])[:, 0], [2., 8., 0., 10.])
    assert model.categories_[0].tolist() == [-1, 2, key, key+1]
    assert_array_equal(model.transform([[-1], [key], [key+1], [2]])[:, 0], [1., 5., 5., 9.])


@pytest.mark.parametrize("storage", [np.float32, np.float64, object])
def test_query_misses_do_not_turn_into_numeric_or_missing_keys(storage):
    from decimal import Decimal
    from fractions import Fraction

    x = np.array([[0.], [1.], [np.nan]] * 2, dtype=storage)
    model = TargetEncoder(target_type="continuous", smooth=0.).fit(x, [0., 3., 12.] * 2)
    model.categories_[0][:] = 17
    misses = [None, "nan", "1", b"0", "new", 1 << 16384, -(1 << 16384),
              Decimal("1.000000000000000001"), Fraction(2**54 + 1, 2**54)]
    rows = [[v] for v in [*misses, np.nan, 1, np.bool_(False), Decimal("1.0"), Fraction(0)]]
    assert_array_equal(model.transform(rows)[:, 0], [5.] * len(misses) + [12., 3., 0., 3., 0.])


def test_python_integer_labels_crossing_the_signed_limit():
    labels = [1, 2**63, 2**63 + 1]
    x = np.tile(np.arange(3), 2)[:, None]
    model = TargetEncoder(smooth=0., cv=KFold(2))
    assert_array_equal(model.fit_transform(x, labels * 2), np.eye(3)[x[:, 0]])
    assert model.classes_.tolist() == labels


@pytest.mark.parametrize("kind", ["continuous", "auto", "binary", "multiclass"])
@pytest.mark.parametrize("global_stream", [True, False])
def test_cross_fit_draws_only_the_shuffles_from_the_shared_stream(kind, global_stream):
    rows = np.arange(23)
    x = np.column_stack([rows % 4, rows])
    y = {"continuous": rows ** 2, "auto": rows + .25, "binary": rows % 3 == 0,
         "multiclass": np.array(["z", "a", "m"])[rows % 3]}[kind]
    saved = np.random.get_state()
    try:
        stream = np.random if global_stream else np.random.RandomState()
        stream.seed(73)
        control = np.random.RandomState(73)
        opts = dict(target_type=kind, cv=5)
        if not global_stream:
            opts["random_state"] = stream
        model = TargetEncoder(**opts)
        reference = Reference(**dict(opts, random_state=control))
        for _ in range(2):
            model.fit(x, y)
            assert_allclose(model.fit_transform(x, y), reference.fit_transform(x, y), atol=1e-12)
            assert_allclose(model.transform(x), reference.transform(x), atol=1e-12)
        assert_array_equal(stream.randint(2**32, size=16), control.randint(2**32, size=16))
    finally:
        np.random.set_state(saved)


def test_splitter_owns_its_draws_and_unshuffled_folds_need_none():
    x = np.arange(22)[:, None] % 4
    y = np.arange(22) + .25
    stream, control = np.random.RandomState(7), np.random.RandomState(7)
    cv = KFold(4, shuffle=True, random_state=stream)
    model = TargetEncoder(cv=cv, random_state=stream)
    expected = Reference(cv=KFold(4, shuffle=True, random_state=control))
    assert_allclose(model.fit_transform(x, y), expected.fit_transform(x, y))
    assert_array_equal(stream.randint(2**32, size=8), control.randint(2**32, size=8))
    saved = np.random.get_state()
    try:
        model.set_params(cv=5, shuffle=False, random_state=None).fit_transform(x, y)
        assert np.random.get_state()[2] == saved[2]
        assert_array_equal(np.random.get_state()[1], saved[1])
    finally:
        np.random.set_state(saved)


@pytest.mark.parametrize("shuffle", [False, True])
def test_fractional_binary_responses_split_before_class_coding(shuffle):
    rows = np.arange(22)
    x = (rows % 4)[:, None]
    y = (rows % 3 != 0) + .125
    opts = dict(target_type="binary", smooth=0., shuffle=shuffle, random_state=73 if shuffle else None)
    assert_allclose(TargetEncoder(**opts).fit_transform(x, y), Reference(**opts).fit_transform(x, y))


@pytest.mark.parametrize("keys,dtype,plain", [
    ((0, 1), int, False), ((0, 1), object, True), ((False, True), object, True),
    ((2**63, 2**63 + 1), np.uint64, False), ((2**63, 2**63 + 1), object, True),
    ((.125, .25), object, True), ((0., 1.e32), float, True), (("a", "z"), object, False),
])
def test_binary_class_codes_do_not_choose_the_splitter(keys, dtype, plain):
    x = np.zeros((4, 1))
    y = np.repeat(np.asarray(keys, dtype=dtype), 2)
    opts = dict(target_type="binary", shuffle=False, smooth=0., cv=2)
    model = TargetEncoder(**opts)
    held = model.fit_transform(x, y)
    assert_array_equal(held[:, 0], [1., 1., 0., 0.] if plain else [.5] * 4)
    assert_array_equal(model.classes_, y[::2], strict=True)
    assert_array_equal(held, Reference(**opts).fit_transform(x, y))
    model.set_params(cv=3)
    if plain:
        assert_allclose(model.fit_transform(x, y)[:, 0], [1., 1., 1/3, 1/3])
    else:
        with pytest.raises(ValueError):
            model.fit_transform(x, y)
    assert_array_equal(model.transform(x)[:, 0], [.5] * 4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("high", [1.e32, -1.e32])
def test_auto_float_targets_check_the_integer_round_trip_before_learning(dtype, high):
    # Both values have zero fractional part but these are regression
    # targets. Using class IDs instead would also force stratification.
    x = np.zeros((8, 1))
    y = np.repeat(np.array([0., high], dtype=dtype), 4)
    opts = dict(cv=2, shuffle=False, smooth=0.)
    model = TargetEncoder(**opts).fit(x, y)
    assert model.target_type_ == "continuous" and model.classes_ is None
    assert_allclose(model.transform(x), float(y[-1]) / 2)
    with np.errstate(invalid="ignore"):
        expected = Reference(**opts).fit_transform(x, y)
    with np.errstate(invalid="raise"):
        held = model.fit_transform(x, y)
    assert_array_equal(held, expected)
    assert_array_equal(held[:, 0], y[::-1])


def test_invalid_automatic_plan_does_not_spend_a_draw_or_replace_the_map():
    stream = np.random.RandomState(83)
    x = np.arange(12)[:, None] % 4
    y = np.arange(12) + .25
    model = TargetEncoder(cv=3, random_state=stream).fit(x, y)
    expected = model.transform(x)
    for params, target in [
        (dict(shuffle=False), y), (dict(shuffle="x"), y), (dict(cv=13), y), (dict(smooth=-1), y),
        (dict(categories=[[0, 0]]), y), (dict(target_type="binary"), y),
        ({}, np.arange(12)), ({}, y[:-1]), ({}, y * np.inf),
    ]:
        with pytest.raises(ValueError):
            clone(model).set_params(random_state=stream, **params).fit_transform(x, target)
    with pytest.raises(ValueError):
        model.fit_transform(x, np.arange(12))
    assert_array_equal(model.transform(x), expected)
    assert_array_equal(stream.randint(2**32, size=8), np.random.RandomState(83).randint(2**32, size=8))


@pytest.mark.parametrize("kind", ["binary", "continuous"])
def test_shuffle_callback_cannot_replace_training_data(kind):
    class Overwrite(np.random.RandomState):
        def shuffle(self, order):
            x.fill(-1)
            y.fill(0.)
            return super().shuffle(order)

        def permutation(self, n):
            x.fill(-1)
            y.fill(0.)
            return super().permutation(n)

    rows = np.arange(22)
    x = (rows[:, None] % 4).astype(float)
    y = (rows % 3 == 0).astype(float) if kind == "binary" else rows + .25
    query = x.copy()
    expected = TargetEncoder(target_type=kind, random_state=2)
    held = expected.fit_transform(x, y)
    model = TargetEncoder(target_type=kind, random_state=Overwrite(2))
    assert_array_equal(model.fit_transform(x, y), held)
    assert_array_equal(model.transform(query), expected.transform(query))
    assert (x == -1).all() and (y == 0).all()


@pytest.mark.parametrize("kind", ["continuous", "binary", "multiclass"])
@pytest.mark.parametrize("smooth", ["auto", 0., 5.2])
@pytest.mark.parametrize("shuffle", [True, False])
def test_training_and_inference(kind, smooth, shuffle):
    rng = np.random.default_rng(75)
    x = rng.integers(0, 18, size=(133, 3)).astype(float)
    x[::7, 0] = np.nan
    x[:, 1] %= 3
    x[:, 2] = np.arange(len(x))
    if kind == "continuous":
        y = rng.normal(4, 1.1, len(x))
    else:
        y = rng.choice(["tea", "pear", "milk", "bread"][:2 if kind == "binary" else 4], len(x))
    cfg = dict(cv=4, smooth=smooth, shuffle=shuffle, random_state=723 if shuffle else None)
    model, ref = clone(TargetEncoder(**cfg)), Reference(**cfg)
    z, expected = model.fit_transform(x, y), ref.fit_transform(x, y)
    assert model.target_type_ == ref.target_type_ == kind
    assert_array_equal(model.classes_, ref.classes_)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    assert_allclose(model.target_mean_, ref.target_mean_, atol=1e-13)
    for a, b in zip(model.categories_, ref.categories_, strict=True):
        assert_array_equal(a, b)
    for a, b in zip(model.encodings_, ref.encodings_, strict=True):
        assert_allclose(a, b, atol=1e-13)
    assert_allclose(z, expected, atol=1e-12)
    query = np.vstack((x[::11], [np.nan, 15, 200]))
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-12)
    assert_allclose(model.fit(x, y).transform(x), ref.fit(x, y).transform(x), atol=1e-12)


@pytest.mark.parametrize("categories", ["auto", [["cc", "bb", "aa", "dd"], ["w", "x", "y", "z"]]])
def test_object_categories_and_external_splitter(categories):
    x = np.asarray([["bb", "x"], ["cc", "w"], ["bb", "y"], ["aa", "w"]] * 5, dtype=object)
    y = np.arange(len(x)) % 7
    cfg = dict(categories=categories, target_type="continuous", smooth=3.,
               cv=KFold(5, shuffle=True, random_state=61))
    model, ref = TargetEncoder(**cfg), Reference(**cfg)
    assert_allclose(model.fit_transform(x, y), ref.fit_transform(x, y), atol=1e-13)
    for a, b in zip(model.categories_, ref.categories_, strict=True):
        assert_array_equal(a, b)
    query = [["bb", "w"], ["cc", "z"], ["other", "x"]]
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-13)


def test_missing_objects_and_leakage_guards():
    x = np.array([["red"], [None], [np.nan], ["red"], [np.nan], [None]], dtype=object)
    y = np.array([3., 2., 7., 5., 9., 4.])
    cfg = dict(target_type="continuous", smooth=0., cv=2, shuffle=False)
    model, ref = TargetEncoder(**cfg), Reference(**cfg)
    assert_allclose(model.fit_transform(x, y), ref.fit_transform(x, y))
    assert_allclose(model.transform(x), ref.transform(x))

    class Overlap:
        def split(self, X, y):
            yield np.arange(3), np.arange(3, 6)
            yield np.arange(4, 6), np.arange(4)

    with pytest.raises(ValueError):
        TargetEncoder(cv=Overlap()).fit_transform(x, y)
    with pytest.raises(ValueError):
        TargetEncoder(smooth=-1).fit(x, y)


@pytest.mark.parametrize("bad", [
    [([0, 1], [3, 4, 5])],                  # gap
    [([0, 1, 2], [2, 3, 4])],               # overlap and gap, right total
    [([0, 0, 1], [3, 4, 5])],               # repeated training row
    [([0, 1, 2], [3, 3, 4])],               # repeated validation row
    [([0, 1, 2], [3, 4, 5, 5])],            # full coverage, too many writes
    [([4, 3, 2, 1, 0], [5]), ([0, 1, 2, 3, 4], [5])],
])
def test_rejects_a_bad_partition_before_resuming_the_source(bad):
    x = np.array([0., 1., 2.] * 2)[:, None]
    y = np.array([3., 2., 7., 5., 9., 4.])
    model = TargetEncoder(target_type="continuous", smooth=0.).fit(x, y)
    before = model.transform(x)

    def splits():
        yield from bad
        pytest.fail("requested another fold after a bad partition")

    with pytest.raises(ValueError, match="complementary"):
        model.set_params(cv=splits()).fit_transform(x, y + 100)
    assert_array_equal(model.transform(x), before)


def test_disjoint_complements_still_have_to_cover_every_validation_row():
    x = np.arange(6.)[:, None]
    plan = [([3, 1, 4, 5], [2, 0]), ([5, 2, 0, 1], [4, 3])]
    with pytest.raises(ValueError, match="cover every row"):
        TargetEncoder(cv=iter(plan)).fit_transform(x, x[:, 0])


@pytest.mark.parametrize("storage", [np.float64, object])
@pytest.mark.parametrize("kind", ["continuous", "binary", "multiclass"])
def test_reloaded_map_keeps_training_priors_and_exact_feature_class_positions(restore, storage, kind):
    # Every label C occurs in the second fold. Its column must stay put
    # even where the complementary training rows have only A and B.
    k = 2**100 + 1
    second = [k, k + 1, k + 2] if storage is object else [1., 2., 3.]
    a, b, unused = second
    other = None if storage is object else -1.
    x = np.array([[np.nan, a], [other, a], [np.nan, b], [other, b]], dtype=storage)
    y = {"continuous": [2., 6., 10., 10.], "binary": [k, k, k + 1, k + 1],
         "multiclass": [k + 1, k, k + 2, k + 2]}[kind]
    model = TargetEncoder(target_type=kind, cv=KFold(2), smooth=0.,
                          categories=[[other, np.nan], second])
    held = model.fit_transform(x, y)
    query = [[np.nan, a], [other, b], [88, unused], [other, 88]]
    if kind == "multiclass":
        assert_array_equal(held[2:, [2, 5]], 0.)
        labels = [k, k + 1, k + 2]
        names = [f"{field}_{label}" for field in ("left", "right") for label in labels]
        left = np.array([[0., .5, .5], [.5, 0., .5], [.25, .25, .5]])
        right = np.array([[.5, .5, 0.], [0., 0., 1.], [.25, .25, .5]])
    else:
        names = ["left", "right"]
        left = np.array([[6.], [8.], [7.]]) if kind == "continuous" else np.full((3, 1), .5)
        right = np.array([[4.], [10.], [7.]]) if kind == "continuous" else np.array([[0.], [1.], [.5]])
    expected = np.hstack((left[[0, 1, 2, 1]], right[[0, 1, 2, 2]]))
    assert_array_equal(model.transform(query), expected)
    # Neither the active class axis nor the restored keys come from reports.
    model.categories_.clear()
    for table in model.encodings_:
        table[:] = -1
    if model.classes_ is not None:
        model.classes_[:] = 0
    model.target_type_ = "binary"
    model.target_mean_ = 0
    model.n_features_in_ = 9
    model.set_params(target_type="continuous", categories="auto", smooth=10.)
    saved = restore(model)
    assert_array_equal(saved.transform(query), expected)
    assert_array_equal(saved.get_feature_names_out(["left", "right"]), names)
    assert saved._model is not model._model
    saved.fit([[5], [6]], [3., 3.])
    assert_array_equal(saved.get_feature_names_out(), ["x0"])
    assert_array_equal(model.transform(query), expected)


def test_reloaded_adaptive_tables_are_not_probabilities(restore):
    x = np.array([[0., np.nan], [0., np.nan], [1., 4.], [1., 4.], [1., 4.]])
    model = TargetEncoder(target_type="multiclass").fit(x, ["a", "b", "c", "c", "c"])
    z = model.transform(x)
    assert z[0, :3].sum() < 1.
    saved = restore(model)
    assert_array_equal(saved.transform(x).view(np.uint64), z.view(np.uint64))
    assert_array_equal(saved.get_feature_names_out(), ["x0_a", "x0_b", "x0_c", "x1_a", "x1_b", "x1_c"])


def test_splitter_scratch_cannot_change_fitted_keys_labels_or_column_count():
    class Split:
        def split(self, X, y, *, groups):
            X[:] = 77
            y[:] = 0
            groups[:] = -1
            model.set_params(target_type="continuous")
            yield [2, 3], [0, 1]
            yield [0, 1], [2, 3]

    x = np.array([[1.], [2.]] * 2)
    y = np.array([0., 1., 2., 2.])
    groups = np.array([1, 1, 2, 2])
    model = TargetEncoder(cv=Split(), target_type="multiclass", smooth=0.)
    held = model.fit_transform(x, y, groups=groups)
    assert_array_equal(x[:, 0], [1., 2., 1., 2.])
    assert_array_equal(y, [0., 1., 2., 2.])
    assert_array_equal(groups, [1, 1, 2, 2])
    assert_array_equal(held, np.eye(3)[[2, 2, 0, 1]])
    assert_array_equal(model.transform(x[:2]), [[.5, 0., .5], [0., .5, .5]])
    assert model.target_type_ == "multiclass"


def test_lazy_fold_source_can_reuse_the_original_training_buffers():
    x = np.array([[1.], [2.]] * 2)
    y = np.array([1., 2., 3., 4.])

    def folds():
        yield [2, 3], [0, 1]
        yield [0, 1], [2, 3]
        x[:] = 0.
        y[:] = 0.

    model = TargetEncoder(cv=folds(), target_type="continuous", smooth=0.)
    assert_array_equal(model.fit_transform(x, y)[:, 0], [3., 4., 1., 2.])
    assert_array_equal(model.transform([[2.], [1.]])[:, 0], [3., 2.])


@pytest.mark.parametrize("kind", ["auto", "binary", "multiclass", "continuous"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1j])
def test_invalid_targets_cannot_be_hidden_by_class_codes_or_a_float_cast(kind, bad):
    x = np.array([[1.], [2.]] * 2)
    model = TargetEncoder(cv=KFold(2), target_type=kind).fit(x, [0., 1.] * 2)
    names, values = model.get_feature_names_out(), model.transform(x)
    for dtype in (object, None):
        y = np.array([0., 0., 0., bad], dtype=dtype)
        for fit in (model.fit, model.fit_transform):
            with pytest.raises(ValueError, match="finite|Complex"):
                fit(x, y)
            assert_array_equal(model.get_feature_names_out(), names)
            assert_array_equal(model.transform(x), values)
