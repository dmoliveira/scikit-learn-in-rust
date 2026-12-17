"""Patch order, ownership and exact stream consumption matter as much as shape."""
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.feature_extraction.image import PatchExtractor as Reference
from sklearn.utils import get_tags

from sklearn_rust import PatchExtractor, Pipeline


def check(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.float64
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("channels", [None, 1, 3])
@pytest.mark.parametrize("limit", [None, 1, 13, np.int64(999), .25, .0001])
def test_independent_overlapping_patches_on_strided_images(channels, limit):
    shape = (3, 13, 21) + (() if channels is None else (channels,))
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)[:, ::-1, ::2]
    x.flat[0] = -0.
    x.flags.writeable = False
    opts = dict(patch_size=(np.int64(3), 4), max_patches=limit, random_state=np.int64(2**32 - 1))
    model, ref = PatchExtractor(**opts), Reference(**opts)
    expected = ref.fit_transform(x)
    actual = clone(model).transform(x)
    check(actual, expected)
    assert actual.flags.writeable and not np.shares_memory(actual, x)
    if actual.size:
        actual.flat[0] = -100.
        assert (actual == -100.).sum() == 1
    check(model.fit_transform(x), expected)
    check(model.transform(x), expected)


@pytest.mark.parametrize("patch", [(3, 5), (12, 2), (4, 19), (12, 19)])
def test_shared_stream_continues_across_images_calls_and_checkpoints(patch):
    x = np.arange(4 * 12 * 19 * 3).reshape(4, 12, 19, 3)
    left, right = (np.random.RandomState(561) for _ in range(2))
    # A pending Gaussian and an axis with only one legal coordinate must
    # survive any number of integer draws.
    assert left.normal() == right.normal()
    model = PatchExtractor(patch_size=patch, max_patches=100, random_state=left)
    ref = Reference(patch_size=patch, max_patches=100, random_state=right)
    assert model.fit(None) is model
    check(model.transform(x), ref.transform(x))
    restored = pickle.loads(pickle.dumps(model))
    expected = ref.transform(x)
    check(clone(model).transform(x), expected)
    check(restored.transform(x), expected)
    check(model.transform(x), expected)
    assert left.normal() == right.normal()
    assert left.randint(2**31) == right.randint(2**31)


def test_global_stream_and_exhaustive_scan():
    x = np.arange(18).reshape(2, 3, 3)
    state = np.random.get_state()
    try:
        np.random.seed(0)
        model = PatchExtractor(patch_size=(2, 2))
        assert model.transform(x)[:, 0, 0].tolist() == [0, 1, 3, 4, 9, 10, 12, 13]
        sampled = model.set_params(max_patches=4).transform(x)
        assert sampled[:, 0, 0].tolist() == [1, 4, 4, 1, 12, 13, 12, 9]
        control = np.random.RandomState(0)
        check(sampled, Reference(patch_size=(2, 2), max_patches=4, random_state=control).transform(x))
        assert np.random.randint(2**31) == control.randint(2**31)
    finally:
        np.random.set_state(state)


def test_fraction_rounds_down_per_image_before_sampling():
    x = np.arange(12).reshape(1, 2, 6)
    for state in (0, np.random.RandomState(0)):
        limit = np.nextafter(.7, 0.)
        model = PatchExtractor(patch_size=(1, 2), max_patches=limit, random_state=state)
        ref = Reference(patch_size=(1, 2), max_patches=limit, random_state=0)
        check(model.transform(x), ref.transform(x))


def test_tags_default_shapes_and_legacy_2d_convenience():
    model = PatchExtractor()
    assert model.get_params() == Reference().get_params()
    assert get_tags(model).input_tags == get_tags(Reference()).input_tags
    assert not get_tags(model).requires_fit
    pipe = Pipeline([("patches", model)])
    assert get_tags(pipe).input_tags.three_d_array
    x = np.arange(24 * 35).reshape(24, 35)
    check(pipe.transform(x[None]), Reference().transform(x[None]))
    del model.max_patches, model.random_state
    old = pickle.loads(pickle.dumps(model))
    assert old.get_params() == Reference().get_params()
    ref = Reference(patch_size=(12, 17)).transform(x[None])
    check(old.transform(x), ref.reshape(len(ref), -1))
    check(old.transform(x[None]), Reference().transform(x[None]))


@pytest.mark.parametrize("options", [
    dict(patch_size=[2, 2]), dict(max_patches=0), dict(max_patches=1.0),
    dict(max_patches=-.1), dict(max_patches=np.nan), dict(max_patches="2"), dict(max_patches=np.float32(.7)),
    dict(random_state=-1), dict(random_state=2**32), dict(random_state=np.random.default_rng(0)),
])
def test_bad_parameter_rejected_on_fit_without_reading_images(options):
    for cls in (Reference, PatchExtractor):
        with pytest.raises(ValueError):
            cls(**options).fit(None)


@pytest.mark.parametrize("x, patch", [
    (np.ones((1, 4, 3)), None), (np.ones((1, 4, 3)), (5, 3)),
    (np.ones((1, 4, 3)), (2, 2, 2)), (np.ones((1, 4, 3)), (0, 2)),
    (np.ones((0, 4, 3)), (2, 2)), (np.ones((2, 4, 3), dtype=complex), (1, 1)),
    (np.array([[[0., 1.]], [[2., np.nan]]]), (1, 1)),
])
def test_reject_invalid_images_and_windows_before_advancing_the_stream(x, patch):
    with pytest.raises(ValueError):
        Reference(patch_size=patch, max_patches=1, random_state=561).transform(x)
    # A zero side fails during reshape upstream, *after* sampling.
    # Rust checks it first, so the caller can retry on the same stream.
    state = np.random.RandomState(561)
    with pytest.raises(ValueError):
        PatchExtractor(patch_size=patch, max_patches=1, random_state=state).transform(x)
    assert state.randint(2**31) == np.random.RandomState(561).randint(2**31)
