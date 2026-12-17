"""Patch positions use pixel coordinates, not interleaved channel offsets."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.feature_extraction import image
from sklearn.utils import get_tags

from sklearn_rust import PatchExtractor


def test_single_image_preserves_flattened_output_and_legacy_default_size():
    x = np.arange(35).reshape(5, 7)[:, ::-1]
    step = PatchExtractor()
    assert not get_tags(step).requires_fit
    assert get_tags(step).input_tags.three_d_array
    expected = image.extract_patches_2d(x, (2, 3)).reshape(-1, 6)
    assert_array_equal(step.transform(x), expected)
    sampled = PatchExtractor(patch_size=(2, 3), max_patches=11, random_state=78)
    expected = image.extract_patches_2d(x, (2, 3), max_patches=11, random_state=78)
    assert_array_equal(sampled.fit_transform(x), expected.reshape(11, 6))
    assert_array_equal(sampled.transform(x), expected.reshape(11, 6))


@pytest.mark.parametrize("channels", [None, 1, 2, 3])
@pytest.mark.parametrize("limit", [None, .01, .4, 1, 8, 900])
def test_sampled_patch_axes_and_subsequent_draws_match_reference(channels, limit):
    shape = (3, 5, 6) + (() if channels is None else (channels,))
    x = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)[::-1, ::-1, ::2]
    opts = dict(patch_size=(2, 2), max_patches=limit)
    ours, theirs = np.random.RandomState(37), np.random.RandomState(37)
    step = PatchExtractor(**opts, random_state=ours)
    ref = image.PatchExtractor(**opts, random_state=theirs)
    for batch in [x[:1], x]:
        actual = step.fit_transform(batch)
        expected = ref.fit_transform(batch)
        assert_array_equal(actual, expected, strict=True)
        assert not np.shares_memory(batch, actual)
        assert_array_equal(ours.randint(2**32, size=4), theirs.randint(2**32, size=4))


def test_default_batch_patch_size_and_full_window_keeps_channel_order(restore):
    x = np.arange(2 * 20 * 35 * 3.).reshape(2, 20, 35, 3)
    step = PatchExtractor(random_state=np.random.RandomState(40))
    assert_array_equal(step.transform(x), image.PatchExtractor().transform(x), strict=True)
    step.set_params(patch_size=(20, 35), max_patches=7)
    assert_array_equal(restore(step).transform(x), x, strict=True)


def test_validation_of_the_last_image_precedes_sampling():
    rng = np.random.RandomState(351)
    step = PatchExtractor(patch_size=(1, 3), max_patches=2, random_state=rng)
    x = np.ones((2, 3, 5))
    x[-1, -1, -1] = np.inf
    for bad in (x, x.astype(complex), np.array([[1j]], object), x[:0], np.ones((3, 4, 0))):
        with pytest.raises(ValueError):
            step.transform(bad)
    x.fill(1.)
    for bad in ((), (1,), (1, 2, 3), (1.1, 2), (True, 2), (0, 1), (4, 1), (1, 6)):
        with pytest.raises(ValueError, match="patch_size"):
            step.set_params(patch_size=bad).fit_transform(x)
    for bad in (-1, True, 0, 1., np.nan, np.inf, "3"):
        with pytest.raises(ValueError, match="max_patches"):
            step.set_params(patch_size=(1, 3), max_patches=bad).transform(x)
    assert_array_equal(rng.randint(2**32, size=8), np.random.RandomState(351).randint(2**32, size=8))
