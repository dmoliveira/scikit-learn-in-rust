"""Compare patch order to direct slices and sampled batches to scikit-learn."""
from itertools import product

import numpy as np
from sklearn.feature_extraction import image

from sklearn_rust import PatchExtractor


def grids():
    for height, width in product(range(1, 7), repeat=2):
        for h, w in product(range(1, height + 1), range(1, width + 1)):
            yield height, width, h, w


def single():
    cases = cells = bad_layout = 0
    for height, width, h, w in grids():
        x = np.arange(height * width, dtype=float).reshape(width, height).T[::-1]
        slices = [x[i:i+h, j:j+w] for i in range(height - h + 1) for j in range(width - w + 1)]
        expected = np.stack(slices)
        step = PatchExtractor(patch_size=(h, w))
        np.testing.assert_array_equal(step.transform(x), expected.reshape(len(slices), -1))
        z = step.transform(x[None])
        bad_layout += z.shape != expected.shape
        np.testing.assert_array_equal(z.reshape(expected.shape), expected)
        cases += 1
        cells += expected.size
    print(f"{cases} single images, {cells} cells per layout; {bad_layout} wrong singleton batch shapes")
    return bad_layout


def batches():
    checks = patches = cells = repeated = empty = 0
    a, b = np.random.RandomState(742), np.random.RandomState(742)
    for height, width, h, w in grids():
        for channels in (1, 3):
            x = np.arange(2 * height * width * channels).reshape(2, height, width, channels)
            x = x[::-1, :, ::-1, ::-1]
            for limit in (None, .125, .75, 3, 100):
                opts = dict(patch_size=(h, w), max_patches=limit)
                z = PatchExtractor(**opts, random_state=a).transform(x)
                control = image.PatchExtractor(**opts, random_state=b).transform(x)
                np.testing.assert_array_equal(z, control, strict=True)
                np.testing.assert_array_equal(a.randint(2**32, size=4), b.randint(2**32, size=4))
                # Pixels are distinct across the whole batch: the first
                # channel of the first pixel identifies the source window.
                origins = z.reshape(len(z), h * w * channels)[:, 0]
                repeated += len(z) - len(np.unique(origins))
                empty += not len(z)
                checks += 1
                patches += len(z)
                cells += z.size
    print(f"{checks} reference batches and next-word checks, {empty} empty; "
          f"{patches} patches, {repeated} repeated origins; {cells} cells")


if __name__ == "__main__":
    assert not single()
    batches()
