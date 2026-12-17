# Do four draws cover four patches?

Slide a 2 × 2 window over this 3 × 3 image. Name each patch by the
number in its top-left corner.

```text
0 1 2       0 1     1 2     3 4     4 5
3 4 5   →   3 4     4 5     6 7     7 8
6 7 8
```

A scan visits `0, 1, 3, 4`. Ask for four random patches with seed zero
and the corners are `1, 4, 4, 1`. **The entire left column is missing**:
no sampled patch contains pixels 0, 3 or 6. Both outputs have four
patches. A shape check alone cannot tell them apart.

Try [lesson 108 in Rust or Python](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
In Rust, `PatchSelection::All` visits every position in row-major order.
`Count` and `Fraction` sample **with replacement**. The cap limits the
number of draws, not the number of distinct positions.

## Which coordinate comes next?

The first four row indices are `0, 1, 1, 0`. The four column indices
are `1, 1, 1, 1`. Pair the first row with the first column and so on.
Drawing alternating row and column indices would produce a different
answer from the same seed. Only after all eight draws do we move to
the next image.

```python
import numpy as np
from sklearn_rust import PatchExtractor

images = np.arange(18).reshape(2, 3, 3)
pick = PatchExtractor(patch_size=(2, 2), max_patches=4, random_state=0)
patches = pick.transform(images)
assert patches.shape == (8, 2, 2)
assert patches[:, 0, 0].tolist() == [1, 4, 4, 1, 12, 13, 12, 9]
assert patches[0].tolist() == [[1, 2], [4, 5]]
assert patches[1].tolist() == [[4, 5], [7, 8]]
```

- An integer seed restarts at each `transform`, once per **batch**.
  A `numpy.random.RandomState` continues across calls. With `None`,
  sampling advances NumPy's global stream. A scan consumes no draws.
- For a patch of height `h` and width `w`, an image of height `H` and
  width `W` has `(H - h + 1) × (W - w + 1)` locations. An integer cap
  cannot exceed this count. A fraction strictly between zero and one
  multiplies it and rounds down **per image**. A quarter of one
  location gives zero patches, even in a batch of four images.
- Use a Python float for a fraction. Like scikit-learn 1.10.0, the
  binding rejects `np.float32` budgets. Give a positive size explicitly
  for small images. A zero side fails before drawing here; scikit-learn
  can advance a shared stream before reporting its reshape error.

## Where does the blue channel go?

Give an RGB image a batch axis: `rgb[None, ...]` has shape
`(1, height, width, 3)`. Python returns `(patches, h, w, 3)` with
independent, writable float64 pixels. One channel returns `(patches, h, w)`.
The Rust batch input always has four axes. Each output row flattens one
patch. The first two pixels fill six entries: `R₀ G₀ B₀ R₁ G₁ B₁`.

For local row `y`, column `x` and channel `k`, the offset in the row is
`(y × w + x) × channels + k`. Divide by `channels` to get the pixel
number and take the remainder to get the channel. Repeat with `w` to
recover the row and column. [The Lean proof](../proofs/Baselines.lean)
`patch_channel_roundtrip` checks that decoding undoes this packing.

**Migrating a singleton batch:** Python now keeps the patch axes for
`(1, height, width)`. By default, each patch side is the corresponding
image side divided by ten, rounded down. For the earlier flat output
and half-size default, pass a bare 2D image (`images[0]`). Rust's
`PatchExtractor(h, w).transform(&image)` also returns flat rows.

[Check exact pixels](reliability/runs/patches-3129430.txt) ·
[Replay the upstream tests](../CONTRIBUTING.md#replay-the-encoder-suite) ·
[Compare the two builds](../BENCHMARKS.md#can-we-copy-a-patch-one-row-at-a-time)
