"""Check kernel map callers against both installed extensions."""
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array  # type: ignore[import-untyped]
from typing_extensions import assert_type

from sklearn_rust import (
    AdditiveChi2Sampler, KernelCenterer, Nystroem, PolynomialCountSketch,
    RBFSampler, SkewedChi2Sampler,
)


class Frequencies(RBFSampler):
    pass


def check_maps() -> None:
    x = np.eye(8, dtype=np.float32)
    sparse = csr_array(x)
    fit = Frequencies(gamma="scale", random_state=np.int64(9)).fit(sparse)
    assert_type(fit, Frequencies)
    assert_type(fit.random_weights_, NDArray[np.float32] | NDArray[np.float64])
    assert_type(fit.random_offset_, NDArray[np.float32] | NDArray[np.float64])
    assert_type(fit.get_feature_names_out(), NDArray[np.object_])
    result = assert_type(fit.transform(x), NDArray[np.float32] | NDArray[np.float64])
    assert result.dtype == np.float32
    log = SkewedChi2Sampler(skewedness=np.float32(.5), random_state=4)
    assert_type(log.fit_transform(x), NDArray[np.float32] | NDArray[np.float64])
    sketch = PolynomialCountSketch(degree=2, n_components=7, random_state=5).fit(x)
    assert_type(sketch.indexHash_, NDArray[np.uintp])
    assert_type(sketch.bitHash_, NDArray[np.int64])
    assert_type(sketch.transform(sparse), NDArray[np.float64])
    basis = Nystroem(kernel="linear", n_components=4, random_state=11).fit(sparse)
    assert_type(basis, Nystroem)
    assert_type(basis.component_indices_, NDArray[np.intp])
    assert_type(basis.normalization_, NDArray[np.float32] | NDArray[np.float64])
    projected = assert_type(basis.transform(x), NDArray[np.float32] | NDArray[np.float64])
    assert projected.dtype == basis.normalization_.dtype == np.float32
    center = KernelCenterer().fit(x)
    assert_type(center.K_fit_all_, float)
    assert_type(center.fit_transform(x), NDArray[np.float64])
    bands = AdditiveChi2Sampler(sample_steps=2).fit(x)
    assert_type(bands.get_feature_names_out(), NDArray[np.object_])
    counts = bands.transform(sparse)
    if isinstance(counts, np.ndarray):
        raise AssertionError("expected CSR bands")
    assert_type(counts.nnz, int)
    assert counts.shape == (8, 24)


if __name__ == "__main__":
    check_maps()
