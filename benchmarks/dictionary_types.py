"""Strict downstream types for dictionary models on Python 3.10 and later."""
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from typing_extensions import assert_type

from sklearn_rust import DictionaryLearning, MiniBatchDictionaryLearning, SparseCoder

Output = NDArray[np.float32] | NDArray[np.float64]


class Codes(SparseCoder):
    pass


class Atoms(DictionaryLearning):
    pass


class BatchAtoms(MiniBatchDictionaryLearning):
    pass


def check() -> None:
    rows = np.random.default_rng(166).normal(size=(48, 4))
    dictionary = np.eye(4, dtype=np.float64)
    names = ["a", "b", "c", "d"]
    fixed = Codes(dictionary, transform_algorithm="threshold", transform_alpha=.2, split_sign=True)
    assert_type(fixed.transform(rows), Output)  # No fit needed for fixed atoms.
    assert_type(fixed.fit(rows), Codes)
    assert_type(fixed.n_components_, int)
    codes = assert_type(fixed.transform(rows[:3]), Output)
    assert_type(fixed.inverse_transform(codes), Output)
    assert_type(fixed.fit_transform(rows), Output)
    assert_type(fixed.get_feature_names_out(names), NDArray[np.object_])

    model = assert_type(
        Atoms(np.int64(2), alpha=.4, max_iter=np.int64(3), fit_algorithm="cd",
              transform_n_nonzero_coefs=1, random_state=np.random.RandomState(7)).fit(rows),
        Atoms,
    )
    assert_type(model.components_, Output)
    assert_type(model.error_, list[float])
    assert isinstance(model.error_, list)
    assert_type(model.n_iter_, int)
    assert_type(model.transform(rows[:3]), Output)
    assert_type(model.inverse_transform(model.transform(rows[:3])), Output)
    assert_type(model.fit_transform(rows), Output)
    assert_type(model.get_feature_names_out(names), NDArray[np.object_])

    batch = assert_type(
        BatchAtoms(np.int64(2), batch_size=np.int64(8), max_iter=3, random_state=7).fit(rows),
        BatchAtoms,
    )
    assert_type(batch.components_, Output)
    assert_type(batch.n_components_, int)
    assert_type(batch.transform(rows[:3]), Output)
    assert_type(batch.inverse_transform(batch.transform(rows[:3])), Output)
    assert_type(batch.fit_transform(rows), Output)
    assert batch.fit_transform(rows.astype(np.float32)).dtype == np.float32
    assert_type(batch.get_feature_names_out(names), NDArray[np.object_])

    if TYPE_CHECKING:
        Atoms(2, code_init=[[1., 2.]], dict_init=[[1., 2.]])
        Codes(dictionary, transform_algorithm="bad")  # type: ignore[arg-type]
        Codes(dictionary, transform_max_iter=1.5)  # type: ignore[arg-type]
        Codes()  # type: ignore[call-arg]
        Atoms(2, fit_algorithm="bad")  # type: ignore[arg-type]
        Atoms(2, split_sign="yes")  # type: ignore[arg-type]
        Atoms(2, random_state=np.random.default_rng())  # type: ignore[arg-type]
        BatchAtoms(2, batch_size="eight")  # type: ignore[arg-type]
        batch.inverse_transform()  # type: ignore[call-arg]
        assert_type(batch.set_params(n_components=1), BatchAtoms)
        assert_type(batch.get_params(deep=False), dict[str, Any])


if __name__ == "__main__":
    check()
