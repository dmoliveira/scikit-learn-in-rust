"""Dense and sparse row inputs shared by estimators."""
from typing import Protocol

from numpy.typing import ArrayLike


class _SparseRows(Protocol):
    """Allow sparse matrices and arrays without requiring SciPy at import time."""
    @property
    def shape(self) -> tuple[int, ...]: ...

    def tocsr(self) -> object: ...


_Rows = ArrayLike | _SparseRows
