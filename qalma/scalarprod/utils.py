"""Util functions used in scalar product related functions."""

from typing import Generator, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import qr

from qalma.settings import QALMA_TOLERANCE

__all__ = [
    "iterator_transverse",
    "iterator_transverse_upper",
    "find_linearly_independent_rows",
]


def find_linearly_independent_rows(
    mat: NDArray, tol: Optional[float] = None
) -> Tuple[int, ...]:
    """Find the indices of a maximal subset of linearly independent rows.

    The subset is selected with a QR decomposition with column pivoting, and
    its size is the numerical rank of the matrix. It is meant for Gram
    matrices, which are symmetric, so that rows and columns are equivalent.

    Parameters
    ----------
    mat: numpy.ndarray
        The matrix. An empty matrix has no independent rows.
    tol: float, optional
        Absolute threshold: the singular values of the ``R`` factor that are
        not larger than ``tol`` are considered null. By default, the threshold
        is relative to the scale of the matrix,
        ``QALMA_TOLERANCE * |R[0, 0]|``, where ``|R[0, 0]|`` is the largest
        norm of a column. Then the result does not change if the matrix is
        multiplied by a number, and the round-off errors of a Gram matrix with
        large entries are not mistaken for independent directions.

    Returns
    -------
    tuple of int
        The sorted indices of the selected rows.

    """
    if mat.size == 0:
        return ()
    r, inds = qr(mat, mode="r", pivoting=True)
    if tol is None:
        # With column pivoting, |R[0, 0]| is the largest norm of a column.
        tol = QALMA_TOLERANCE * abs(r[0, 0])
    rank = np.linalg.matrix_rank(r, tol=tol)
    # The first `rank` indices are linearly independent columns
    return tuple(sorted(int(i) for i in inds[:rank]))


def iterator_transverse(tn_1: list, tn_2: list) -> Generator:
    """Build a transverse iterator over elements of an upper triangular matrix.

    Given two lists `tn_1`, `tn_2`, generate a list of indices `i`,`j` of
    the matrix `m[i,j]=tn_1[i]tn_2[j]` from the lower-right corner to the
    upper-left corner, going through (anti)-diagonals in alternating
    directions.
    """
    m1 = len(tn_1)
    m2 = len(tn_2)
    for s in range(m1 + m2 - 2, -1, -1):
        lower_bound_i = max(0, s - m2 + 1)
        upper_bound_i = min(s, m1 - 1)
        if s % 2 == 0:
            for i in range(lower_bound_i, upper_bound_i + 1):
                j = s - i
                yield (
                    (
                        i,
                        j,
                    )
                )
        else:
            for i in range(upper_bound_i, lower_bound_i - 1, -1):
                j = s - i
                yield (
                    (
                        i,
                        j,
                    )
                )


def iterator_transverse_upper(tn_1: list) -> Generator:
    """Iterate over upper-triangular indices going through anti-diagonals.

    Given a list `tn_1`, generate a list of indices `i`,`j` of the matrix
    `m[i,j]=tn_1[i]tn_1[j]` from the lower-right corner to the upper-left
    corner, going through (anti)-diagonals in alternating directions, covering
    the strict upper-triangular submatrix.
    """
    m = len(tn_1)
    for s in range(2 * m - 3, 0, -1):
        lower_bound_i = max(0, s - m + 1)
        upper_bound_i = min(m - 1, s // 2)
        if s % 2 == 0:
            for i in range(lower_bound_i, upper_bound_i + 1):
                j = s - i
                if i == j:
                    continue
                yield (
                    (
                        i,
                        j,
                    )
                )
        else:
            for i in range(upper_bound_i, lower_bound_i - 1, -1):
                j = s - i
                if i == j:
                    continue
                yield (
                    (
                        i,
                        j,
                    )
                )
