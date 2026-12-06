"""Tests for the helper functions of ``qalma.scalarprod.utils``."""

import numpy as np
import pytest

from qalma.scalarprod.utils import (
    find_linearly_independent_rows,
    iterator_transverse,
    iterator_transverse_upper,
)

TOL = 1e-9
SHAPES = [(1, 1), (1, 4), (4, 1), (2, 2), (3, 3), (3, 5), (5, 3), (6, 6)]


@pytest.mark.parametrize("m1,m2", SHAPES)
def test_iterator_transverse_covers_each_index_once(m1, m2):
    indices = list(iterator_transverse([None] * m1, [None] * m2))
    assert len(indices) == m1 * m2
    assert set(indices) == {(i, j) for i in range(m1) for j in range(m2)}


@pytest.mark.parametrize("m1,m2", SHAPES)
def test_iterator_transverse_order(m1, m2):
    """It goes from the lower-right to the upper-left corner, one
    anti-diagonal (i + j = s) at a time, with s decreasing."""
    indices = list(iterator_transverse([None] * m1, [None] * m2))
    assert indices[0] == (m1 - 1, m2 - 1)
    assert indices[-1] == (0, 0)
    sums = [i + j for i, j in indices]
    assert sums == sorted(sums, reverse=True)


def test_iterator_transverse_alternates_direction():
    assert list(iterator_transverse([None] * 3, [None] * 3)) == [
        (2, 2),
        (2, 1),
        (1, 2),
        (0, 2),
        (1, 1),
        (2, 0),
        (1, 0),
        (0, 1),
        (0, 0),
    ]


def test_iterator_transverse_empty():
    assert list(iterator_transverse([], [1, 2])) == []
    assert list(iterator_transverse([1, 2], [])) == []


@pytest.mark.parametrize("m", [0, 1, 2, 3, 4, 7])
def test_iterator_transverse_upper_covers_strict_upper_triangle(m):
    indices = list(iterator_transverse_upper([None] * m))
    expected = {(i, j) for i in range(m) for j in range(i + 1, m)}
    assert len(indices) == len(expected)
    assert set(indices) == expected


@pytest.mark.parametrize("m", [2, 3, 4, 7])
def test_iterator_transverse_upper_order(m):
    indices = list(iterator_transverse_upper([None] * m))
    assert indices[0] == (m - 2, m - 1)
    assert indices[-1] == (0, 1)
    sums = [i + j for i, j in indices]
    assert sums == sorted(sums, reverse=True)


def test_iterator_transverse_upper_small_cases():
    assert list(iterator_transverse_upper([None] * 4)) == [
        (2, 3),
        (1, 3),
        (1, 2),
        (0, 3),
        (0, 2),
        (0, 1),
    ]
    assert list(iterator_transverse_upper([None] * 5)) == [
        (3, 4),
        (2, 4),
        (2, 3),
        (1, 4),
        (0, 4),
        (1, 3),
        (1, 2),
        (0, 3),
        (0, 2),
        (0, 1),
    ]


def _gram(vectors):
    return vectors @ vectors.T


def test_linearly_independent_rows_full_rank():
    gram = np.diag([1.0, 2.0, 3.0, 4.0])
    assert find_linearly_independent_rows(gram) == (0, 1, 2, 3)


def test_linearly_independent_rows_single_element():
    assert find_linearly_independent_rows(np.array([[2.0]])) == (0,)


@pytest.mark.parametrize("seed", range(5))
def test_linearly_independent_rows_rank_deficient(seed):
    """The Gram matrix of 6 vectors spanning a 3-dimensional space has rank 3:
    the selected rows are 3 and generate all the rows."""
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(3, 8))
    coefficients = np.vstack([np.eye(3), rng.normal(size=(3, 3))])
    rng.shuffle(coefficients)
    gram = _gram(coefficients @ basis)
    # The default tolerance (QALMA_TOLERANCE, 1e-14) is absolute: the round-off
    # of a Gram matrix with entries ~ 10 is of the same order, and it depends
    # on the BLAS in use. The rank-deficient cases fix the tolerance.
    indices = find_linearly_independent_rows(gram, tol=TOL)
    assert len(indices) == 3
    assert list(indices) == sorted(indices)
    assert len(set(indices)) == 3
    selected = gram[list(indices), :]
    assert np.linalg.matrix_rank(selected, tol=TOL) == 3
    assert np.linalg.matrix_rank(gram, tol=TOL) == 3


def test_linearly_independent_rows_duplicated_vector():
    rng = np.random.default_rng(7)
    v = rng.normal(size=6)
    vectors = np.array([v, 2 * v, rng.normal(size=6), rng.normal(size=6)])
    indices = find_linearly_independent_rows(_gram(vectors), tol=TOL)
    assert len(indices) == 3
    # rows 0 and 1 are proportional: only one of them can be selected
    assert len({0, 1} & set(indices)) == 1


def test_linearly_independent_rows_zero_matrix():
    assert find_linearly_independent_rows(np.zeros((3, 3))) == ()


def test_linearly_independent_rows_small_scale_keeps_rank():
    """The tolerance is capped by a fraction of the diagonal, so a matrix with
    a small overall scale is not considered rank deficient."""
    assert find_linearly_independent_rows(1e-3 * np.eye(3)) == (0, 1, 2)
