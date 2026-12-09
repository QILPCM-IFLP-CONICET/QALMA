"""Tests for qalma.qutip_tools.tools.fast_logm."""

import warnings

import numpy as np
import pytest
from scipy.linalg import logm as scipy_logm

from qalma.qutip_tools.tools import fast_logm


def _random_state(rng, dim, rank=None):
    mat = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    if rank is not None:
        mat = mat[:, :rank]
    rho = mat @ mat.conj().T
    return rho / np.trace(rho).real


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 8, 16])
def test_fast_logm_matches_scipy_on_positive_definite(dim):
    """For well conditioned Hermitian matrices, the result is scipy's."""
    rng = np.random.default_rng(dim)
    for _ in range(10):
        rho = _random_state(rng, dim)
        expected = scipy_logm(rho)
        result = fast_logm(rho)
        assert np.allclose(result, expected, rtol=1e-8, atol=1e-10)
        assert np.allclose(result, result.conj().T)


@pytest.mark.parametrize(
    "matrix",
    [
        np.diag([0.7, 0.3]),
        np.diag([0.7, 0.3]).astype(complex),
        np.eye(2) / 2,
        np.array([[2.0]]),
    ],
)
def test_fast_logm_preserves_dtype(matrix):
    """The output dtype is the one that scipy returns."""
    assert fast_logm(matrix).dtype == scipy_logm(matrix).dtype
    assert np.allclose(fast_logm(matrix), scipy_logm(matrix))


EDGE_CASES = {
    "pure state": np.diag([1.0, 0.0]).astype(complex),
    "nearly singular": np.diag([1.0, 1e-20]).astype(complex),
    "badly conditioned": np.diag([1.0, 1e-9]).astype(complex),
    "non hermitian": np.array([[1, 0.3], [0, 2]], dtype=complex),
    "negative eigenvalue": np.diag([1.0, -0.5]).astype(complex),
}


@pytest.mark.parametrize("name", list(EDGE_CASES))
def test_fast_logm_falls_back_to_scipy(name):
    """Singular, ill-conditioned and non Hermitian inputs use scipy's logm."""
    matrix = EDGE_CASES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = scipy_logm(matrix)
        result = fast_logm(matrix)
    assert np.array_equal(result, expected, equal_nan=True)


def test_fast_logm_rank_deficient_state():
    """Rank deficient states use scipy's regularization of null eigenvalues."""
    rho = _random_state(np.random.default_rng(0), 4, rank=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = scipy_logm(rho)
        result = fast_logm(rho)
    assert np.array_equal(result, expected, equal_nan=True)
