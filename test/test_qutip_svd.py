"""Tests of the SVD used in the Schmidt decomposition of operators."""

import numpy as np
import pytest
import qutip

from qalma.qutip_tools import tools
from qalma.qutip_tools.tools import (
    _thin_svd,
    reshape_qutip_data,
    schmidt_dec_first_rest_qutip_operator,
    schmidt_dec_rest_last_qutip_operator,
)


def _random_matrix(shape, complex_valued, seed=0):
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal(shape)
    if complex_valued:
        matrix = matrix + 1j * rng.standard_normal(shape)
    return matrix


def _check_svd(matrix, u_mat, s_vals, vh_mat):
    k = min(matrix.shape)
    assert u_mat.shape == (matrix.shape[0], k)
    assert s_vals.shape == (k,)
    assert vh_mat.shape == (k, matrix.shape[1])
    assert np.all(np.diff(s_vals) <= 1e-12 * s_vals[0])
    assert np.allclose(u_mat.conj().T @ u_mat, np.eye(k), atol=1e-10)
    assert np.allclose(vh_mat @ vh_mat.conj().T, np.eye(k), atol=1e-10)
    assert np.allclose((u_mat * s_vals) @ vh_mat, matrix, atol=1e-10)


@pytest.mark.parametrize("complex_valued", [False, True])
@pytest.mark.parametrize("shape", [(2000, 4), (4, 2000), (3000, 9), (9, 3000)])
def test_thin_svd_gram_matches_lapack(shape, complex_valued):
    """The Gram matrix path gives a valid SVD, with the same singular values."""
    matrix = _random_matrix(shape, complex_valued)
    result = _thin_svd(matrix.copy(), min_size=0)
    _check_svd(matrix, *result)
    assert np.allclose(result[1], np.linalg.svd(matrix, compute_uv=False))


def test_thin_svd_gram_path_is_used(monkeypatch):
    """With a tall matrix, LAPACK is not called on the whole matrix."""
    calls = []
    original = tools._svd
    monkeypatch.setattr(
        tools, "_svd", lambda m, **kw: calls.append(m.shape) or original(m, **kw)
    )
    _thin_svd(_random_matrix((2000, 4), True), min_size=0)
    assert not calls
    _thin_svd(_random_matrix((2000, 4), True))  # smaller than the default min_size
    assert calls == [(2000, 4)]


def test_thin_svd_falls_back_for_rank_deficient_matrices():
    """Small singular values are not computed from the Gram matrix."""
    vec_1 = _random_matrix((2000, 1), True, 1)
    vec_2 = _random_matrix((1, 4), True, 2)
    matrix = vec_1 @ vec_2  # rank 1
    matrix[:, 0] += 1e-9 * _random_matrix((2000,), True, 3)
    result = _thin_svd(matrix.copy(), min_size=0)
    _check_svd(matrix, *result)
    assert np.allclose(result[1], np.linalg.svd(matrix, compute_uv=False), atol=1e-14)
    zero = np.zeros((2000, 4))
    assert np.allclose(_thin_svd(zero, min_size=0)[1], 0)


def _random_operator(sites, density=0.2, seed=0):
    rng = np.random.default_rng(seed)
    dim = 2**sites
    array = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    array *= rng.random((dim, dim)) < density
    return qutip.Qobj(array, dims=[[2] * sites, [2] * sites])


@pytest.mark.parametrize("fmt", ["csr", "dense", "dia"])
@pytest.mark.parametrize("block", [1, -1])
def test_reshape_matches_a_direct_reshape(fmt, block):
    """Check ``reshape_qutip_data`` against a reshape of the full array."""
    sites = 5
    op = _random_operator(sites).to(fmt)
    dims = op.dims[0]
    dim_1 = int(np.prod(dims[:block]))
    dim_2 = 2**sites // dim_1
    # indices (i k ; j l) of the operator -> (i j ; k l)
    full = op.full().reshape(dim_1, dim_2, dim_1, dim_2)
    expected = full.transpose(0, 2, 1, 3).reshape(dim_1**2, dim_2**2)
    assert np.array_equal(reshape_qutip_data(op.data, dims, block), expected)


def _rebuild(ops_1, ops_2):
    return sum(qutip.tensor(a, b) for a, b in zip(ops_1, ops_2))


@pytest.mark.parametrize("sites", [3, 8])
@pytest.mark.parametrize(
    "function",
    [schmidt_dec_first_rest_qutip_operator, schmidt_dec_rest_last_qutip_operator],
)
def test_schmidt_decomposition_reproduces_the_operator(function, sites):
    """The tensor products reproduce the operator; ``sites=8`` uses the Gram path."""
    op = _random_operator(sites, density=0.05 if sites == 8 else 0.5)
    ops_1, ops_2 = function(op)
    rebuilt = _rebuild(ops_1, ops_2)
    assert (rebuilt - op).norm() < 1e-8 * max(op.norm(), 1.0)
