"""The sparse eigensolver of ``reference_generators`` selects the same modes as ``eigh``."""

import numpy as np
import pytest

import qalma.meanfield.product_kernel as pk
from qalma import graph_from_alps_xml, model_from_alps_xml
from qalma.model import SystemDescriptor
from qalma.operators.quadratic.build import count_with_degenerate


def _dense_modes(matrix):
    weights, vectors = np.linalg.eigh(matrix)
    keep = weights < -0.5 * pk.QALMA_TOLERANCE
    return weights[keep], vectors[:, keep]


def _check(matrix, count):
    w_d, v_d = _dense_modes(matrix)
    w_s, v_s = pk._softest_modes(matrix, count)
    n_d = count_with_degenerate(list(w_d), count)
    n_s = count_with_degenerate(list(w_s), count)
    assert n_d == n_s
    assert np.allclose(w_d[:n_d], w_s[:n_s], atol=1e-9)
    proj_d = v_d[:, :n_d] @ v_d[:, :n_d].T
    proj_s = v_s[:, :n_s] @ v_s[:, :n_s].T
    assert np.abs(proj_d - proj_s).max() < 1e-8


@pytest.fixture
def force_sparse(monkeypatch):
    monkeypatch.setattr(pk, "SPARSE_EIGENSOLVER_MIN_SIZE", 1)
    monkeypatch.setattr(pk, "SPARSE_EIGENSOLVER_MAX_DENSITY", 1.0)


@pytest.mark.parametrize("multiplicity", [1, 3, 6])
@pytest.mark.parametrize("count", [1, 2, 3, 4, 6])
def test_degenerate_multiplets(force_sparse, multiplicity, count):
    """Exact multiplets that straddle ``count`` are completed."""
    rng = np.random.default_rng(7)
    size = 90
    levels = -np.repeat(np.arange(8, 0, -1) * 0.5, multiplicity)
    spectrum = np.concatenate([levels, rng.uniform(0.0, 1.0, size - len(levels))])
    basis, _ = np.linalg.qr(rng.normal(size=(size, size)))
    matrix = (basis * spectrum) @ basis.T
    matrix = 0.5 * (matrix + matrix.T)
    _check(matrix, count)


def test_threshold_uses_dense(monkeypatch):
    """Below the threshold the dense path is used."""
    monkeypatch.setattr(pk, "SPARSE_EIGENSOLVER_MIN_SIZE", 10**9)
    called = []
    monkeypatch.setattr(pk, "_sparse_lowest_modes", lambda *a: called.append(1))
    matrix = -np.eye(10)
    pk._softest_modes(matrix, 2)
    assert not called


def test_no_negative_modes(force_sparse):
    weights, vectors = pk._softest_modes(np.eye(30), 3)
    assert len(weights) == 0 and vectors.shape == (30, 0)


def _chain_system(name, parms):
    from qalma import graph_from_alps_xml, model_from_alps_xml
    from qalma.model import SystemDescriptor

    graph = graph_from_alps_xml(name=name, parms={"L": 12, "a": 1})
    return SystemDescriptor(graph, model_from_alps_xml(name="spin"), parms)


@pytest.mark.parametrize(
    "name,parms",
    [
        ("open chain lattice", {"Jz": 1.0, "Jxy": 1.0}),
        (
            "nnn open chain lattice",
            {
                "L": 12,
                "a": 1,
                "Gamma": 0.0,
                "J": 1,
                "Jz0": 1.0,
                "Jxy0": 1.0,
                "Jz1": 0.5,
                "Jxy1": 0.5,
            },
        ),
    ],
)
def test_reference_generators_xxx_j1j2(monkeypatch, name, parms):
    """Same free energy with the sparse path as with the dense one (XXX, J1-J2)."""
    from qalma.meanfield import variational_mfa
    from qalma.meanfield.variational import compute_free_energy

    system = _chain_system(name, parms)
    k = 3.0 * system.global_operator("Hamiltonian")
    monkeypatch.setattr(pk, "SPARSE_EIGENSOLVER_MIN_SIZE", 10**9)
    f_dense = compute_free_energy(
        variational_mfa(k, system=system, numfields=6, seed=1), k
    )
    monkeypatch.setattr(pk, "SPARSE_EIGENSOLVER_MIN_SIZE", 1)
    f_sparse = compute_free_energy(
        variational_mfa(k, system=system, numfields=6, seed=1), k
    )
    assert f_sparse == pytest.approx(f_dense, abs=1e-3)


@pytest.mark.parametrize("count", [1, 3, 6, 7, 12])
def test_banded_ring_with_clustered_band(force_sparse, count):
    """A J1-J2-like ring (three copies): a dense band of sextet multiplets."""
    sites = 150
    j1, j2 = 1.0, 0.5
    ring = np.zeros((sites, sites))
    for i in range(sites):
        for dist, coupling in ((1, j1), (2, j2)):
            ring[i, (i + dist) % sites] += 0.5 * coupling
            ring[(i + dist) % sites, i] += 0.5 * coupling
    matrix = np.kron(np.eye(3), ring)
    _check(matrix, count)


def _spy_sparse(monkeypatch):
    calls = []
    original = pk._sparse_lowest_modes
    monkeypatch.setattr(
        pk, "_sparse_lowest_modes", lambda *a: calls.append(1) or original(*a)
    )
    return calls


def test_dense_matrix_uses_dense_solver(monkeypatch):
    """A dense matrix (all-to-all couplings) is diagonalised, however large."""
    monkeypatch.setattr(pk, "SPARSE_EIGENSOLVER_MIN_SIZE", 1)
    calls = _spy_sparse(monkeypatch)
    rng = np.random.default_rng(1)
    matrix = rng.normal(size=(60, 60))
    matrix = 0.5 * (matrix + matrix.T)
    w_d, _ = _dense_modes(matrix)
    w_s, _ = pk._softest_modes(matrix, 3)
    assert not calls
    assert np.allclose(w_d, w_s)


def test_sparse_matrix_uses_sparse_solver(monkeypatch):
    """A sparse matrix goes through the sparse solver, given as scipy matrix."""
    import scipy.sparse as sparse

    monkeypatch.setattr(pk, "SPARSE_EIGENSOLVER_MIN_SIZE", 1)
    calls = _spy_sparse(monkeypatch)
    size = 200
    ring = sparse.diags([-1.0, -1.0], [1, -1], shape=(size, size)).tolil()
    ring[0, size - 1] = ring[size - 1, 0] = -1.0
    matrix = ring.tocsr()
    w_s, v_s = pk._softest_modes(matrix, 2)
    assert calls
    w_d, _ = _dense_modes(matrix.toarray())
    n = count_with_degenerate(list(w_d), 2)
    assert np.allclose(w_d[:n], w_s[:n], atol=1e-9)
    # dense solver also accepts a scipy matrix
    monkeypatch.setattr(pk, "SPARSE_EIGENSOLVER_MIN_SIZE", 10**9)
    w_x, _ = pk._softest_modes(matrix, 2)
    assert np.allclose(w_d, w_x)


@pytest.mark.parametrize(
    "name,parms",
    [
        ("open chain lattice", {"Jz": 1.0, "Jxy": 0.7, "h": 0.3}),
        (
            "nnn open chain lattice",
            {
                "L": 9,
                "a": 1,
                "Gamma": 0.0,
                "J": 1,
                "Jz0": 1.0,
                "Jxy0": 1.0,
                "Jz1": 0.5,
                "Jxy1": 0.5,
            },
        ),
    ],
)
def test_quadratic_form_sparse_matches_dense(name, parms):
    """quadratic_form_sparse is the sparse version of quadratic_form."""
    graph = graph_from_alps_xml(name=name, parms={"L": 9, "a": 1})
    system = SystemDescriptor(graph, model_from_alps_xml(name="spin"), parms)
    ham = 2.0 * system.global_operator("Hamiltonian")
    kernel = pk.ProductStateKernel.from_operators(ham, [], None)
    rng = np.random.default_rng(5)
    rhos = []
    for _ in system.sites:
        mat = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        rho = mat @ mat.conj().T
        rhos.append(rho / np.trace(rho).real)
    dense, linear, offsets = kernel.quadratic_form(rhos)
    sparse_m, linear_s, offsets_s = kernel.quadratic_form_sparse(rhos)
    assert sparse_m.format == "csr"
    assert np.allclose(sparse_m.toarray(), dense, atol=1e-14)
    assert np.allclose(dense, dense.T)
    assert np.array_equal(linear, linear_s) and np.array_equal(offsets, offsets_s)
    assert sparse_m.nnz < dense.size
