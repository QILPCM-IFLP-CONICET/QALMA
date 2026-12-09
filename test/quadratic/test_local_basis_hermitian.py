"""The local basis of quadratic forms is Hermitian and orthonormal."""

import numpy as np
import pytest
import qutip

from qalma.operators.quadratic.build import orthonormal_hs_local_basis


def check_basis(basis, max_size):
    """Hermitian, traceless, HS-orthonormal, and not larger than the space."""
    mats = [b.full() for b in basis]
    assert 0 < len(mats) <= max_size
    for mat in mats:
        assert np.abs(mat - mat.conj().T).max() < 1e-12
        assert abs(np.trace(mat)) < 1e-12
    gram = np.array([[np.trace(a @ b) for b in mats] for a in mats])
    assert np.abs(gram - np.eye(len(mats))).max() < 1e-10


def test_nearly_dependent_complex_generators():
    """Nearly dependent generators with complex entries keep the basis Hermitian."""
    rng = np.random.default_rng(0)
    generators = [qutip.sigmax(), qutip.sigmay()]
    for _ in range(40):
        coeffs = rng.normal(size=2)
        noise = 1e-9 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
        mat = coeffs[0] * qutip.sigmax().full() + coeffs[1] * qutip.sigmay().full()
        generators.append(qutip.Qobj(mat + noise + noise.conj().T))
    basis = orthonormal_hs_local_basis({"a": generators})["a"]
    # sigma^z never appears: the round-off must not become a basis direction
    check_basis(basis, 2)


def test_misflagged_non_hermitian_generator():
    """A non-Hermitian factor flagged as Hermitian is split, not used as is."""
    unit = qutip.Qobj(np.array([[0.0, 1.0], [0.0, 0.0]]))
    unit.isherm = True  # wrong flag
    basis = orthonormal_hs_local_basis({"a": [unit]})["a"]
    check_basis(basis, 3)
    assert len(basis) == 2  # sigma^x and sigma^y


@pytest.mark.parametrize("dim", [2, 3])
def test_random_generators_span_the_traceless_space(dim):
    """Many random generators give a complete Hermitian traceless basis."""
    rng = np.random.default_rng(dim)
    generators = [
        qutip.Qobj(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
        for _ in range(3 * dim * dim)
    ]
    basis = orthonormal_hs_local_basis({"a": generators})["a"]
    check_basis(basis, dim * dim - 1)
    assert len(basis) == dim * dim - 1
