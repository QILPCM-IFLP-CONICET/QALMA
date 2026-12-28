"""DMRG of a Hamiltonian with complex terms: the skyrmion model of the AF
triangular lattice.

The model is the spin-1/2 Heisenberg antiferromagnet on the triangular lattice
with in-plane Dzyaloshinskii-Moriya interaction (DMI) in a perpendicular field,
as in Eq. (2) of I. Corte, F. Holik, L. Rebón and F. A. Gómez Albarracín,
"Quantum skyrmions in the antiferromagnetic triangular lattice",
`arXiv:2601.18737 <https://arxiv.org/abs/2601.18737>`_ (2026):

.. math::

    H = \\sum_{\\langle r, r'\\rangle} [J\\, S_r\\cdot S_{r'}
        + D_{r',r}\\cdot (S_r \\times S_{r'})] - B \\sum_r S^z_r,
    \\qquad D_{r',r} = D\\, \\hat z\\times(r'-r)/|r'-r|.

The paper computes the ground state with DMRG on lattices of 12 x 12 to
20 x 20 sites. Here, the DMI makes the Hamiltonian complex (it has ``S^y``),
and the scalar chirality of the elementary triangles involves three sites, so
the test checks the DMRG of ``qalma.mps`` and the contraction of three-site
operators against exact diagonalization on an open 3 x 3 lattice.
"""

import numpy as np
import pytest

from qalma import build_system
from qalma.mps import MPSGSOperator

J_EXCHANGE = 1.0
D_DMI = 0.8  # D/J used in the paper
SIZE = 3
# A low field (helical phase), the field of the three-sublattice skyrmion
# textures of the paper, and a field above the intermediate phases. Not B = 0:
# with an odd number of spins and time-reversal symmetry, the ground state is a
# Kramers doublet, and ``MPSGSOperator`` assumes a non-degenerate one.
FIELDS = (0.5, 1.76, 5.0)

_HEIGHT = np.sqrt(3) / 2
# Nearest-neighbor displacements, in the coordinates (i, j) of the lattice
# vectors a1 = (1, 0) and a2 = (1/2, sqrt(3)/2).
_BONDS = ((1, 0), (0, 1), (1, -1))


def _position(i, j):
    return np.array([i + 0.5 * j, _HEIGHT * j])


def _model(size, field):
    """Hamiltonian of the paper and a function that returns the spin operators."""
    system = build_system("open triangular lattice", "spin", L=size)

    def spin(component, i, j):
        return system.site_operator(f"S{component}", f"1[{i}, {j}]")

    hamiltonian = 0
    for j in range(size):
        for i in range(size):
            hamiltonian = hamiltonian - field * spin("z", i, j)
            for di, dj in _BONDS:
                k, m = i + di, j + dj
                if not (0 <= k < size and 0 <= m < size):
                    continue
                dx, dy = _position(k, m) - _position(i, j)
                norm = np.hypot(dx, dy)
                s_r = {c: spin(c, i, j) for c in "xyz"}
                s_rp = {c: spin(c, k, m) for c in "xyz"}
                # Components x and y of S_r x S_r'
                cross_x = s_r["y"] * s_rp["z"] - s_r["z"] * s_rp["y"]
                cross_y = s_r["z"] * s_rp["x"] - s_r["x"] * s_rp["z"]
                hamiltonian = hamiltonian + J_EXCHANGE * sum(
                    s_r[c] * s_rp[c] for c in "xyz"
                )
                # D_{r',r} = D z x (r' - r) / |r' - r| = D (-dy, dx, 0) / |d|
                hamiltonian = (
                    hamiltonian + D_DMI * (-dy * cross_x + dx * cross_y) / norm
                )
    return system, hamiltonian, spin


def _triangles(size):
    """Elementary triangles, with the sites in counterclockwise order."""
    for j in range(size - 1):
        for i in range(size - 1):
            yield (i, j), (i + 1, j), (i, j + 1)
            yield (i + 1, j), (i + 1, j + 1), (i, j + 1)


def _scalar_chirality(spin, size):
    """Sum over the triangles of S_i . (S_j x S_k), divided by pi."""
    total = 0
    for site_i, site_j, site_k in _triangles(size):
        for a, b, c in (("x", "y", "z"), ("y", "z", "x"), ("z", "x", "y")):
            total = total + spin(a, *site_i) * (
                spin(b, *site_j) * spin(c, *site_k)
                - spin(c, *site_j) * spin(b, *site_k)
            )
    return total / np.pi


@pytest.mark.parametrize("field", FIELDS)
def test_dmrg_with_dmi_matches_exact_diagonalization(field):
    system, hamiltonian, spin = _model(SIZE, field)
    h_dense = hamiltonian.to_qutip().full()
    assert np.allclose(h_dense, h_dense.conj().T)
    # The DMI is what makes the Hamiltonian complex.
    assert np.abs(h_dense.imag).max() > 0.1

    energies, vectors = np.linalg.eigh(h_dense)
    psi = vectors[:, 0]

    state = MPSGSOperator(hamiltonian, chi_max=64)
    assert state.energy == pytest.approx(energies[0], abs=1e-8)

    chirality = _scalar_chirality(spin, SIZE)
    exact = np.vdot(psi, chirality.to_qutip().full() @ psi).real
    assert state.expect(chirality).real == pytest.approx(exact, abs=1e-6)

    magnetization = sum(spin("z", i, j) for j in range(SIZE) for i in range(SIZE))
    exact = np.vdot(psi, magnetization.to_qutip().full() @ psi).real
    assert state.expect(magnetization).real == pytest.approx(exact, abs=1e-6)
