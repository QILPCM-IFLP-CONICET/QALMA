"""Lattice sums of the Coulomb and dipolar kernels."""

import numpy as np
import pytest

from qalma._ewald import EwaldSummation

SKEW = np.array([[3.0, 0.0, 0.0], [1.0, 2.5, 0.0], [0.5, 0.7, 4.0]])


def _retuned(ewald, alpha):
    """The same sums with another splitting parameter."""
    other = EwaldSummation(ewald.periods, ewald.surface)
    other.alpha = alpha
    other._real_cut = 6.0 / alpha  # pylint: disable=protected-access
    lengths = np.linalg.norm(ewald.periods, axis=1)
    other._shifts = other._real_shifts(lengths)  # pylint: disable=protected-access
    other._kvecs, other._kweights = (
        other._reciprocal()
    )  # pylint: disable=protected-access
    return other


@pytest.mark.parametrize("surface", ["tinfoil", "vacuum"])
def test_independent_of_the_splitting(surface):
    ewald = EwaldSummation(SKEW, surface)
    delta = np.array([0.3, 0.4, 0.5])
    phi, tensor = ewald.pair(delta)
    self_phi, self_tensor = ewald.self_image()
    other = _retuned(ewald, 1.4 * ewald.alpha)
    phi2, tensor2 = other.pair(delta)
    self_phi2, self_tensor2 = other.self_image()
    assert np.isclose(phi, phi2, atol=1e-10)
    assert np.allclose(tensor, tensor2, atol=1e-10)
    assert np.isclose(self_phi, self_phi2, atol=1e-10)
    assert np.allclose(self_tensor, self_tensor2, atol=1e-10)


def test_periodicity_and_parity():
    ewald = EwaldSummation(SKEW)
    delta = np.array([0.3, 0.4, 0.5])
    phi, tensor = ewald.pair(delta)
    phi_shift, tensor_shift = ewald.pair(delta + SKEW[1] - 2 * SKEW[2])
    phi_neg, tensor_neg = ewald.pair(-delta)
    assert np.isclose(phi, phi_shift) and np.allclose(tensor, tensor_shift)
    assert np.isclose(phi, phi_neg) and np.allclose(tensor, tensor_neg)
    assert np.allclose(tensor, tensor.T)


def test_tensor_is_the_hessian_of_the_potential():
    ewald = EwaldSummation(SKEW)
    delta, step = np.array([0.31, 0.22, 0.47]), 1e-4
    tensor = ewald.pair(delta)[1]
    eye = np.eye(3)
    for a in range(3):
        for b in range(3):
            ea, eb = step * eye[a], step * eye[b]
            numeric = (
                ewald.pair(delta + ea + eb)[0]
                - ewald.pair(delta + ea - eb)[0]
                - ewald.pair(delta - ea + eb)[0]
                + ewald.pair(delta - ea - eb)[0]
            ) / (4 * step**2)
            assert np.isclose(numeric, tensor[a, b], atol=1e-5)


def test_traces_and_surface_term():
    delta = np.array([0.3, 0.4, 0.5])
    tinfoil, vacuum = (EwaldSummation(SKEW, s) for s in ("tinfoil", "vacuum"))
    volume = tinfoil.volume
    assert np.isclose(np.trace(tinfoil.pair(delta)[1]), 4 * np.pi / volume)
    assert np.isclose(np.trace(vacuum.pair(delta)[1]), 0, atol=1e-10)
    difference = tinfoil.pair(delta)[1] - vacuum.pair(delta)[1]
    assert np.allclose(difference, 4 * np.pi / (3 * volume) * np.eye(3))


def test_vacuum_tensor_against_the_spherical_sum():
    ewald = EwaldSummation(2.0 * np.eye(3), "vacuum")
    delta = np.array([0.3, 0.5, 0.2])
    grid = np.arange(-40, 41)
    shifts = 2.0 * np.array(np.meshgrid(grid, grid, grid)).reshape(3, -1).T
    points = delta + shifts
    dist = np.linalg.norm(points, axis=1)
    points, dist = points[dist < 60], dist[dist < 60]
    direct = 3 * np.einsum("k,ka,kb->ab", dist**-5, points, points)
    direct -= np.eye(3) * (dist**-3).sum()
    assert np.allclose(ewald.pair(delta)[1], direct, atol=2e-4)


def test_invalid_cells():
    with pytest.raises(NotImplementedError, match="three"):
        EwaldSummation(np.eye(3)[:2])
    with pytest.raises(ValueError, match="independent"):
        EwaldSummation(np.array([[1.0, 0, 0], [2.0, 0, 0], [0, 0, 1.0]]))
    with pytest.raises(ValueError, match="surface"):
        EwaldSummation(np.eye(3), "periodic")
    with pytest.raises(ValueError, match="same place"):
        EwaldSummation(np.eye(3)).pair(np.zeros(3))
