"""Tests for the default entry point ``variational_mfa``."""

import numpy as np

from qalma.meanfield import compute_free_energy, variational_mfa
from qalma.model import build_system
from qalma.operators.states import ProductDensityOperator


def _setup():
    system = build_system("chain lattice", "spin", L=4)
    k = 4.0 * system.global_operator("Hamiltonian")
    return system, k


def test_variational_mfa_beats_mixed_state_and_uses_k_system():
    system, k = _setup()
    sigma = variational_mfa(k, numfields=3)
    mixed = ProductDensityOperator({}, system=system)
    assert compute_free_energy(sigma, k) < compute_free_energy(mixed, k)


def test_variational_mfa_is_reproducible_by_default():
    _, k = _setup()
    f1 = compute_free_energy(variational_mfa(k, numfields=3), k)
    f2 = compute_free_energy(variational_mfa(k, numfields=3), k)
    assert np.isclose(f1, f2, atol=1e-12)


def test_variational_mfa_never_worse_than_mixed_state():
    system = build_system("chain lattice", "spin", L=4)
    k = 0.5 * system.global_operator("Hamiltonian")
    sigma = variational_mfa(k, numfields=3)
    mixed = ProductDensityOperator({}, system=system)
    assert compute_free_energy(sigma, k) <= compute_free_energy(mixed, k) + 1e-12
