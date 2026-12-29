"""Tests for the default entry point ``variational_mfa``."""

import numpy as np
import pytest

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


def test_variational_quadratic_mfa_system_is_optional():
    """``system`` is the second argument and only matters for QuTiP operators."""
    from qalma.meanfield import variational_quadratic_mfa
    from qalma.model import build_spin_chain

    system = build_spin_chain(4)
    k_op = 0.5 * system.global_operator("Hamiltonian")
    default = variational_quadratic_mfa(k_op, numfields=2)
    by_position = variational_quadratic_mfa(k_op, system, numfields=2)
    other = build_spin_chain(2)
    ignored = variational_quadratic_mfa(k_op, other, numfields=2)
    from_qutip = variational_quadratic_mfa(
        k_op.to_qutip(tuple(system.sites)), system, numfields=2
    )
    for sigma in (by_position, ignored, from_qutip):
        assert sigma.system is system
        assert compute_free_energy(sigma, k_op) == pytest.approx(
            compute_free_energy(default, k_op)
        )
