"""Tests of ``BlockDensityOperator.join_states``."""

import numpy as np
import pytest
import qutip

from qalma.model import build_spin_chain
from qalma.operators.states.block import BlockDensityOperator

SYSTEM = build_spin_chain(4)
SITES_A = ("1[0]", "1[1]")
SITES_B = ("1[2]", "1[3]")
SUBSYSTEM_A = SYSTEM.subsystem(frozenset(SITES_A))
SUBSYSTEM_B = SYSTEM.subsystem(frozenset(SITES_B))


def _block_state(sites, system, polarization=0.0):
    """A state of two spins, polarized along z, with the given polarization."""
    local = qutip.qeye(2) / 2 + polarization * qutip.sigmaz() / 2
    qutip_state = qutip.tensor(local, local)
    return BlockDensityOperator(
        qutip_state, system, {s: i for i, s in enumerate(sites)}
    )


STATE_A = _block_state(SITES_A, SUBSYSTEM_A, 0.4)
STATE_B = _block_state(SITES_B, SUBSYSTEM_B, -0.2)


def test_join_states_of_disjoint_systems():
    """The joined state is the tensor product of the states."""
    joined = STATE_A.join_states(STATE_B)
    assert isinstance(joined, BlockDensityOperator)
    assert set(joined.acts_over()) == set(SITES_A) | set(SITES_B)
    assert abs(joined.tr() - 1.0) < 1e-12

    dense = joined.to_qutip(SITES_A + SITES_B).full()
    expected = np.kron(
        STATE_A.to_qutip(SITES_A).full(), STATE_B.to_qutip(SITES_B).full()
    )
    assert np.allclose(dense, expected, atol=1e-12)


def test_join_states_expectation_values_factorize():
    """The expectation value of a product of local observables factorizes."""
    joined = STATE_A.join_states(STATE_B)
    sz_a = SYSTEM.site_operator("Sz", SITES_A[0])
    sz_b = SYSTEM.site_operator("Sz", SITES_B[1])
    expected = STATE_A.expect(sz_a) * STATE_B.expect(sz_b)
    assert abs(joined.expect(sz_a * sz_b) - expected) < 1e-12
    assert abs(expected) > 1e-3, "the check would be trivial"


def test_join_states_multiplies_prefactors():
    """The prefactors of the two states are multiplied."""
    scaled_a = STATE_A.join_states(3.0)
    scaled_b = STATE_B.join_states(0.5)
    joined = scaled_a.join_states(scaled_b)
    assert abs(scaled_a.prefactor - 3.0) < 1e-12
    assert abs(joined.prefactor - 1.5) < 1e-12


@pytest.mark.parametrize("factor", [2, 2.5, 0.0])
def test_join_states_with_a_non_negative_number(factor):
    """Joining with a real number rescales the state."""
    result = STATE_A.join_states(factor)
    assert isinstance(result, BlockDensityOperator)
    assert set(result.acts_over()) == set(SITES_A)
    assert abs(result.prefactor - factor) < 1e-12


def test_join_states_with_a_negative_number_fails():
    """A state cannot be multiplied by a negative number."""
    with pytest.raises(ValueError):
        STATE_A.join_states(-1.0)


def test_join_states_with_a_complex_number_fails():
    """A state cannot be multiplied by a complex number."""
    with pytest.raises(ValueError, match="not a positive number"):
        STATE_A.join_states(1j)


def test_join_states_with_overlapping_systems_fails():
    """The systems of the states must be disjoint."""
    with pytest.raises(ValueError, match="overlap"):
        STATE_A.join_states(STATE_A)


def test_join_states_with_something_that_is_not_a_state_fails():
    """The operand must be a number or a state."""
    with pytest.raises(ValueError):
        STATE_A.join_states(object())
