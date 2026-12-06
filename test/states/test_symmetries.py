"""Test functions that implement the mean field approximation."""

from test.helper import (
    GLOBAL_IDENTITY,
    HAMILTONIAN,
    SITES,
    SX_A,
    SX_TOTAL,
    SY_A,
    SY_TOTAL,
    SYSTEM,
    SZ_A,
    SZ_TOTAL,
    TEST_CASES_STATES,
    check_equality,
    check_operator_equality,
)

import numpy as np
import pytest
import qutip

from qalma.operators.states import ProductDensityOperator
from qalma.projections.symmetries import (
    project_conserved_quantity,
    project_parity_like,
    project_time_reversal,
)
from qalma.settings import QALMA_TOLERANCE

TEST_STATES = {}

TEST_STATES.update(
    {
        name: TEST_CASES_STATES[name]
        for name in (
            "z semipolarized",
            "x semipolarized",
            "mixture of first and second partially polarized",
        )
    }
)


def test_parity_projection():
    observables = {
        "identity": GLOBAL_IDENTITY,
        "sx_A": SX_A,
        "sz_A": SZ_A,
        "sx_total": SX_TOTAL,
        "sy_total": SY_TOTAL,
        "sz_total": SZ_TOTAL,
        "hamiltonian": HAMILTONIAN,
    }

    for state_name, state in TEST_STATES.items():
        pre_averages = state.expect(observables)
        projected_state = project_parity_like(state, "Parity")
        expected_averages = pre_averages.copy()
        expected_averages["sx_total"] = 0.0
        expected_averages["sy_total"] = 0.0
        expected_averages["sx_A"] = 0.0
        projected_averages = projected_state.expect(observables)
        assert check_equality(projected_averages, expected_averages)

        projected_state = project_parity_like(state, "ParityX")
        expected_averages = pre_averages.copy()
        expected_averages["sz_total"] = 0.0
        expected_averages["sy_total"] = 0.0
        expected_averages["sz_A"] = 0.0
        projected_averages = projected_state.expect(observables)
        assert check_equality(projected_averages, expected_averages)

        projected_state = project_conserved_quantity(state, "Sx")
        assert check_operator_equality(
            SX_TOTAL * projected_state, projected_state * SX_TOTAL, 1e-6
        )
        expected_averages = pre_averages.copy()
        expected_averages["sz_total"] = 0.0
        expected_averages["sy_total"] = 0.0
        expected_averages["sz_A"] = 0.0
        projected_averages = projected_state.expect(observables)

        projected_state = project_conserved_quantity(state, "Sz")
        assert check_operator_equality(
            SZ_TOTAL * projected_state, projected_state * SZ_TOTAL, 1e-6
        )
        expected_averages = pre_averages.copy()
        expected_averages["sx_total"] = 0.0
        expected_averages["sy_total"] = 0.0
        expected_averages["sx_A"] = 0.0
        projected_averages = projected_state.expect(observables)


@pytest.mark.parametrize("name", list(TEST_CASES_STATES))
def test_symmetry_compatibility(name):
    state = TEST_CASES_STATES[name]
    symmetries = getattr(state, "symmetry_projections", None)
    if not symmetries:
        return
    state_qutip = state.to_qutip_operator()
    assert check_operator_equality(state, state_qutip, QALMA_TOLERANCE)
    for symm in symmetries:
        print("checking ", symm, "on", name)
        assert check_operator_equality(symm(state), state_qutip, QALMA_TOLERANCE)


def _sy_polarized_state():
    """A product state with complex density matrices (polarized along y)."""
    local = 0.5 * qutip.qeye(2) + 0.25 * qutip.sigmay()
    return ProductDensityOperator({site: local for site in SITES}, 1.0, system=SYSTEM)


TIME_REVERSAL_STATES = {
    "z semipolarized": TEST_CASES_STATES["z semipolarized"],
    "x semipolarized": TEST_CASES_STATES["x semipolarized"],
    "gibbs_sz": TEST_CASES_STATES["gibbs_sz"],
    "y polarized": _sy_polarized_state(),
}


@pytest.mark.parametrize("name", list(TIME_REVERSAL_STATES))
def test_time_reversal_projection_is_the_real_part(name):
    """The projected state is ``Re(rho)``: real, hermitian and with unit trace."""
    state = TIME_REVERSAL_STATES[name]
    projected = project_time_reversal(state)
    dense = projected.to_qutip().full()
    expected = np.real(state.to_qutip().full())
    assert np.allclose(dense, expected, atol=1e-10)
    assert np.allclose(dense.imag, 0.0)
    assert np.allclose(dense, dense.conj().T)
    assert abs(projected.tr() - 1.0) < 1e-10


@pytest.mark.parametrize("name", list(TIME_REVERSAL_STATES))
def test_time_reversal_projection_is_idempotent(name):
    """Projecting twice is the same as projecting once."""
    once = project_time_reversal(TIME_REVERSAL_STATES[name])
    twice = project_time_reversal(once)
    assert np.allclose(once.to_qutip().full(), twice.to_qutip().full(), atol=1e-10)


@pytest.mark.parametrize("name", ["z semipolarized", "x semipolarized", "gibbs_sz"])
def test_time_reversal_projection_keeps_real_states(name):
    """States that are already time-reversal invariant are not changed."""
    state = TIME_REVERSAL_STATES[name]
    projected = project_time_reversal(state)
    assert np.allclose(projected.to_qutip().full(), state.to_qutip().full(), atol=1e-10)


def test_time_reversal_projection_removes_the_y_polarization():
    """``Sy`` is odd under time reversal, while ``Sx`` and ``Sz`` are even."""
    state = TIME_REVERSAL_STATES["y polarized"]
    projected = project_time_reversal(state)
    assert abs((state * SY_A).tr()) > 0.1
    assert abs((projected * SY_A).tr()) < 1e-10
    assert abs((projected * SX_A).tr() - (state * SX_A).tr()) < 1e-10
    assert abs((projected * SZ_A).tr() - (state * SZ_A).tr()) < 1e-10
