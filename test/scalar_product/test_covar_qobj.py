"""The covariance scalar product accepts ``qutip.Qobj`` operands.

With a ``Qobj`` operand the product is evaluated with dense matrices.
"""

import itertools
from test.helper import (
    HAMILTONIAN,
    SMINUS_A,
    SPLUS_A,
    SX_A,
    SY_B,
    SYSTEM,
    SZ_A,
    TEST_CASES_STATES,
)

import numpy as np
import pytest
import qutip

from qalma.scalarprod import fetch_covar_scalar_product

STATE_NAMES = (
    "x semipolarized",
    "first full polarized",
    "mixture of first and second partially polarized",
    "gibbs_sz",
    "gibbs_H",
    "mixture",
)

OPERATORS = {
    "s+": SPLUS_A,
    "s-": SMINUS_A,
    "sx": SX_A,
    "sz sy": (SZ_A * SY_B).simplify(),
    "hamiltonian": HAMILTONIAN,
}

PAIRS = list(itertools.product(OPERATORS, repeat=2))


def _qutip(op):
    """The ``Qobj`` of ``op`` over all the sites, in the order of the system."""
    return op.to_qutip(tuple(SYSTEM.sites))


def _reference(sigma, op1, op2):
    """``1/2 Tr(sigma {op1^dag, op2})`` from the dense matrices."""
    rho = _qutip(sigma)
    a_dag = _qutip(op1).dag()
    b = _qutip(op2)
    return 0.5 * (rho * (a_dag * b + b * a_dag)).tr()


@pytest.mark.parametrize("state_name", STATE_NAMES)
@pytest.mark.parametrize("name_1,name_2", PAIRS)
def test_qobj_operands_match_operators(state_name, name_1, name_2):
    sigma = TEST_CASES_STATES[state_name]
    scalar_product = fetch_covar_scalar_product(sigma)
    op1, op2 = OPERATORS[name_1], OPERATORS[name_2]
    expected = scalar_product(op1, op2)
    result = scalar_product(_qutip(op1), _qutip(op2))
    assert abs(result - expected) < 1e-10
    assert abs(result - _reference(sigma, op1, op2)) < 1e-10


@pytest.mark.parametrize("state_name", STATE_NAMES)
def test_qobj_mixed_with_operator(state_name):
    """One operand can be a ``Qobj`` and the other a qalma operator."""
    sigma = TEST_CASES_STATES[state_name]
    scalar_product = fetch_covar_scalar_product(sigma)
    expected = scalar_product(SPLUS_A, HAMILTONIAN)
    assert abs(scalar_product(_qutip(SPLUS_A), HAMILTONIAN) - expected) < 1e-10
    assert abs(scalar_product(SPLUS_A, _qutip(HAMILTONIAN)) - expected) < 1e-10


@pytest.mark.parametrize("state_name", STATE_NAMES)
def test_qobj_norm_is_real_and_positive(state_name):
    """``<A, A>`` for the same ``Qobj`` is a (real) norm squared."""
    sigma = TEST_CASES_STATES[state_name]
    scalar_product = fetch_covar_scalar_product(sigma)
    qobj = _qutip(SPLUS_A)
    value = scalar_product(qobj, qobj)
    assert abs(np.imag(value)) < 1e-12
    assert np.real(value) > 0
    assert abs(value - scalar_product(SPLUS_A, SPLUS_A)) < 1e-10


def test_qobj_with_wrong_dimensions_raises():
    scalar_product = fetch_covar_scalar_product(TEST_CASES_STATES["x semipolarized"])
    local = SX_A.to_qutip((SX_A.site,))
    assert local.dims == [[2], [2]]
    with pytest.raises(ValueError, match="do not match"):
        scalar_product(local, local)
    with pytest.raises(ValueError, match="do not match"):
        scalar_product(qutip.qeye(3), qutip.qeye(3))
