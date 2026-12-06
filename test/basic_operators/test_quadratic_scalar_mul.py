"""Multiplication of a ``QuadraticFormOperator`` by numbers."""

import pytest

from qalma.operators import ScalarOperator

from ..helper import (
    HAMILTONIAN,
    build_quadratic_form_from_operator,
    check_operator_equality,
)

QUADRATIC = build_quadratic_form_from_operator(HAMILTONIAN)
DENSE = HAMILTONIAN.to_qutip()


@pytest.mark.parametrize("factor", [2, 2.5, -1j, 1 + 2j])
def test_number_times_quadratic_form(factor):
    """``c * Q`` and ``Q * c`` agree with the dense matrix ``c * Q``."""
    assert check_operator_equality(factor * QUADRATIC, factor * DENSE, 1e-8)
    assert check_operator_equality(QUADRATIC * factor, factor * DENSE, 1e-8)


@pytest.mark.parametrize("factor", [2.5, -1j])
def test_scalar_operator_times_quadratic_form(factor):
    """Same as above for a ``ScalarOperator`` factor."""
    scalar = ScalarOperator(factor, QUADRATIC.system)
    assert check_operator_equality(scalar * QUADRATIC, factor * DENSE, 1e-8)
    assert check_operator_equality(QUADRATIC * scalar, factor * DENSE, 1e-8)
