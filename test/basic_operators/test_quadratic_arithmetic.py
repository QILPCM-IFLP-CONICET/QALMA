"""Arithmetic of ``QuadraticFormOperator`` against the dense reference."""

import numpy as np
import pytest
import qutip

from qalma.operators.quadratic import QuadraticFormOperator

from ..helper import (
    FULL_TEST_CASES,
    HAMILTONIAN,
    build_quadratic_form_from_operator,
    check_operator_equality,
)

QUADRATIC = build_quadratic_form_from_operator(HAMILTONIAN)
DENSE = QUADRATIC.to_qutip()
IDENTITY = qutip.qeye(DENSE.dims[0])
NUMBERS = [0, 2, 2.5, 1j, np.float64(1.5), np.complex128(1 + 1j)]
OTHERS = {
    name: op
    for name, op in FULL_TEST_CASES.items()
    if op is not None and op.to_qutip().dims == DENSE.dims
}


def _equal(result, reference):
    return check_operator_equality(result, reference, 1e-8)


@pytest.mark.parametrize("value", NUMBERS)
def test_quadratic_plus_number(value):
    """``Q + c`` and ``c + Q``."""
    assert _equal(QUADRATIC + value, DENSE + value * IDENTITY)
    assert _equal(value + QUADRATIC, DENSE + value * IDENTITY)


@pytest.mark.parametrize("value", NUMBERS)
def test_quadratic_times_number(value):
    """``Q * c`` and ``c * Q``."""
    assert _equal(QUADRATIC * value, value * DENSE)
    assert _equal(value * QUADRATIC, value * DENSE)


def test_quadratic_plus_quadratic():
    """Sum of two quadratic forms stays a quadratic form."""
    result = QUADRATIC + QUADRATIC
    assert isinstance(result, QuadraticFormOperator)
    assert _equal(result, 2 * DENSE)
    assert _equal(QUADRATIC - QUADRATIC, 0 * DENSE)


def test_negative_keeps_structure():
    """``-Q`` is a quadratic form."""
    result = -QUADRATIC
    assert isinstance(result, QuadraticFormOperator)
    assert _equal(result, -DENSE)


@pytest.mark.parametrize("name", list(OTHERS))
def test_quadratic_with_operators(name):
    """Sums, differences and products with every kind of operator."""
    other = OTHERS[name]
    dense_other = other.to_qutip()
    assert _equal(QUADRATIC + other, DENSE + dense_other)
    assert _equal(other + QUADRATIC, DENSE + dense_other)
    assert _equal(QUADRATIC - other, DENSE - dense_other)
    assert _equal(QUADRATIC * other, DENSE * dense_other)
    assert _equal(other * QUADRATIC, dense_other * DENSE)
