"""Basic unit test."""

from test.helper import (
    FULL_TEST_CASES,
    SMINUS_A,
    SPLUS_A,
    SX_A,
    SY_A,
    SZ_B,
    check_operator_equality,
)

import numpy as np
import pytest

from qalma.operators.functions import (
    compute_dagger,
    hermitian_and_antihermitian_parts,
)


@pytest.mark.parametrize(["name"], [(name,) for name in FULL_TEST_CASES])
def test_hermitian_part(name):
    """Test for the function that checks if the operator is equivalent to 0."""
    operator = FULL_TEST_CASES[name]
    if operator is None:
        return
    h_part = operator.hermitian_part()
    assert h_part is not None, f"{type(operator)} produced None"
    explicit = (operator + operator.dag()) * 0.5
    assert h_part.isherm, "hermitian part should be hermitian..."
    assert check_operator_equality(h_part, explicit, tolerance=1e-8)
    assert check_operator_equality(h_part.to_qutip(), explicit.to_qutip())


@pytest.mark.parametrize(
    ["number", "expected"],
    [
        (2, 2),
        (2.5, 2.5),
        (3 + 0j, 3.0),
        (1 + 2j, 1 - 2j),
        (-1j, 1j),
        (np.float64(0.5), 0.5),
        (np.complex128(1 + 2j), 1 - 2j),
    ],
)
def test_compute_dagger_numbers(number, expected):
    """The adjoint of a number is its complex conjugate."""
    assert compute_dagger(number) == expected


@pytest.mark.parametrize("number", [2.5, 3 + 0j])
def test_compute_dagger_real_numbers_are_real(number):
    """A number with null imaginary part is returned as a real number."""
    assert not isinstance(compute_dagger(number), complex)


def test_compute_dagger_operators():
    """For operators, ``compute_dagger`` is ``Operator.dag``."""
    assert check_operator_equality(compute_dagger(SPLUS_A), SMINUS_A)
    for operator in (SX_A, SPLUS_A, SX_A + 1j * SY_A, SX_A * SZ_B * 2j):
        assert check_operator_equality(compute_dagger(operator), operator.dag())


@pytest.mark.parametrize(["name"], [(name,) for name in FULL_TEST_CASES])
def test_hermitian_and_antihermitian_parts(name):
    """``Q = A + i B``, with ``A`` and ``B`` hermitian."""
    operator = FULL_TEST_CASES[name]
    if operator is None:
        return
    herm, antiherm = hermitian_and_antihermitian_parts(operator)
    assert herm.isherm and antiherm.isherm
    assert check_operator_equality(herm + 1j * antiherm, operator, tolerance=1e-8)
