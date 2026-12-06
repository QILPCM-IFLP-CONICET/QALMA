"""Tests of the implementations of the commutator and the anticommutator."""

from test.helper import (
    HAMILTONIAN,
    SMINUS_A,
    SPLUS_A,
    SX_A,
    SX_B,
    SX_TOTAL,
    SY_A,
    SY_B,
    SYSTEM,
    SZ_A,
    SZ_B,
    SZ_TOTAL,
)

import pytest

from qalma.operators import ScalarOperator
from qalma.operators.functions import anticommutator, commutator
from qalma.operators.functions.commutators import (
    anticommutator_qalma,
    anticommutator_qalma_serial,
    commutator_qalma,
    commutator_qalma_serial,
)

PAIRS = {
    "same site, anticommuting": (SX_A, SY_A),
    "same site, equal": (SX_A, SX_A),
    "different sites": (SX_A, SZ_B),
    "product and local": (SX_A * SX_B, SY_A),
    "two products overlapping in one site": (SX_A * SX_B, SY_B * SZ_A),
    "sum and local": (SX_TOTAL, SZ_A),
    "one-body sum and sum": (SZ_TOTAL, SX_A * SX_B + SY_A * SY_B),
    "hamiltonian and total sz": (HAMILTONIAN, SZ_TOTAL),
    "hamiltonian and local": (HAMILTONIAN, SY_B),
    "scalar and local": (ScalarOperator(2.0, SYSTEM), SX_A),
    "non hermitian": (SX_A + 1j * SY_A, SZ_A * SX_B),
}

COMMUTATORS = {
    "commutator_qalma": commutator_qalma,
    "commutator_qalma_serial": commutator_qalma_serial,
    "commutator": commutator,
}
ANTICOMMUTATORS = {
    "anticommutator_qalma": anticommutator_qalma,
    "anticommutator_qalma_serial": anticommutator_qalma_serial,
    "anticommutator": anticommutator,
}


def distance(op_1, op_2):
    """Norm of the difference between the dense matrices of two operators."""
    return (op_1.to_qutip() - op_2.to_qutip()).norm()


@pytest.mark.parametrize("pair_name", list(PAIRS))
@pytest.mark.parametrize("function_name", list(COMMUTATORS))
def test_commutator_matches_dense_reference(function_name, pair_name):
    """Every implementation gives ``[A, B] = A B - B A``."""
    op_1, op_2 = PAIRS[pair_name]
    result = COMMUTATORS[function_name](op_1, op_2)
    expected = op_1.to_qutip() * op_2.to_qutip() - op_2.to_qutip() * op_1.to_qutip()
    assert (result.to_qutip() - expected).norm() < 1e-10


@pytest.mark.parametrize("pair_name", list(PAIRS))
@pytest.mark.parametrize("function_name", list(ANTICOMMUTATORS))
def test_anticommutator_matches_dense_reference(function_name, pair_name):
    """Every implementation gives ``{A, B} = A B + B A``."""
    op_1, op_2 = PAIRS[pair_name]
    result = ANTICOMMUTATORS[function_name](op_1, op_2)
    expected = op_1.to_qutip() * op_2.to_qutip() + op_2.to_qutip() * op_1.to_qutip()
    assert (result.to_qutip() - expected).norm() < 1e-10


@pytest.mark.parametrize("pair_name", list(PAIRS))
def test_commutator_and_anticommutator_symmetries(pair_name):
    """``[A, B] = -[B, A]`` and ``{A, B} = {B, A}``."""
    op_1, op_2 = PAIRS[pair_name]
    assert distance(commutator_qalma(op_1, op_2), -commutator_qalma(op_2, op_1)) < 1e-10
    assert (
        distance(anticommutator_qalma(op_1, op_2), anticommutator_qalma(op_2, op_1))
        < 1e-10
    )


def test_commutator_of_operators_with_disjoint_support_is_zero():
    """Local operators on different sites commute."""
    for function in (commutator_qalma, commutator_qalma_serial):
        assert distance(function(SX_A, SZ_B), SX_A * 0) < 1e-12


def test_commutators_of_spin_operators():
    """``[Sz, S+] = S+``, ``[Sz, S-] = -S-`` and ``[S+, S-] = 2 Sz``."""
    for function in (commutator_qalma, commutator_qalma_serial):
        assert distance(function(SZ_A, SPLUS_A), SPLUS_A) < 1e-12
        assert distance(function(SZ_A, SMINUS_A), -SMINUS_A) < 1e-12
        assert distance(function(SPLUS_A, SMINUS_A), 2 * SZ_A) < 1e-12


def test_anticommutators_of_spin_one_half_operators():
    """``{Sx, Sy} = 0`` and ``{S+, S-} = 1`` for spins 1/2."""
    identity = ScalarOperator(1.0, SYSTEM)
    for function in (anticommutator_qalma, anticommutator_qalma_serial):
        assert distance(function(SX_A, SY_A), SX_A * 0) < 1e-12
        assert distance(function(SPLUS_A, SMINUS_A), identity) < 1e-12


def test_anticommutator_with_scalar():
    """``{c, A} = 2 c A`` for a scalar ``c``."""
    scalar = ScalarOperator(3.0, SYSTEM)
    for function in (anticommutator_qalma, anticommutator_qalma_serial):
        assert distance(function(scalar, SX_A), SX_A * 6.0) < 1e-12
        assert distance(function(SX_A, scalar), SX_A * 6.0) < 1e-12
