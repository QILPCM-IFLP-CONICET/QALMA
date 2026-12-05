"""Commutators of terms that involve a ``BlockOperator``.

The result must be the one of ``a * b - b * a``, but each operand has to be
extended to the union of the blocks only once.
"""

from test.helper import SITES, SX_A, SY_B, SYSTEM, SZ_A, SZ_B, SZ_C, check_equality

import numpy as np
import pytest
import qutip

from qalma.operators import BlockOperator
from qalma.operators.functions import commutators
from qalma.operators.functions.commutators import _term_commutator

RNG = np.random.default_rng(20261205)


def random_block(sites, prefactor=1.0):
    """A random (non Hermitian) operator over ``sites``."""
    dims = [SYSTEM.dimensions[site] for site in sites]
    size = int(np.prod(dims))
    matrix = RNG.normal(size=(size, size)) + 1j * RNG.normal(size=(size, size))
    return BlockOperator(
        qutip.Qobj(matrix, dims=[dims, dims]),
        SYSTEM,
        names={site: pos for pos, site in enumerate(sites)},
        prefactor=prefactor,
    )


A, B, C = SITES[0], SITES[1], SITES[2]

CASES = {
    "same sites": (random_block([A, B]), random_block([A, B], 0.5 - 2j)),
    "same sites, other order": (random_block([A, B]), random_block([B, A])),
    "overlapping": (random_block([A, B]), random_block([B, C], 2.0)),
    "contained": (random_block([A, B, C]), random_block([C, A])),
    "disjoint": (random_block([A]), random_block([C, B])),
    "block and local": (random_block([A, B]), SZ_C),
    "local and block": (SX_A, random_block([B, A], 1j)),
    "block and product": (random_block([B, C]), SZ_A * SZ_B),
    "product and block": (SZ_A * SY_B, random_block([A, C])),
}


@pytest.mark.parametrize("name", list(CASES))
def test_commutator_of_a_block_is_the_one_of_the_products(name):
    """The shared extension gives the same operator as the two products."""
    op_1, op_2 = CASES[name]
    result = _term_commutator(op_1, op_2)
    expected = op_1 * op_2 - op_2 * op_1
    assert isinstance(result, BlockOperator)
    assert check_equality(result, expected, 1e-10)


@pytest.mark.parametrize("name", ["overlapping", "disjoint", "block and local"])
def test_each_operand_is_extended_only_once(name, monkeypatch):
    """Two extensions (one per operand), instead of the four of the products."""
    op_1, op_2 = CASES[name]
    original = BlockOperator.to_qutip
    calls = []

    def counting(self, block=None):
        calls.append(block)
        return original(self, block)

    monkeypatch.setattr(BlockOperator, "to_qutip", counting)
    _term_commutator(op_1, op_2)
    assert len(calls) <= 2


def test_terms_that_are_not_blocks_use_the_products(monkeypatch):
    """Two local operators do not go through the block path."""

    def forbidden(op_1, op_2):
        raise AssertionError("the block path must not be used")

    monkeypatch.setattr(commutators, "_block_commutator", forbidden)
    assert check_equality(
        _term_commutator(SX_A, SZ_A), SX_A * SZ_A - SZ_A * SX_A, 1e-12
    )


def test_commutator_of_sums_with_blocks():
    """The public function agrees with the products term by term."""
    op_1 = random_block([A, B]) + SZ_C
    op_2 = random_block([B, C]) + SX_A
    result = commutators.commutator(op_1, op_2)
    expected = (op_1 * op_2 - op_2 * op_1).simplify()
    assert check_equality(result, expected, 1e-9)
