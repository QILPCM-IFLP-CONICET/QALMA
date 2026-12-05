"""Operators converted to Qutip with the same block are compatible.

If the block contains the sites where the operators act, the Qutip objects of
several operators have the same dimensions and represent the same sites in the
same order, so they can be added and multiplied.
"""

import itertools

import numpy as np
import pytest
import qutip

from qalma import build_system
from qalma.operators import BlockOperator, ScalarOperator

SPIN_X = qutip.sigmax() / 2
IDENTITY = qutip.qeye(2)
TOLERANCE = 1.0e-10


@pytest.fixture(name="chain", scope="module")
def fixture_chain():
    """A chain of six sites, its sites, and operators on them."""
    system = build_system("open chain lattice", "spin", L=6, J=1.0)
    sites = tuple(system.sites)
    sx = {site: system.site_operator(f"Sx@{site}") for site in sites}
    sz = {site: system.site_operator(f"Sz@{site}") for site in sites}
    rng = np.random.default_rng(3)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    # The names of the sites in the order opposite to the one of the block
    # of the tests, so that the block operator must reorder its factors.
    dense = BlockOperator(
        qutip.Qobj(matrix + matrix.conj().T, dims=[[2, 2], [2, 2]]),
        names={sites[2]: 0, sites[1]: 1},
        system=system,
    )
    operators = {
        "local": sx[sites[1]],
        "local, other site": sz[sites[3]],
        "product": sx[sites[2]] * sz[sites[3]],
        "sum": sx[sites[1]] + sz[sites[2]],
        "dense block": dense,
        "scalar": ScalarOperator(2.5, system),
    }
    return system, sites, sx, operators


def same(left, right):
    """Equal Qutip objects, with the same dimensions."""
    return left.dims == right.dims and (left - right).norm() < TOLERANCE


BLOCKS = {
    "ordered": (1, 2, 3),
    "permuted": (3, 1, 2),
    "with an unused site": (0, 1, 2, 3),
}


@pytest.mark.parametrize("block_name", list(BLOCKS))
def test_operators_of_the_same_block_are_compatible(chain, block_name):
    """Sum and product of the Qutip objects are the Qutip objects of the sum and product."""
    _, sites, _, operators = chain
    block = tuple(sites[i] for i in BLOCKS[block_name])
    converted = {name: op.to_qutip(block) for name, op in operators.items()}
    for name, qobj in converted.items():
        assert qobj.dims == [[2] * len(block)] * 2, name
    for (name_a, op_a), (name_b, op_b) in itertools.product(
        operators.items(), repeat=2
    ):
        qa, qb = converted[name_a], converted[name_b]
        assert same(qa + qb, (op_a + op_b).to_qutip(block)), (name_a, name_b)
        assert same(qa * qb, (op_a * op_b).to_qutip(block)), (name_a, name_b)


def test_the_factors_follow_the_order_of_the_block(chain):
    """The site of a local operator is at its position in the block."""
    _, sites, sx, _ = chain
    block = (sites[3], sites[1], sites[2])
    expected = qutip.tensor(IDENTITY, SPIN_X, IDENTITY)
    assert same(sx[sites[1]].to_qutip(block), expected)


def test_local_operators_of_different_sites_in_the_block(chain):
    """Two local operators on different sites of the block act on both."""
    _, sites, sx, _ = chain
    block = (sites[1], sites[2])
    op_a, op_b = sx[sites[1]].to_qutip(block), sx[sites[2]].to_qutip(block)
    assert same(op_a * op_b, qutip.tensor(SPIN_X, SPIN_X))
    assert same(
        op_a + op_b, qutip.tensor(SPIN_X, IDENTITY) + qutip.tensor(IDENTITY, SPIN_X)
    )


def test_the_block_is_a_minimum(chain):
    """The result covers the block and also the sites where the operator acts."""
    _, sites, _, operators = chain
    block = (sites[0],)
    for name, op in operators.items():
        support = set(op.acts_over())
        covered = len(block) + len(support - set(block))
        assert len(op.to_qutip(block).dims[0]) == covered, name


def test_an_empty_block_gives_the_support(chain):
    """With an empty block, the operator is defined over the sites where it acts."""
    _, _, _, operators = chain
    for name, op in operators.items():
        qobj = op.to_qutip(())
        if name == "scalar":
            continue  # a number, or a Qobj without sites
        assert len(qobj.dims[0]) == len(op.acts_over()), name
