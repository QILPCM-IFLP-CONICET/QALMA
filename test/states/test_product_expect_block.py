"""Expectation value of BlockOperators in product states (fast path)."""

import numpy as np
import pytest
import qutip

from qalma import graph_from_alps_xml, model_from_alps_xml
from qalma.model import SystemDescriptor
from qalma.operators.block import BlockOperator
from qalma.operators.states import ProductDensityOperator
from qalma.operators.states.basic import DensityOperatorMixin


def _system(length=5):
    graph = graph_from_alps_xml(name="open chain lattice", parms={"L": length, "a": 1})
    return SystemDescriptor(graph, model_from_alps_xml(name="spin"), {"Jz": 1.0})


def _random_product_state(system, seed):
    rng = np.random.default_rng(seed)
    local = {}
    for name in system.sites:
        dim = system.dimensions[name]
        mat = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        rho = mat @ mat.conj().T
        local[name] = qutip.Qobj(rho / np.trace(rho).real)
    return ProductDensityOperator(local, system=system)


@pytest.mark.parametrize("num_sites", [1, 2, 3])
@pytest.mark.parametrize("permute", [False, True])
def test_block_expectation_matches_generic_path(num_sites, permute):
    system = _system()
    state = _random_product_state(system, seed=num_sites)
    rng = np.random.default_rng(10 + num_sites)
    sites = sorted(system.sites)[1 : 1 + num_sites]
    dim = 2**num_sites
    mat = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    qobj = qutip.Qobj(mat, dims=[[2] * num_sites, [2] * num_sites])
    # The order of the sites in the tensor product needs not follow the names
    order = list(reversed(sites)) if permute else sites
    block = BlockOperator(
        qobj, system, names={name: pos for pos, name in enumerate(order)}, prefactor=0.7
    )
    reference = DensityOperatorMixin.expect(state, block)
    assert state.expect(block) == pytest.approx(reference, abs=1e-12)


def test_block_expectation_in_sums():
    """Sums of blocks, as in a Hamiltonian, are evaluated term by term."""
    graph = graph_from_alps_xml(name="open chain lattice", parms={"L": 5, "a": 1})
    system = SystemDescriptor(
        graph, model_from_alps_xml(name="spin"), {"Jz": 1.0, "Jxy": 0.6, "h": 0.4}
    )
    state = _random_product_state(system, seed=3)
    ham = system.global_operator("Hamiltonian")
    reference = DensityOperatorMixin.expect(state, ham)
    assert state.expect(ham) == pytest.approx(reference, abs=1e-12)
