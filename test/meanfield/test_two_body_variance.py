"""Variance of one and two-body operators in product states."""

import numpy as np
import pytest
import qutip

from qalma import build_system
from qalma.meanfield.variational import _two_body_variance, compute_variance
from qalma.operators import LocalOperator, ProductOperator
from qalma.operators.block import BlockOperator
from qalma.operators.states import ProductDensityOperator

SIZE = 4


def _random(rng, dim, hermitian=True):
    a = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    return (a + a.conj().T) / 2 if hermitian else a


@pytest.mark.parametrize("model", ["spin", "boson Hubbard"])
@pytest.mark.parametrize("hermitian", [True, False])
def test_two_body_variance_matches_dense(model, hermitian):
    """All-to-all blocks, products and local terms, against dense matrices."""
    rng = np.random.default_rng(7)
    system = build_system("chain lattice", model, L=SIZE, Nmax=2)
    sites = sorted(system.sites)
    dim = system.dimensions[sites[0]]

    def qobj(size=dim):
        return qutip.Qobj(_random(rng, size, hermitian))

    terms = [LocalOperator(s, qobj(), system) for s in sites]
    for i, first in enumerate(sites):
        for second in sites[i + 1 :]:
            matrix = qutip.Qobj(
                _random(rng, dim**2, hermitian), dims=[[dim, dim], [dim, dim]]
            )
            # site order of the block opposite to the lexicographical one
            terms.append(BlockOperator(matrix, system, names={second: 0, first: 1}))
            # a second term on the same pair
            terms.append(ProductOperator({first: qobj(), second: qobj()}, 0.5, system))
    operator = sum(terms)

    states = {}
    for site in sites:
        rho = (-qutip.Qobj(_random(rng, dim))).expm()
        states[site] = rho / rho.tr()
    sigma = ProductDensityOperator(states, system=system)

    block = tuple(sites)
    rho_full = sigma.to_qutip(block).full()
    f_hat = operator.to_qutip(block).full() + sigma.logm().to_qutip(block).full()
    mean = np.trace(rho_full @ f_hat)
    expected = (np.trace(rho_full @ f_hat @ f_hat) - mean**2).real

    np.testing.assert_allclose(compute_variance(sigma, operator), expected)


def test_three_body_terms_are_not_handled():
    """With three-body terms the generic algorithm is used."""
    system = build_system("chain lattice", "spin", L=SIZE)
    sites = sorted(system.sites)
    sz = [system.site_operator("Sz", s) for s in sites]
    sigma = ProductDensityOperator({}, system=system)
    assert _two_body_variance(sigma, [sz[0] * sz[1] * sz[2]]) is None
    np.testing.assert_allclose(compute_variance(sigma, sz[0] * sz[1] * sz[2]), 1 / 64)
