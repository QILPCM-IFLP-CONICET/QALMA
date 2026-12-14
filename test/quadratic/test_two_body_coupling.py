"""Direct projection of two-site blocks on the local bases."""

import numpy as np
import pytest
import qutip

from qalma import build_system
from qalma.meanfield.rpa import RPAGibbsDensityOperator, rpa_structure
from qalma.operators import LocalOperator, ProductOperator
from qalma.operators.block import BlockOperator
from qalma.operators.quadratic import build, build_quadratic_form_from_operator
from qalma.operators.states import ProductDensityOperator

SIZE = 4


def _random(rng, dim):
    a = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    return (a + a.conj().T) / 2


def _operator(model, seed):
    """All-to-all blocks and products, local and scalar terms."""
    rng = np.random.default_rng(seed)
    system = build_system("chain lattice", model, L=SIZE, Nmax=2)
    sites = sorted(system.sites)
    dim = system.dimensions[sites[0]]
    terms = [
        LocalOperator(s, qutip.Qobj(_random(rng, dim)), system) for s in sites[::2]
    ]
    for i, first in enumerate(sites):
        for second in sites[i + 1 :]:
            matrix = qutip.Qobj(_random(rng, dim**2), dims=[[dim, dim], [dim, dim]])
            terms.append(BlockOperator(matrix, system, names={second: 0, first: 1}))
    factors = {s: qutip.Qobj(_random(rng, dim)) for s in sites[:2]}
    terms.append(ProductOperator(factors, 0.3, system))
    states = {}
    for site in sites:
        rho = (-qutip.Qobj(_random(rng, dim))).expm()
        states[site] = rho / rho.tr()
    sigma = ProductDensityOperator(states, system=system)
    return system, (sum(terms) + 0.7).simplify(), sigma


def _dense(operator, system):
    return operator.to_qutip(tuple(sorted(system.sites))).full()


@pytest.mark.parametrize("model", ["spin", "boson Hubbard"])
@pytest.mark.parametrize("with_reference", [False, True])
def test_quadratic_form_represents_the_operator(model, with_reference):
    """The quadratic form is equal to the original operator."""
    system, operator, sigma = _operator(model, 1)
    qform = build_quadratic_form_from_operator(
        operator, isherm=True, sigma_ref=sigma if with_reference else None
    )
    assert qform.offset is None
    np.testing.assert_allclose(
        _dense(qform, system), _dense(operator, system), atol=1e-9
    )
    if with_reference:
        for generator in qform.basis:
            np.testing.assert_allclose(sigma.expect(generator), 0, atol=1e-10)


@pytest.mark.parametrize("model", ["spin", "boson Hubbard"])
def test_rpa_agrees_with_the_term_by_term_route(model, monkeypatch):
    """The RPA of a Gibbs state does not depend on how the data are collected."""
    system, operator, sigma = _operator(model, 2)
    sites = frozenset(sorted(system.sites)[:2])
    k = operator * 0.05

    def results():
        rho = RPAGibbsDensityOperator(k, meanfield=sigma)
        free_energy = rho.rpa_free_energy().total
        return free_energy, rho.partial_trace(sites).to_qutip().full()

    direct = results()
    monkeypatch.setattr(build, "two_body_data", lambda *args: None)
    monkeypatch.setattr(rpa_structure, "two_body_data", lambda *args: None)
    reference = results()
    np.testing.assert_allclose(direct[0], reference[0], rtol=1e-9)
    np.testing.assert_allclose(direct[1], reference[1], atol=1e-9)


def test_only_the_coupled_directions_enter_the_basis():
    """An Ising coupling uses just Sz on each coupled site."""
    system = build_system("chain lattice", "spin", L=SIZE)
    sites = sorted(system.sites)
    sz = [system.site_operator("Sz", s) for s in sites]
    operator = (sz[0] * sz[1] + 2 * sz[0] * sz[2]).simplify()
    local_basis, matrix, positions, _, _ = build.coupling_data(operator, None)
    assert [len(local_basis[s]) for s in sorted(local_basis)] == [1, 1, 1]
    assert list(positions) == sites[:3]
    np.testing.assert_allclose(
        np.abs(matrix), np.array([[0, 0.5, 1], [0.5, 0, 0], [1, 0, 0]]), atol=1e-12
    )
