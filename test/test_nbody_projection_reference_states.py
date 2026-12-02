"""n-body projection relative to reference states that are not product states.

The projection of an operator that is a product (or a sum of products) only
depends on the states of the single sites of the reference state. So, the
projection relative to a state is the projection relative to the product of
its single site marginals, and that is what these tests check.
"""

import pytest

from qalma import build_system
from qalma.operators.states import GibbsDensityOperator, ProductDensityOperator
from qalma.projections import n_body_projection
from qalma.projections.nbody import (
    _project_product_operator_combinatorial,
    _project_product_operator_recursive,
    project_operator_to_n_body,
)


@pytest.fixture(name="chain", scope="module")
def fixture_chain():
    """A chain of four sites, an exact Gibbs state, and its marginals."""
    system = build_system("open chain lattice", "spin", L=4, J=1.0)
    sites = tuple(system.sites)
    sx = [system.site_operator(f"Sx@{site}") for site in sites]
    sz = [system.site_operator(f"Sz@{site}") for site in sites]
    hamiltonian = sum(
        (sx[i] * sx[i + 1] + 0.7 * sz[i] * sz[i + 1] for i in range(3)),
        0.4 * (sz[0] + sz[1] + sz[2] + sz[3]),
    )
    sigma = GibbsDensityOperator(0.8 * hamiltonian)
    marginals = ProductDensityOperator(
        {site: sigma.partial_trace(frozenset({site})).to_qutip() for site in sites},
        system=system,
    )
    operators = {
        "product": sx[0] * sz[1] * sx[2] * sz[3],
        "sum of products": sx[0] * sz[1] * sx[2] + 0.5 * sz[0] * sx[2] * sz[3],
    }
    return sigma, marginals, operators


PROJECTIONS = {
    "n_body_projection": n_body_projection,
    "project_operator_to_n_body": project_operator_to_n_body,
}


@pytest.mark.parametrize("projection_name", list(PROJECTIONS))
@pytest.mark.parametrize("operator_name", ["product", "sum of products"])
@pytest.mark.parametrize("n_max", [1, 2, 3])
def test_projection_relative_to_non_product_state(
    chain, operator_name, n_max, projection_name
):
    """The projection relative to a state is the one relative to its marginals.

    Before, ``n_max=2`` of a product operator failed with an ``AttributeError``
    if the reference state was not a product state.
    """
    sigma, marginals, operators = chain
    operator = operators[operator_name]
    projection = PROJECTIONS[projection_name]
    result = projection(operator, n_max, sigma)
    expected = projection(operator, n_max, marginals)
    assert (result - expected).norm() < 1.0e-12


@pytest.mark.parametrize("n_max", [1, 2, 3])
def test_product_projections_relative_to_non_product_state(chain, n_max):
    """Both product operator implementations accept a non-product state."""
    sigma, marginals, operators = chain
    operator = operators["product"]
    expected = _project_product_operator_combinatorial(operator, n_max, marginals)
    for implementation in (
        _project_product_operator_combinatorial,
        _project_product_operator_recursive,
    ):
        result = implementation(operator, n_max, sigma)
        assert (result - expected).norm() < 1.0e-12
