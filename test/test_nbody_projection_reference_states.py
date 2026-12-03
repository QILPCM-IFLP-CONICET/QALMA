"""n-body projection relative to reference states that are not product states.

The projection only depends on the states of the single sites of the
reference state. So, the projection relative to a state is the projection
relative to the product of its single site marginals, and that is what these
tests check, for sums of products and for dense blocks.
"""

import pytest

from qalma import build_system
from qalma.operators.quadratic import QuadraticFormOperator
from qalma.operators.states import GibbsDensityOperator, ProductDensityOperator
from qalma.projections import n_body_projection, project_operator_to_n_body
from qalma.projections.nbody import _project_product_operator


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
    product = sx[0] * sz[1] * sx[2] * sz[3]
    operators = {
        "product": product,
        "sum of products": sx[0] * sz[1] * sx[2] + 0.5 * sz[0] * sx[2] * sz[3],
        "dense block": product.to_qutip_operator()
        + (sz[0] * sx[1] * sz[2]).to_qutip_operator(),
    }
    return system, sigma, marginals, operators


@pytest.mark.parametrize("operator_name", ["product", "sum of products", "dense block"])
@pytest.mark.parametrize("n_max", [1, 2, 3])
def test_projection_relative_to_non_product_state(chain, operator_name, n_max):
    """The projection relative to a state is the one relative to its marginals.

    Before, ``n_max=2`` of a product operator, and any ``n_max`` of a dense
    block, failed with an ``AttributeError`` if the reference state was not a
    product state.
    """
    _, sigma, marginals, operators = chain
    operator = operators[operator_name]
    result = n_body_projection(operator, n_max, sigma)
    expected = n_body_projection(operator, n_max, marginals)
    assert (result - expected).norm() < 1.0e-12


@pytest.mark.parametrize("n_max", [1, 2, 3])
def test_product_projection_relative_to_marginals(chain, n_max):
    """The product implementation, with the marginals, gives the projection."""
    _, sigma, marginals, operators = chain
    operator = operators["product"]
    expected = _project_product_operator(operator, n_max, marginals)
    result = n_body_projection(operator, n_max, sigma)
    assert (result - expected).norm() < 1.0e-12


def test_quadratic_form_offset_is_projected(chain):
    """The two-body projection of a quadratic form projects its offset.

    Before, the quadratic form was rebuilt with the offset untouched.
    """
    system, _, marginals, operators = chain
    sites = tuple(system.sites)
    sx = [system.site_operator(f"Sx@{site}") for site in sites]
    offset = operators["product"]
    quadratic = QuadraticFormOperator((sx[0] + sx[1],), (1.0,), system, None, offset)
    result = n_body_projection(quadratic, 2, marginals)
    assert result.offset.n_body_sector() <= 2
    expected = n_body_projection(quadratic.as_sum_of_products(), 2, marginals)
    assert (result.as_sum_of_products() - expected).norm() < 1.0e-12


def test_project_operator_to_n_body_is_deprecated(chain):
    """The old entry point warns, and gives the result of ``n_body_projection``."""
    _, _, marginals, operators = chain
    operator = operators["sum of products"]
    with pytest.warns(DeprecationWarning):
        result = project_operator_to_n_body(operator, 2, marginals)
    expected = n_body_projection(operator, 2, marginals)
    assert (result - expected).norm() < 1.0e-12
