"""Averages of quadratic forms in product states."""

import numpy as np
import pytest
import qutip

from qalma import build_system
from qalma.meanfield.variational import compute_t_score, compute_variance
from qalma.operators import (
    LocalOperator,
    OneBodyOperator,
    QuadraticFormOperator,
    ScalarOperator,
)
from qalma.operators.states import GibbsProductDensityOperator, ProductDensityOperator

SIZE = 4


def _random_hermitian(rng):
    a = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    return (a + a.conj().T) / 2


def _one_body(rng, system, sites):
    return OneBodyOperator(
        tuple(
            LocalOperator(s, qutip.Qobj(_random_hermitian(rng)), system) for s in sites
        ),
        system,
    )


def _setup(seed, with_linear=True):
    rng = np.random.default_rng(seed)
    system = build_system("chain lattice", "spin", L=SIZE)
    sites = sorted(system.sites)
    # modes with different supports, including a one-site one
    basis = (
        _one_body(rng, system, sites),
        _one_body(rng, system, sites[1:]),
        _one_body(rng, system, sites[::2]),
        LocalOperator(sites[0], system.sites[sites[0]]["operators"]["Sz"], system),
    )
    linear = None
    if with_linear:
        linear = _one_body(rng, system, sites) + ScalarOperator(0.7, system)
    qform = QuadraticFormOperator(basis, (-1.3, 0.4, 2.0, -0.5), system, linear)
    local_states = {}
    for site in sites:
        rho = (-qutip.Qobj(_random_hermitian(rng))).expm()
        local_states[site] = rho / rho.tr()
    return system, qform, ProductDensityOperator(local_states, system=system)


def _dense(operator, system):
    return operator.to_qutip(tuple(sorted(system.sites))).full()


def _dense_moments(operator, state_matrix):
    mean = np.trace(state_matrix @ operator)
    return mean, (np.trace(state_matrix @ operator @ operator) - mean**2).real


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("with_linear", [False, True])
def test_expect_and_variance_match_dense(seed, with_linear):
    """The fast paths agree with the dense computation."""
    system, qform, state = _setup(seed, with_linear)
    op = _dense(qform, system)
    rho = _dense(state, system)

    np.testing.assert_allclose(state.expect(qform), np.trace(rho @ op), atol=1e-10)
    f_hat = op + _dense(state.logm(), system)
    var_f = _dense_moments(f_hat, rho)[1]
    np.testing.assert_allclose(compute_variance(state, qform), var_f, atol=1e-9)


def test_expect_and_score_do_not_expand_the_squares(monkeypatch):
    """Neither the average nor the score expands the quadratic form."""
    system, qform, state = _setup(3)
    expanded = qform.as_sum_of_products()
    expected = state.expect(expanded)
    score = compute_t_score(state, expanded)

    def fail(*args, **kwargs):
        raise AssertionError("the quadratic form was expanded")

    monkeypatch.setattr(QuadraticFormOperator, "as_sum_of_products", fail)
    np.testing.assert_allclose(state.expect(qform), expected, atol=1e-10)
    np.testing.assert_allclose(compute_t_score(state, qform), score, rtol=1e-8)


def test_gibbs_product_state():
    """Gibbs product states give the same values as product states."""
    system, qform, _ = _setup(4)
    generator = _one_body(np.random.default_rng(5), system, sorted(system.sites))
    gibbs = GibbsProductDensityOperator(generator)
    product = gibbs.to_product_state()
    rho = _dense(product, system)
    f_hat = _dense(qform, system) + _dense(gibbs.logm(), system)

    np.testing.assert_allclose(gibbs.expect(qform), product.expect(qform), atol=1e-10)
    var_f = _dense_moments(f_hat, rho)[1]
    np.testing.assert_allclose(compute_variance(gibbs, qform), var_f, atol=1e-9)


def test_offset_falls_back_to_the_expansion():
    """With a remainder term the generic evaluation is used."""
    system, qform, state = _setup(6)
    sz = [system.site_operator("Sz", s) for s in sorted(system.sites)]
    with_offset = QuadraticFormOperator(
        qform.basis,
        qform.weights,
        system,
        qform.linear_term,
        sz[0] * sz[1] * sz[2],
    )
    op = _dense(with_offset, system)
    rho = _dense(state, system)

    np.testing.assert_allclose(state.expect(with_offset), np.trace(rho @ op))
    f_hat = op + _dense(state.logm(), system)
    var_f = _dense_moments(f_hat, rho)[1]
    np.testing.assert_allclose(compute_variance(state, with_offset), var_f)
