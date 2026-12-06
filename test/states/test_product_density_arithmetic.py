"""Multiplication of ``ProductDensityOperator`` by numbers and by other states."""

import numpy as np
import pytest

from qalma.operators import ProductOperator
from qalma.operators.states import MixtureDensityOperator, ProductDensityOperator

from ..helper import FULL_TEST_CASES

STATE_NAMES = [
    "fully mixed",
    "z semipolarized",
    "x semipolarized",
    "first full polarized",
]
STATES = {name: FULL_TEST_CASES[name] for name in STATE_NAMES}


def _factors(state):
    return {site: np.array(op) for site, op in state.site_factors.items()}


@pytest.mark.parametrize("name", STATE_NAMES)
@pytest.mark.parametrize(
    "factor", [1, 2, 3, 2.5, np.int64(3), np.float64(1.5), 2 + 0j, np.complex128(2)]
)
def test_positive_real_factor_keeps_the_state(name, factor):
    """``c * rho`` and ``rho * c`` are states with weight ``c``, for any real type."""
    state = STATES[name]
    for result in (factor * state, state * factor):
        assert isinstance(result, ProductDensityOperator)
        assert result.prefactor == pytest.approx(factor.real)
        assert (result.to_qutip() - state.to_qutip()).norm() < 1e-12


@pytest.mark.parametrize("name", STATE_NAMES)
@pytest.mark.parametrize("factor", [-1, -2.5, 1j, 1 + 2j])
def test_negative_or_complex_factor_gives_an_operator(name, factor):
    """The result is a regular operator, equal to ``c * rho``."""
    state = STATES[name]
    dense = state.to_qutip()
    for result in (factor * state, state * factor):
        assert isinstance(result, ProductOperator)
        assert not isinstance(result, ProductDensityOperator)
        assert (result.to_qutip() - factor * dense).norm() < 1e-12


@pytest.mark.parametrize("name", STATE_NAMES)
def test_integer_weights_make_a_mixture(name):
    """``2 * rho_1 + 3 * rho_2`` is a normalized mixture, as with floats."""
    state_1, state_2 = STATES[name], STATES["fully mixed"]
    for weights in ((2, 3), (2.0, 3.0)):
        mixture = weights[0] * state_1 + weights[1] * state_2
        assert isinstance(mixture, MixtureDensityOperator)
        expected = (2 * state_1.to_qutip() + 3 * state_2.to_qutip()) / 5
        assert abs(mixture.to_qutip().tr() - 1) < 1e-12
        assert (mixture.to_qutip() - expected).norm() < 1e-12


@pytest.mark.parametrize("name_1", STATE_NAMES)
@pytest.mark.parametrize("name_2", STATE_NAMES)
def test_product_of_states(name_1, name_2):
    """``rho_1 * rho_2`` is the matrix product, and does not modify the states."""
    state_1, state_2 = STATES[name_1], STATES[name_2]
    before = (_factors(state_1), _factors(state_2))
    result = state_1 * state_2
    expected = state_1.to_qutip() * state_2.to_qutip()
    assert (result.to_qutip() - expected).norm() < 1e-12
    for state, factors in zip((state_1, state_2), before):
        assert state.site_factors.keys() == factors.keys()
        for site, array in factors.items():
            assert np.array_equal(np.array(state.site_factors[site]), array)


def test_product_of_a_state_with_itself_repeatedly():
    """Repeating the product gives always the same result (no accumulated changes)."""
    state = STATES["x semipolarized"]
    first = (state * state).to_qutip()
    for _ in range(3):
        assert ((state * state).to_qutip() - first).norm() < 1e-12
