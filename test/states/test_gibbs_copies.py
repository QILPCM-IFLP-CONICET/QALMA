"""Copies of ``GibbsDensityOperator`` made by arithmetic operations.

The generator of a Gibbs state is normalized lazily, the first time that the
dense matrix is needed. The states that result from adding a state to itself
or from multiplying it by a number must be correct whether or not the original
was already normalized. As for the other states with a single term, ``to_qutip``
gives the normalized matrix and the weight is kept in ``prefactor``.
"""

import numpy as np
import pytest

from qalma.operators.states import GibbsDensityOperator

from ..helper import HAMILTONIAN


def _fresh_state():
    """A Gibbs state whose generator was never normalized."""
    state = GibbsDensityOperator(HAMILTONIAN)
    assert not state.normalized
    return state


def _reference():
    """Dense normalized ``exp(-H)``, and ``log Z``."""
    rho = (-HAMILTONIAN.to_qutip()).expm()
    z_value = rho.tr().real
    return rho / z_value, np.log(z_value)


def _distance(op_1, op_2):
    return (op_1 - op_2).norm()


@pytest.mark.parametrize("normalize_first", [False, True])
@pytest.mark.parametrize(
    ["label", "build", "factor"],
    [
        ("x + x", lambda x: x + x, 2),
        ("x * 2.0", lambda x: x * 2.0, 2),
        ("2.0 * x", lambda x: 2.0 * x, 2),
        ("x * 0.25", lambda x: x * 0.25, 0.25),
        ("0.25 * x", lambda x: 0.25 * x, 0.25),
        ("x * 3", lambda x: x * 3, 3),
    ],
)
def test_copy_is_normalized(label, build, factor, normalize_first):
    """The copy is the normalized state, with or without a previous normalization."""
    rho, _ = _reference()
    state = _fresh_state()
    if normalize_first:
        state.normalize()
    result = build(state)
    assert isinstance(result, GibbsDensityOperator), label
    assert result.prefactor == pytest.approx(factor), label
    assert _distance(result.to_qutip(), rho) < 1e-9, label
    # The original is not modified by the operation
    assert _distance(state.to_qutip(), rho) < 1e-9, label


@pytest.mark.parametrize("normalize_first", [False, True])
def test_copy_keeps_free_energy(normalize_first):
    """The copy reports the free energy ``-log Z`` of the original."""
    _, log_z = _reference()
    state = _fresh_state()
    if normalize_first:
        state.normalize()
    for result in (state + state, state * 2.0, 2.0 * state):
        assert result.free_energy == pytest.approx(-log_z, abs=1e-9)


def test_copy_of_a_copy():
    """Chained operations keep the normalization."""
    rho, _ = _reference()
    state = _fresh_state()
    chained = ((state + state) * 2.0) * 0.5
    assert chained.prefactor == pytest.approx(2.0)
    assert _distance(chained.to_qutip(), rho) < 1e-9


class _Tagged(GibbsDensityOperator):
    """A subclass of the Gibbs state, with a cache that survives the copies."""

    tag = "tagged"


def test_subclasses_inherit_the_arithmetic():
    """The arithmetic of the Gibbs state is registered for each subclass."""
    state = _Tagged(HAMILTONIAN)
    for result in (2.0 * state, state * 2.0, state / 4.0, state * 3, state + state):
        assert isinstance(result, _Tagged)
    assert (2.0 * state).prefactor == 2.0
    assert (state / 4.0).prefactor == 0.25


def test_copies_share_the_generator_and_the_caches():
    """``_with_prefactor`` is a shallow copy: the generator and the caches are shared."""
    state = _Tagged(HAMILTONIAN)
    state.to_qutip()  # fills the dense cache
    copy = 3.0 * state
    assert copy.k is state.k
    assert copy.tag == "tagged"
    assert copy.free_energy == pytest.approx(state.free_energy)
    assert copy._dense_cache is state._dense_cache  # pylint: disable=protected-access
    assert copy.prefactor == 3.0
    assert state.prefactor == 1.0


def test_division_by_a_number_keeps_the_type_and_the_free_energy():
    """The division by a positive number rescales the prefactor of the same type."""
    state = GibbsDensityOperator(HAMILTONIAN)
    free_energy = state.free_energy
    half = state / 2
    assert type(half) is GibbsDensityOperator
    assert half.prefactor == 0.5
    assert half.free_energy == pytest.approx(free_energy)
