"""Normalization of ``MixtureDensityOperator``.

The weights of the terms of a mixture are relative: the state is
``sum_k w_k rho_k / sum_k w_k``, with unit trace, whatever the sum of the
weights. ``to_qutip`` and ``expect`` must agree on that.
"""

import numpy as np
import pytest

from qalma.operators.states import MixtureDensityOperator

from ..helper import FULL_TEST_CASES, SX_A, SZ_B

NAMES = ["z semipolarized", "x semipolarized", "first full polarized", "gibbs_sz"]
WEIGHTS = [(1.0, 1.0), (2.0, 3.0), (0.25, 0.25), (3.0, 1.0)]


def _mixture(name_1, name_2, w_1, w_2):
    state_1, state_2 = FULL_TEST_CASES[name_1], FULL_TEST_CASES[name_2]
    result = w_1 * state_1 + w_2 * state_2
    assert isinstance(result, MixtureDensityOperator)
    return result, state_1, state_2


@pytest.mark.parametrize("weights", WEIGHTS)
@pytest.mark.parametrize("names", [(NAMES[0], NAMES[1]), (NAMES[2], NAMES[3])])
def test_mixture_to_qutip_has_unit_trace(names, weights):
    """The dense matrix is ``(w1 rho1 + w2 rho2) / (w1 + w2)``."""
    mixture, state_1, state_2 = _mixture(*names, *weights)
    w_1, w_2 = weights
    dense = mixture.to_qutip()
    expected = (w_1 * state_1.to_qutip() + w_2 * state_2.to_qutip()) / (w_1 + w_2)
    assert abs(dense.tr() - 1) < 1e-9
    assert (dense - expected).norm() < 1e-9
    # and agrees with the explicit matrix representation
    assert (mixture.to_qutip_operator().to_qutip() - dense).norm() < 1e-9


@pytest.mark.parametrize("weights", WEIGHTS)
def test_mixture_expect_is_consistent_with_to_qutip(weights):
    """``expect`` is the average with the normalized dense matrix."""
    mixture, _, _ = _mixture(NAMES[0], NAMES[1], *weights)
    dense = mixture.to_qutip()
    for observable in (SX_A, SZ_B, SX_A * SZ_B):
        reference = (observable.to_qutip() * dense).tr()
        assert abs(mixture.expect(observable) - reference) < 1e-9


def test_mixture_of_the_same_state():
    """``rho + rho`` represents ``rho``."""
    state = FULL_TEST_CASES["z semipolarized"]
    mixture = state + state
    assert abs(mixture.to_qutip().tr() - 1) < 1e-9
    assert (mixture.to_qutip() - state.to_qutip()).norm() < 1e-9
    assert abs(mixture.expect(SX_A) - state.expect(SX_A)) < 1e-9


def test_rescaled_mixture_is_the_same_state():
    """Multiplying a mixture by a positive number does not change the state."""
    mixture, _, _ = _mixture(NAMES[0], NAMES[1], 2.0, 3.0)
    rescaled = mixture * 0.5
    assert (rescaled.to_qutip() - mixture.to_qutip()).norm() < 1e-9
    assert abs(rescaled.expect(SX_A) - mixture.expect(SX_A)) < 1e-9


def test_partial_trace_of_a_mixture():
    """The reduced mixture is the partial trace of the normalized matrix."""
    mixture, _, _ = _mixture(NAMES[0], NAMES[1], 2.0, 3.0)
    sites = frozenset({SX_A.site})
    reduced = mixture.partial_trace(sites)
    dense = mixture.to_qutip()
    names = tuple(sorted(mixture.system.sites))
    position = names.index(SX_A.site)
    assert np.allclose(
        reduced.to_qutip().full(), dense.ptrace([position]).full(), atol=1e-9
    )
