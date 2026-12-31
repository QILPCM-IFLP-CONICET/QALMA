"""The variational mean field must not depend on the random start of the optimizer.

The optimizer starts from random fields. The self-consistent loop that follows
has to converge, whatever the start: with too few steps the free energy of the
mean field, and the RPA built on it, changed from one call to the next.
"""

import logging

import numpy as np
import pytest

from qalma.meanfield import variational_quadratic_mfa
from qalma.meanfield.rpa import RPAGibbsDensityOperator, rpa_free_energy
from qalma.meanfield.variational import compute_free_energy
from qalma.model import build_spin_chain
from qalma.settings import DEFAULT_MAX_SELF_CONSISTENT_STEPS


def _generator(length: int, field: float, beta: float):
    system = build_spin_chain(length, field=field)
    return beta * system.global_operator("Hamiltonian")


def _mean_field_free_energy(generator, seed: int, **kwargs) -> float:
    np.random.seed(seed)
    sigma = variational_quadratic_mfa(generator, **kwargs)
    return float(np.real(compute_free_energy(sigma, generator)))


def test_default_limit_covers_the_states_close_to_an_instability():
    """About 200 steps are needed there: the default has to leave room."""
    assert DEFAULT_MAX_SELF_CONSISTENT_STEPS >= 500


@pytest.mark.parametrize("length, field, beta", [(6, 1.5, 2.0), (4, 0.5, 2.0)])
def test_mean_field_free_energy_does_not_depend_on_the_seed(length, field, beta):
    """Every random start reaches the same, converged, mean field."""
    generator = _generator(length, field, beta)
    values = [_mean_field_free_energy(generator, seed) for seed in range(6)]
    assert max(values) - min(values) < 1e-10


def test_default_reaches_the_converged_mean_field_close_to_an_instability():
    """The default limit gives the mean field that a much longer loop gives."""
    generator = _generator(6, 0.5, 2.0)
    default = _mean_field_free_energy(generator, 0)
    reference = _mean_field_free_energy(generator, 0, max_self_consistent_steps=5000)
    assert default == pytest.approx(reference, abs=1e-10)


def test_mean_field_converges_without_warning(caplog):
    """The loop reaches the tolerance, so it does not log a convergence failure."""
    generator = _generator(6, 1.5, 2.0)
    with caplog.at_level(logging.WARNING):
        _mean_field_free_energy(generator, 0)
    assert "failed to converge" not in caplog.text


# The model sits close to the instability of the mean field on purpose: it is
# where the dependence on the seed is largest. The RPA warns about it.
@pytest.mark.filterwarnings("ignore:The RPA is close to an instability")
def test_rpa_free_energy_does_not_depend_on_the_seed():
    """The RPA was built on a mean field that changed between calls."""
    generator = _generator(6, 1.5, 2.0)
    values = []
    for seed in range(4):
        np.random.seed(seed)
        values.append(rpa_free_energy(RPAGibbsDensityOperator(generator)).total)
    assert max(values) - min(values) < 1e-6
