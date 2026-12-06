"""Benchmarks of the RPA corrections of ``qalma.meanfield.rpa``.

What is measured
    The free energy of a Gibbs state in the RPA (``rpa_free_energy``) and the
    reduced generator of two sites, with the static correction and with the
    dynamic one (``reduced_generator``).

Inputs
    ``K = RPA_BETA * (H + RPA_FIELD * Sz_total)`` for the Heisenberg chain of
    ``RPA_SITES`` spins 1/2, and its variational mean field state. The size does
    not depend on ``CHAIN_SIZE``.

How
    The mean field is computed once. Each round builds a new
    ``RPAGibbsDensityOperator`` from copies, so the RPA structure that it
    caches is computed again.
"""

import copy
import functools
from test.benchmark_utils import (  # noqa: F401
    BENCHMARKS,
    case,
    run_benchmark,
    test_reference_benchmark,
)

import pytest

from qalma.meanfield import variational_quadratic_mfa
from qalma.meanfield.rpa import RPAGibbsDensityOperator, rpa_free_energy
from qalma.model import build_spin_chain

#: Sites of the chain, inverse temperature and field.
RPA_SITES = 10
RPA_BETA = 0.4
RPA_FIELD = 1.0


@functools.lru_cache(maxsize=None)
def inputs():
    """Templates of the generator and its mean field, and two sites."""
    system = build_spin_chain(RPA_SITES)
    hamiltonian = system.global_operator("Hamiltonian")
    field = RPA_FIELD * system.global_operator("Sz")
    generator = (RPA_BETA * (hamiltonian + field)).simplify()
    sigma = variational_quadratic_mfa(copy.deepcopy(generator).flat())
    sites = sorted(system.sites, key=lambda name: (len(name), name))
    return generator, sigma, frozenset(sites[4:6])


def fresh_state():
    """A Gibbs state without cached results."""
    generator, sigma, _ = inputs()
    return (
        RPAGibbsDensityOperator(
            copy.deepcopy(generator), meanfield=copy.deepcopy(sigma)
        ),
    )


@pytest.mark.benchmark(group="bench_rpa")
def test_rpa_free_energy_benchmark(benchmark):
    run_benchmark(benchmark, rpa_free_energy, setup=fresh_state)


@pytest.mark.benchmark(group="bench_rpa")
@pytest.mark.parametrize("kind", [case("static"), case("dynamic")])
def test_rpa_reduced_generator_benchmark(benchmark, kind):
    sites = inputs()[2]
    run_benchmark(
        benchmark,
        lambda state: state.reduced_generator(
            sites, rpa=True, dynamic=kind == "dynamic"
        ),
        setup=fresh_state,
    )
