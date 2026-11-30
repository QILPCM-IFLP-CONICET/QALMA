"""Benchmarks of the expectation values over states: ``rho.expect(observable)``.

What is measured
    The cost of ``expect`` of the reference states for the observables that
    the library evaluates most (local, one-body and two-body operators, the
    Hamiltonian and their squares, and lists of observables), over the chain of
    ``CHAIN_SIZE`` sites.

Inputs
    The observables of ``test.helper.OBSERVABLE_CASES``, some derived from
    them (squares of the total spin and of the Hamiltonian, lists of
    observables), and the states of ``test.helper.TEST_CASES_STATES`` plus a
    mixture of product states. The exact Gibbs states of more than
    ``MAX_GIBBS_SITES`` sites are left out: their cost is exponential in the
    number of sites. The derived observables and the mixture are built the
    first time that a test uses them; the rest are snapshots of the objects of
    the helper, taken when the module is imported.

How
    The states and the observables cache their results, so each round receives
    a fresh copy of both (see ``cold``). The dictionaries of ``test.helper`` are
    shared with the other tests, and this module does not modify them.
"""

import copy
import functools
from test.benchmark_utils import (  # noqa: F401
    BENCHMARKS,
    case,
    cold,
    run_benchmark,
    test_reference_benchmark,
)
from test.helper import (
    HAMILTONIAN,
    OBSERVABLE_CASES,
    SX_TOTAL,
    SY_TOTAL,
    SZ_TOTAL,
    TEST_CASES_STATES,
)

import pytest

from qalma.operators.states.gibbs import GibbsDensityOperator

#: Largest number of sites for which the exact Gibbs states are measured: the
#: cost of their dense representation grows as ``2**sites``.
MAX_GIBBS_SITES = 8

#: Observables of ``OBSERVABLE_CASES`` that are measured.
HELPER_OBSERVABLES = (
    "Identity",
    "sz_total",
    "Sx_A",
    "sy_A",
    "sz_B",
    "sh_AB",
    "exchange_AB",
    "hamiltonian",
    "observable array",
)

#: Observables derived from the ones of the helper: name -> builder.
DERIVED_OBSERVABLES = {
    "sx_total^2": lambda: SX_TOTAL * SX_TOTAL,
    "sz_total^2": lambda: SZ_TOTAL * SZ_TOTAL,
    "HAMILTONIAN^2": lambda: HAMILTONIAN * HAMILTONIAN,
    "total components of the spin": lambda: [SX_TOTAL, SY_TOTAL, SZ_TOTAL],
    "global quadratic list": lambda: [SX_TOTAL, SY_TOTAL, SZ_TOTAL]
    + [x * x for x in (SX_TOTAL, SY_TOTAL, SZ_TOTAL)],
}

OBSERVABLES = HELPER_OBSERVABLES + tuple(DERIVED_OBSERVABLES)

#: The mixture of product states. ``TEST_CASES_STATES["mixture"]`` is another
#: one, that contains an exact Gibbs state.
MIXTURE = "mixture"

_MISSING = [name for name in HELPER_OBSERVABLES if name not in OBSERVABLE_CASES]
if _MISSING:
    raise KeyError(f"The observables {_MISSING} are not in OBSERVABLE_CASES.")


def _is_measurable(rho) -> bool:
    """Tell whether the expectation values over ``rho`` are benchmarked.

    The states that are not measurable are left out when the tests are
    generated (instead of being skipped when they run), so every generated
    test measures something.
    """
    return not (
        isinstance(rho, GibbsDensityOperator)
        and len(rho.system.sites) > MAX_GIBBS_SITES
    )


#: Names of the states of the helper that are measured, and of the mixture.
STATES = tuple(
    name
    for name, rho in TEST_CASES_STATES.items()
    if name != MIXTURE and _is_measurable(rho)
) + (MIXTURE,)

#: Snapshots of the objects of the helper, taken before any test uses them.
_STATE_SNAPSHOTS = {}
_OBSERVABLE_SNAPSHOTS = {}
if BENCHMARKS:
    _STATE_SNAPSHOTS.update(
        {name: copy.deepcopy(TEST_CASES_STATES[name]) for name in STATES[:-1]}
    )
    _OBSERVABLE_SNAPSHOTS.update(
        {name: copy.deepcopy(OBSERVABLE_CASES[name]) for name in HELPER_OBSERVABLES}
    )


@functools.lru_cache(maxsize=None)
def state(name: str):
    """The state ``name``. A template: tests must run on a copy."""
    if name == MIXTURE:
        return (
            0.6 * state("x semipolarized")
            + 0.3 * state("first full polarized")
            + 0.1 * state("gibbs_sz_bar")
        )
    return _STATE_SNAPSHOTS[name]


@functools.lru_cache(maxsize=None)
def observable(name: str):
    """The observable ``name``. A template: tests must run on a copy."""
    if name in DERIVED_OBSERVABLES:
        return DERIVED_OBSERVABLES[name]()
    return _OBSERVABLE_SNAPSHOTS[name]


if BENCHMARKS:
    EXPECT_CASES = [
        case(name_rho, name_obs) for name_rho in STATES for name_obs in OBSERVABLES
    ]
else:
    EXPECT_CASES = []


@pytest.mark.benchmark(group="bench_expect")
@pytest.mark.parametrize(["name_rho", "name_obs"], EXPECT_CASES)
def test_expect_benchmark(benchmark, name_rho, name_obs):
    run_benchmark(
        benchmark,
        lambda rho, obs: rho.expect(obs),
        setup=cold(state(name_rho), observable(name_obs)),
    )
