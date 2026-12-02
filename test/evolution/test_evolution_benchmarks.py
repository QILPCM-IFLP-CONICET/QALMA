"""Benchmarks of the solvers of the time evolution of the generator.

What is measured
    ``series_evolution`` (the truncated power series of the generator),
    ``compute_mean_field_state`` and ``update_basis`` (the steps that the
    adaptive solver repeats when it rebuilds its basis), and
    ``adaptive_maxent_evolution`` with a single basis and first-order evolution
    (``adaptive=False, memory_time=None``) and with adaptive bases and memory
    (``adaptive=True``, ``memory_time="auto"``).

Inputs
    The Hamiltonian of ``test.helper`` plus a field ``Sz_total`` (without it
    ``Sx_total`` is conserved and the polarized state would not evolve), over
    the chain of ``CHAIN_SIZE`` sites, and two initial generators:
    ``polarized`` (``0.5 * Sx_total``, a product state) and ``local``
    (``0.5 * Sx`` of the first site, a local perturbation). Five output times
    from 0 to 0.4, bases of order 2 and 3 and two-body sectors (``n_body=2``).
    The cost of the local perturbation grows slowly with the chain, since the
    evolution stays near the site. The ``Sx`` of the first site is the
    observable that the solvers evaluate. The generators and the states are
    built the first time that a test uses them.

How
    The operators cache their results, so each round receives copies of the
    Hamiltonian and of the generator (see ``cold``). They are snapshots taken
    when the module is imported, because the objects of ``test.helper`` are
    shared with the other tests. ``test_evolution_inputs_are_not_trivial``
    checks that the observable changes along the evolution of each generator.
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
from test.helper import HAMILTONIAN, SX_A, SX_TOTAL, SZ_TOTAL, TEST_CASES_STATES

import numpy as np
import pytest

from qalma.evolution import (
    adaptive_maxent_evolution,
    series_evolution,
    update_basis,
)
from qalma.evolution.maxent_evol import compute_mean_field_state

#: Output times of the evolutions.
TIMES = tuple(np.linspace(0.0, 0.4, 5))

#: Many-body sector of the bases.
N_BODY = 2

#: Orders of the series and of the bases.
ORDERS = (2, 3)

#: Names of the initial generators.
GENERATORS = ("polarized", "local")

#: The modes of the adaptive solver: name -> options.
ADAPTIVE_MODES = {
    "single-basis-first-order": {"adaptive": False, "memory_time": None},
    "adaptive-memory": {"adaptive": True, "memory_time": "auto"},
}

#: Snapshots of the objects of the helper, taken before any test uses them.
_SNAPSHOTS = {}
if BENCHMARKS:
    _SNAPSHOTS.update(
        {
            "hamiltonian": (
                copy.deepcopy(HAMILTONIAN) + copy.deepcopy(SZ_TOTAL)
            ).simplify(),
            "observable": copy.deepcopy(SX_A),
            "sx-total": copy.deepcopy(SX_TOTAL),
            "reference-state": copy.deepcopy(TEST_CASES_STATES["fully mixed"]),
        }
    )


@functools.lru_cache(maxsize=None)
def generator(name: str):
    """The initial generator ``name``. A template."""
    if name == "polarized":
        return (0.5 * _SNAPSHOTS["sx-total"]).simplify()
    return (0.5 * _SNAPSHOTS["observable"]).simplify()


@functools.lru_cache(maxsize=None)
def reference_state(name: str):
    """The mean field state of the generator ``name``. A template."""
    return compute_mean_field_state(generator(name), _SNAPSHOTS["reference-state"])[1]


if BENCHMARKS:
    SERIES_CASES = [case(name, order) for name in GENERATORS for order in ORDERS]
    BASIS_CASES = SERIES_CASES
    MEAN_FIELD_CASES = [case(name) for name in GENERATORS]
    ADAPTIVE_CASES = [
        case(name, mode, order)
        for name in GENERATORS
        for mode in ADAPTIVE_MODES
        for order in ORDERS
    ]
else:
    SERIES_CASES = []
    BASIS_CASES = []
    MEAN_FIELD_CASES = []
    ADAPTIVE_CASES = []


@pytest.mark.parametrize(["name", "order"], SERIES_CASES)
def test_evolution_inputs_are_not_trivial(name, order):
    """The observable changes along the evolution of each generator."""
    ham, k0, observable = (
        copy.deepcopy(_SNAPSHOTS["hamiltonian"]),
        copy.deepcopy(generator(name)),
        copy.deepcopy(_SNAPSHOTS["observable"]),
    )
    simulation = series_evolution(ham, k0, TIMES, order, e_ops=[observable])
    values = np.real(np.array(list(simulation.expect_ops.values())[0]))
    assert abs(values[-1] - values[0]) > 1e-6


@pytest.mark.benchmark(group="bench_evolution")
@pytest.mark.parametrize(["name", "order"], SERIES_CASES)
def test_series_evolution_benchmark(benchmark, name, order):
    run_benchmark(
        benchmark,
        lambda ham, k0, observable: series_evolution(
            ham, k0, TIMES, order, e_ops=[observable]
        ),
        setup=cold(
            _SNAPSHOTS["hamiltonian"], generator(name), _SNAPSHOTS["observable"]
        ),
    )


@pytest.mark.benchmark(group="bench_evolution")
@pytest.mark.parametrize("name", MEAN_FIELD_CASES)
def test_compute_mean_field_state_benchmark(benchmark, name):
    run_benchmark(
        benchmark,
        lambda k0, sigma: compute_mean_field_state(k0, sigma),
        setup=cold(generator(name), _SNAPSHOTS["reference-state"]),
    )


@pytest.mark.benchmark(group="bench_evolution")
@pytest.mark.parametrize(["name", "order"], BASIS_CASES)
def test_update_basis_benchmark(benchmark, name, order):
    run_benchmark(
        benchmark,
        lambda k0, sigma, ham: update_basis(k0, sigma, ham, order, N_BODY, ()),
        setup=cold(generator(name), reference_state(name), _SNAPSHOTS["hamiltonian"]),
    )


@pytest.mark.benchmark(group="bench_evolution")
@pytest.mark.parametrize(["name", "mode", "order"], ADAPTIVE_CASES)
def test_adaptive_maxent_evolution_benchmark(benchmark, name, mode, order):
    options = ADAPTIVE_MODES[mode]
    run_benchmark(
        benchmark,
        lambda ham, k0, observable: adaptive_maxent_evolution(
            ham, k0, TIMES, order, N_BODY, e_ops=[observable], **options
        ),
        setup=cold(
            _SNAPSHOTS["hamiltonian"], generator(name), _SNAPSHOTS["observable"]
        ),
    )
