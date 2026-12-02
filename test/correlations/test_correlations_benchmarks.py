"""Benchmarks of the correlation estimators of ``qalma.correlations``.

What is measured
    ``reduced_state`` (the dense reduced state of two subsystems), the
    bipartite estimators (``negativity``, ``log_negativity``,
    ``mutual_information`` and ``entanglement_entropy``), the two-qubit
    estimators (``concurrence`` and ``entanglement_of_formation``) and
    ``pairwise`` over the edges and over all the pairs of sites.

Inputs
    Three states: ``product`` (a product Gibbs state of the chain of
    ``CHAIN_SIZE`` sites), ``mixture`` (a mixture of three product states of the
    same chain, which is not a product state) and ``gibbs-8`` (the Gibbs state of
    the Heisenberg chain of ``GIBBS_SITES`` sites, reduced exactly; it does not
    depend on the chain). The subsystems ``A`` and ``B`` are the first ``k``
    sites and the next ``k``, with ``k`` up to ``MAX_BLOCK``: the dense reduced
    state of ``2 k`` sites has dimension ``4**k``, and the cost of the
    spectral decompositions grows as its cube. For a product state
    ``negativity``, ``log_negativity`` and ``mutual_information`` return
    zero without any computation, so they are not measured on it
    (``test_dense_path_cases_are_not_product_states`` checks it). The states
    are built the first time that a test uses them.

How
    The states cache their reductions, so each round receives a copy (see
    ``cold``). The states of the chain are snapshots taken when the module is
    imported, because the ones of ``test.helper`` are shared with the other
    tests.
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
from test.helper import SITES, TEST_CASES_STATES

import pytest

from qalma import build_system
from qalma.correlations import (
    concurrence,
    entanglement_entropy,
    entanglement_of_formation,
    log_negativity,
    mutual_information,
    negativity,
    pairwise,
    reduced_state,
)
from qalma.correlations.reduction import is_product_state
from qalma.operators.states import GibbsDensityOperator

PRODUCT_STATE = "ProductGibbs from One body, hermitian"
MIXTURE_COMPONENTS = (
    ("x semipolarized", 0.6),
    ("first full polarized", 0.3),
    ("gibbs_sz_bar", 0.1),
)

#: Sites of the Gibbs state that is reduced exactly.
GIBBS_SITES = 8

#: Names of the states.
STATES = ("product", "mixture", "gibbs-8")

#: Largest size of each of the subsystems. The dimension of the reduced state
#: is ``4**k``.
MAX_BLOCK = 5


def _sizes(state_name: str) -> tuple:
    """Sizes ``k`` of the subsystems of a state: ``2 k`` sites must exist."""
    num_sites = GIBBS_SITES if state_name == "gibbs-8" else len(SITES)
    limit = MAX_BLOCK if state_name != "gibbs-8" else 4
    return tuple(k for k in range(1, limit + 1) if 2 * k <= num_sites)


#: Bipartite estimators ``f(state, A, B)``. Those that return zero for a
#: product state without computing anything are marked.
BIPARTITE = {
    "negativity": (lambda state, a, b: negativity(state, a, b), True),
    "log_negativity": (lambda state, a, b: log_negativity(state, a, b), True),
    "mutual_information": (lambda state, a, b: mutual_information(state, a, b), True),
    "entanglement_entropy": (lambda state, a, b: entanglement_entropy(state, a), False),
}

#: Estimators of a pair of sites.
TWO_QUBIT = {
    "concurrence": concurrence,
    "entanglement_of_formation": entanglement_of_formation,
}

#: Estimators and sets of pairs of ``pairwise``.
PAIRWISE_MEASURES = ("concurrence", "mutual_information")
PAIRWISE_SETS = ("edges", "all")

#: Snapshots of the states of the helper, taken before any test uses them.
_SNAPSHOTS = {}
if BENCHMARKS:
    for _name in (PRODUCT_STATE,) + tuple(name for name, _ in MIXTURE_COMPONENTS):
        _SNAPSHOTS[_name] = copy.deepcopy(TEST_CASES_STATES[_name])


@functools.lru_cache(maxsize=None)
def state(name: str):
    """The state ``name``. A template: tests must run on a copy."""
    if name == "product":
        return _SNAPSHOTS[PRODUCT_STATE]
    if name == "mixture":
        first, *rest = MIXTURE_COMPONENTS
        result = first[1] * _SNAPSHOTS[first[0]]
        for component, weight in rest:
            result = result + weight * _SNAPSHOTS[component]
        return result
    system = build_system("open chain lattice", "spin", L=GIBBS_SITES, J=1.0)
    return GibbsDensityOperator(system.global_operator("Hamiltonian"), system)


def subsystems(state_name: str, size: int) -> tuple:
    """The sites of ``A`` and of ``B``: two blocks of ``size`` consecutive sites."""
    sites = tuple(state(state_name).system.sites)
    return sites[:size], sites[size : 2 * size]


def _skip_trivial(state_name: str, measure: str) -> bool:
    """Whether ``measure`` returns at once on ``state_name`` (product state)."""
    return state_name == "product" and BIPARTITE[measure][1]


if BENCHMARKS:
    REDUCED_CASES = [
        case(state_name, size) for state_name in STATES for size in _sizes(state_name)
    ]
    BIPARTITE_CASES = [
        case(measure, state_name, size)
        for measure in BIPARTITE
        for state_name in STATES
        for size in _sizes(state_name)
        if not _skip_trivial(state_name, measure)
    ]
    TWO_QUBIT_CASES = [
        case(measure, state_name) for measure in TWO_QUBIT for state_name in STATES
    ]
    PAIRWISE_CASES = [
        case(measure, pairs, state_name)
        for measure in PAIRWISE_MEASURES
        for pairs in PAIRWISE_SETS
        for state_name in STATES
        if not (state_name == "product" and measure == "mutual_information")
    ]
else:
    REDUCED_CASES = []
    BIPARTITE_CASES = []
    TWO_QUBIT_CASES = []
    PAIRWISE_CASES = []


@pytest.mark.parametrize(["measure", "state_name", "size"], BIPARTITE_CASES)
def test_dense_path_cases_are_not_product_states(measure, state_name, size):
    """The cases of the estimators that return zero on a product state are
    generated only for states that are not product states."""
    if BIPARTITE[measure][1]:
        assert not is_product_state(state(state_name))


@pytest.mark.benchmark(group="bench_correlations")
@pytest.mark.parametrize(["state_name", "size"], REDUCED_CASES)
def test_reduced_state_benchmark(benchmark, state_name, size):
    block_a, block_b = subsystems(state_name, size)
    run_benchmark(
        benchmark,
        lambda rho: reduced_state(rho, block_a, block_b),
        setup=cold(state(state_name)),
    )


@pytest.mark.benchmark(group="bench_correlations")
@pytest.mark.parametrize(["measure", "state_name", "size"], BIPARTITE_CASES)
def test_bipartite_measure_benchmark(benchmark, measure, state_name, size):
    block_a, block_b = subsystems(state_name, size)
    function = BIPARTITE[measure][0]
    run_benchmark(
        benchmark,
        lambda rho: function(rho, block_a, block_b),
        setup=cold(state(state_name)),
    )


@pytest.mark.benchmark(group="bench_correlations")
@pytest.mark.parametrize(["measure", "state_name"], TWO_QUBIT_CASES)
def test_two_qubit_measure_benchmark(benchmark, measure, state_name):
    site_a, site_b = tuple(state(state_name).system.sites)[:2]
    function = TWO_QUBIT[measure]
    run_benchmark(
        benchmark,
        lambda rho: function(rho, site_a, site_b),
        setup=cold(state(state_name)),
    )


@pytest.mark.benchmark(group="bench_correlations")
@pytest.mark.parametrize(["measure", "pairs", "state_name"], PAIRWISE_CASES)
def test_pairwise_benchmark(benchmark, measure, pairs, state_name):
    run_benchmark(
        benchmark,
        lambda rho: pairwise(rho, measure, pairs),
        setup=cold(state(state_name)),
    )
