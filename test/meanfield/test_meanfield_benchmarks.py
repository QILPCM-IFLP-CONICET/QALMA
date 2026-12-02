"""Benchmarks of the mean field approximations of ``qalma.meanfield``.

What is measured
    The self-consistent searches of the product state of a generator
    (``self_consistent_mf`` and ``self_consistent_project_meanfield``;
    ``project_meanfield`` is the second one plus a projection, and takes the
    same time), the variational mean field with quadratic forms
    (``variational_quadratic_mfa`` with 0, 1 and 4 fields), the quantities of a
    mean field state against a generator (``compute_free_energy`` and
    ``compute_variance``), and the reduction of a Gibbs state in mean field
    (``gibbs_meanfield_partial_trace`` with ``max_exact_sites=0``), and
    ``variational_quadratic_mfa`` for a generator with three-body terms.
    ``symmetry_breaking_mfa`` and the exact reductions are measured in
    ``test_dense_benchmarks.py``, and ``compute_t_score`` needs the exact free
    energy (a dense diagonalization).

Inputs
    Over the chain of ``CHAIN_SIZE`` sites: the generator ``K = BETA * (H + hz
    Sz_total + hx Sx_total)``, with the Heisenberg Hamiltonian ``H`` of
    ``test.helper`` and fields along ``z`` and ``x`` (without them the mean
    field state of the isotropic Heisenberg chain is the maximally mixed
    state), and its mean field state ``sigma``. The Gibbs reductions keep
    ``2`` and ``CHAIN_SIZE // 2`` sites. The three-body generator is the
    ``chiral spin`` model (Heisenberg plus the scalar chirality of each
    triangle, ``S_i . (S_j x S_k)``) on an open triangular strip of
    ``CHIRAL_CELLS`` cells (twice as many sites), with a field along ``z``; it
    does not depend on ``CHAIN_SIZE``. The generators, the state and the Gibbs
    state are built the first time that a test uses them.

How
    The operators and the states cache their results, so each round receives
    copies (see ``cold``). The generator is built from snapshots of the
    operators of ``test.helper``, taken when the module is imported, because
    the objects of ``test.helper`` are shared with the other tests.
    ``test_meanfield_inputs_are_not_trivial`` checks that the mean field state
    is polarized, that the variational optimization with fields does not
    increase the free energy, and that the Gibbs reductions keep part of the
    chain; ``test_chiral_generator_has_three_body_terms`` checks that the other
    generator has terms on three sites.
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
from test.helper import HAMILTONIAN, SITES, SX_TOTAL, SYSTEM, SZ_TOTAL

import numpy as np
import pytest

from qalma.alpsmodels import model_from_alps_xml
from qalma.geometry import graph_from_alps_xml
from qalma.meanfield import (
    compute_free_energy,
    compute_variance,
    self_consistent_project_meanfield,
    variational_quadratic_mfa,
)
from qalma.meanfield.gibbs_partial_trace import gibbs_meanfield_partial_trace
from qalma.meanfield.variational import self_consistent_mf
from qalma.model import SystemDescriptor
from qalma.operators.states import GibbsDensityOperator

#: Inverse temperature and fields of the generator.
BETA = 1.0
FIELD_Z = 0.5
FIELD_X = 0.3

#: Numbers of fields of the variational mean field.
NUM_FIELDS = (0, 1, 4)

#: Unit cells of the triangular strip of the three-body generator, and the
#: couplings: Heisenberg, chirality and field along ``z``.
CHIRAL_CELLS = 8
CHIRAL_J = 1.0
CHIRAL_WILSON = 1.0
CHIRAL_FIELD = 0.3

#: Numbers of fields of the variational mean field with the three-body generator.
CHIRAL_NUM_FIELDS = (0, 2)

#: Searches that take the generator and return the state or the operator.
SEARCHES = {
    "self_consistent_mf": self_consistent_mf,
    "self_consistent_project_meanfield": self_consistent_project_meanfield,
}

#: Quantities of a mean field state against the generator.
QUANTITIES = {
    "compute_free_energy": compute_free_energy,
    "compute_variance": compute_variance,
}

#: Numbers of sites that the Gibbs reductions keep.
KEPT_SITES = tuple(sorted({2, len(SITES) // 2} & set(range(1, len(SITES)))))

#: Snapshots of the objects of the helper, taken before any test uses them.
_SNAPSHOTS = {}
if BENCHMARKS:
    _SNAPSHOTS["hamiltonian"] = copy.deepcopy(HAMILTONIAN)
    _SNAPSHOTS["sz-total"] = copy.deepcopy(SZ_TOTAL)
    _SNAPSHOTS["sx-total"] = copy.deepcopy(SX_TOTAL)


@functools.lru_cache(maxsize=None)
def generator():
    """The generator ``K``. A template: tests must run on a copy."""
    total = (
        _SNAPSHOTS["hamiltonian"]
        + FIELD_Z * _SNAPSHOTS["sz-total"]
        + FIELD_X * _SNAPSHOTS["sx-total"]
    )
    return (BETA * total).simplify()


@functools.lru_cache(maxsize=None)
def chiral_generator():
    """The generator of the three-body model. A template."""
    parms = {
        "L": CHIRAL_CELLS,
        "a": 1,
        "J0": CHIRAL_J,
        "J1": CHIRAL_J,
        "J2": CHIRAL_J,
        "J3": CHIRAL_J,
        "Wilson2": CHIRAL_WILSON,
        "Wilson20": CHIRAL_WILSON,
        "Wilson21": CHIRAL_WILSON,
        "h": CHIRAL_FIELD,
    }
    graph = graph_from_alps_xml(name="triangular strip open", parms=parms)
    model = model_from_alps_xml(name="chiral spin")
    system = SystemDescriptor(graph, model, parms)
    return (BETA * system.global_operator("Hamiltonian")).simplify()


@functools.lru_cache(maxsize=None)
def mean_field_state():
    """The mean field state of the generator. A template."""
    return self_consistent_mf(copy.deepcopy(generator()))[0]


@functools.lru_cache(maxsize=None)
def gibbs_state() -> GibbsDensityOperator:
    """The Gibbs state of the generator. A template."""
    return GibbsDensityOperator(copy.deepcopy(generator()), SYSTEM)


def kept(size: int) -> frozenset:
    """The first ``size`` sites."""
    return frozenset(SITES[:size])


if BENCHMARKS:
    SEARCH_CASES = [case(name) for name in SEARCHES]
    VARIATIONAL_CASES = [case(fields) for fields in NUM_FIELDS]
    QUANTITY_CASES = [case(name) for name in QUANTITIES]
    GIBBS_CASES = [case(size) for size in KEPT_SITES]
    CHIRAL_CASES = [case(fields) for fields in CHIRAL_NUM_FIELDS]
else:
    SEARCH_CASES = []
    VARIATIONAL_CASES = []
    QUANTITY_CASES = []
    GIBBS_CASES = []
    CHIRAL_CASES = []


@pytest.mark.skipif(not BENCHMARKS, reason="the inputs are built only for benchmarks")
def test_meanfield_inputs_are_not_trivial():
    """The mean field state is polarized, the optimization with fields does not
    raise the free energy, and the Gibbs reductions keep part of the chain."""
    sigma, free_energy = self_consistent_mf(copy.deepcopy(generator()))
    polarization = sigma.expect(copy.deepcopy(_SNAPSHOTS["sz-total"]))
    assert abs(polarization) > 1e-3
    optimized = variational_quadratic_mfa(copy.deepcopy(generator()), numfields=4)
    assert compute_free_energy(optimized, generator()) <= free_energy + 1e-8
    for size in KEPT_SITES:
        assert 0 < size < len(SITES)


@pytest.mark.skipif(not BENCHMARKS, reason="the inputs are built only for benchmarks")
def test_chiral_generator_has_three_body_terms():
    """The generator has terms on three sites, and the optimization with
    fields does not raise the free energy."""
    generator_op = chiral_generator()
    supports = {len(term.acts_over()) for term in generator_op.terms}
    assert 3 in supports
    reference = self_consistent_mf(copy.deepcopy(generator_op))[1]
    optimized = variational_quadratic_mfa(copy.deepcopy(generator_op), numfields=2)
    assert compute_free_energy(optimized, generator_op) <= reference + 1e-8


@pytest.mark.benchmark(group="bench_meanfield")
@pytest.mark.parametrize("name", SEARCH_CASES)
def test_self_consistent_search_benchmark(benchmark, name):
    function = SEARCHES[name]
    run_benchmark(benchmark, function, setup=cold(generator()))


@pytest.mark.benchmark(group="bench_meanfield")
@pytest.mark.parametrize("fields", VARIATIONAL_CASES)
def test_variational_quadratic_mfa_benchmark(benchmark, fields):
    run_benchmark(
        benchmark,
        lambda ham: variational_quadratic_mfa(ham, numfields=fields),
        setup=cold(generator()),
    )


@pytest.mark.benchmark(group="bench_meanfield")
@pytest.mark.parametrize("name", QUANTITY_CASES)
def test_mean_field_quantity_benchmark(benchmark, name):
    function = QUANTITIES[name]
    value = run_benchmark(
        benchmark,
        function,
        setup=cold(mean_field_state(), generator()),
    )
    assert np.isfinite(value)


@pytest.mark.benchmark(group="bench_meanfield")
@pytest.mark.parametrize("size", GIBBS_CASES)
def test_gibbs_meanfield_partial_trace_benchmark(benchmark, size):
    sites = kept(size)
    run_benchmark(
        benchmark,
        lambda state: gibbs_meanfield_partial_trace(state, sites, max_exact_sites=0),
        setup=cold(gibbs_state()),
    )


@pytest.mark.benchmark(group="bench_meanfield")
@pytest.mark.parametrize("fields", CHIRAL_CASES)
def test_chiral_variational_quadratic_mfa_benchmark(benchmark, fields):
    """``variational_quadratic_mfa`` of a generator with three-body terms."""
    run_benchmark(
        benchmark,
        lambda ham: variational_quadratic_mfa(ham, numfields=fields),
        setup=cold(chiral_generator()),
    )
