"""Benchmarks of the matrix product states of ``qalma.mps``.

What is measured
    The two-site DMRG of ``MPSGSOperator.solve`` (MPO included) for two
    chain lengths, and the nearest-neighbor correlations of the
    solved state with ``MPSGSOperator.expect``.

Inputs
    Heisenberg chains of ``MPS_SITES`` spins 1/2, with the sites of the MPS in
    the order of the chain, bond dimension up to ``CHI_MAX``, a fixed seed and a
    fixed number of sweeps at most. The sizes do not depend on ``CHAIN_SIZE``.

How
    Each round builds a new ``MPSGSOperator``, which has no solution cached.
    The state of the correlations is solved once.
    ``test_mps_inputs_are_not_trivial`` checks the bond dimensions.
"""

import functools
from test.benchmark_utils import (  # noqa: F401
    BENCHMARKS,
    case,
    run_benchmark,
    test_reference_benchmark,
)

import pytest

from qalma.model import build_system
from qalma.mps import MPSGSOperator

#: Numbers of sites of the chains of the DMRG; the last one is also that of the
#: correlations.
MPS_SITES = (8, 12)

#: Maximum bond dimension.
CHI_MAX = 16


@functools.lru_cache(maxsize=None)
def chain(n_sites: int):
    """The system, its Hamiltonian and the sites in the order of the chain."""
    system = build_system("chain lattice", "spin", L=n_sites, J=1)
    sites = tuple(sorted(system.sites, key=lambda name: (len(name), name)))
    return system, system.global_operator("Hamiltonian"), sites


def solve(n_sites: int) -> MPSGSOperator:
    """Find the ground state with the DMRG."""
    system, hamiltonian, sites = chain(n_sites)
    return MPSGSOperator(
        hamiltonian,
        system,
        permutation=sites,
        chi_max=CHI_MAX,
        dmrg_options={"seed": 1, "max_sweeps": 4},
    ).solve()


@functools.lru_cache(maxsize=None)
def solved_state():
    """A solved state and the correlations ``Sz_i Sz_{i+1}``."""
    system, _, sites = chain(MPS_SITES[-1])
    correlations = [
        system.site_operator("Sz", left) * system.site_operator("Sz", right)
        for left, right in zip(sites[:-1], sites[1:])
    ]
    return solve(MPS_SITES[-1]), correlations


@pytest.mark.benchmark(group="bench_mps")
@pytest.mark.parametrize("n_sites", [case(n_sites) for n_sites in MPS_SITES])
def test_dmrg_benchmark(benchmark, n_sites):
    run_benchmark(benchmark, lambda: solve(n_sites))


@pytest.mark.benchmark(group="bench_mps")
def test_mps_expect_benchmark(benchmark):
    state, correlations = solved_state()
    run_benchmark(benchmark, lambda: state.expect(correlations))


@pytest.mark.skipif(not BENCHMARKS, reason="only with the benchmarks")
def test_mps_inputs_are_not_trivial():
    state, correlations = solved_state()
    assert max(state.bond_dims) == CHI_MAX
    assert all(value.real < 0 for value in state.expect(correlations))
