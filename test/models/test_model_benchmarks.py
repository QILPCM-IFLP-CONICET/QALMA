"""Benchmarks of the construction of models: systems and their global operators.

What is measured
    ``build_system`` (the construction of the ``SystemDescriptor`` of a model
    on a lattice), the first evaluation of the global operator
    ``Hamiltonian`` of a system that has not evaluated it yet, and the
    construction of a subsystem of a few sites together with its Hamiltonian.

Inputs
    Four models: ``spin-chain-20`` (Heisenberg chain of twenty sites),
    ``spin-square-4x4``, ``spin-nnn-chain-20`` (with next-nearest-neighbor
    couplings) and ``hubbard-chain-10`` (ten sites of the Hubbard model, which
    the library represents with twenty qubits through the Jordan-Wigner
    transformation). The sizes are fixed: the models do not depend on the
    ``CHAIN_SIZE`` of the other tests. The systems are built the first time
    that a test uses them.

How
    The systems keep the operators that they evaluate, so the benchmarks of the
    Hamiltonian receive a copy of the system in each round (see ``cold``); a
    copy keeps the description of the model and none of the operators. Those
    of ``build_system`` include whatever the construction evaluates.
    ``test_model_inputs_are_not_trivial`` checks that each Hamiltonian has
    many terms and that a subsystem has a Hamiltonian of its own.
"""

import functools
from test.benchmark_utils import (  # noqa: F401
    BENCHMARKS,
    case,
    cold,
    run_benchmark,
    test_reference_benchmark,
)

import pytest

from qalma import build_system

#: Arguments of ``build_system`` of each model.
MODELS = {
    "spin-chain-20": {
        "geometry_name": "open chain lattice",
        "model_name": "spin",
        "L": 20,
        "J": 1.0,
    },
    "spin-square-4x4": {
        "geometry_name": "square lattice",
        "model_name": "spin",
        "L": 4,
        "W": 4,
        "J": 1.0,
    },
    "spin-nnn-chain-20": {
        "geometry_name": "nnn open chain lattice",
        "model_name": "spin",
        "L": 20,
        "J": 1.0,
    },
    "hubbard-chain-10": {
        "geometry_name": "open chain lattice",
        "model_name": "fermion Hubbard",
        "L": 10,
    },
}

#: Number of sites of the subsystems.
SUBSYSTEM_SITES = 6

if BENCHMARKS:
    MODEL_CASES = [case(name) for name in MODELS]
else:
    MODEL_CASES = []


@functools.lru_cache(maxsize=None)
def system(name: str):
    """The system of the model ``name``. A template: tests must run on a copy."""
    return build_system(**MODELS[name])


def subsystem_sites(system_template) -> frozenset:
    """The first ``SUBSYSTEM_SITES`` sites."""
    return frozenset(tuple(system_template.sites)[:SUBSYSTEM_SITES])


@pytest.mark.parametrize("name", MODEL_CASES)
def test_model_inputs_are_not_trivial(name):
    """The Hamiltonian has many terms and a subsystem has its own one."""
    template = system(name)
    full = template.global_operator("Hamiltonian")
    assert full is not None and full.num_terms() > 10
    sub = template.subsystem(subsystem_sites(template))
    assert sub is not template
    assert sub.global_operator("Hamiltonian") is not None


@pytest.mark.benchmark(group="bench_models")
@pytest.mark.parametrize("name", MODEL_CASES)
def test_build_system_benchmark(benchmark, name):
    run_benchmark(benchmark, lambda: build_system(**MODELS[name]))


@pytest.mark.benchmark(group="bench_models")
@pytest.mark.parametrize("name", MODEL_CASES)
def test_first_hamiltonian_benchmark(benchmark, name):
    run_benchmark(
        benchmark,
        lambda model_system: model_system.global_operator("Hamiltonian"),
        setup=cold(system(name)),
    )


@pytest.mark.benchmark(group="bench_models")
@pytest.mark.parametrize("name", MODEL_CASES)
def test_subsystem_hamiltonian_benchmark(benchmark, name):
    sites = subsystem_sites(system(name))
    run_benchmark(
        benchmark,
        lambda model_system: model_system.subsystem(sites).global_operator(
            "Hamiltonian"
        ),
        setup=cold(system(name)),
    )
