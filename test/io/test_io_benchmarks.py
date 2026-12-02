"""Benchmarks of the storage of operators and simulations in HDF5 files.

What is measured
    ``save_operators`` and ``load_operators`` for operators and states of
    several types, and ``Simulation.save_hdf5`` and ``Simulation.load`` for a
    simulation that stores twenty-one generators, and ``write_system`` and
    ``read_system`` alone, which isolate the cost of the system.

Inputs
    Over the chain of ``CHAIN_SIZE`` sites: a scalar operator (the cost of the
    file and of its system, without content), the Hamiltonian of
    ``test.helper``, its square (a sum of 210 products with ``CHAIN_SIZE=20``),
    a ``PauliSumOperator`` of 1500 strings, a sum of dense blocks, a product
    state and a mixture of product states. The simulation is the series
    evolution of a local generator at twenty-one times. The inputs are built the
    first time that a test uses them, and the files that ``load`` reads are
    written the first time that they are needed, in a temporary directory.

How
    ``save`` receives a copy of the objects in each round (see ``cold``),
    and overwrites the same file. ``load`` reads the file again in each
    round and builds the system, which is most of its cost: reading a file
    takes about 0.3 s with ``CHAIN_SIZE=20`` whatever it contains, because the
    system rebuilds its global operators. The operators of the helper are
    snapshots taken when the module is imported, because the objects of
    ``test.helper`` are shared with the other tests.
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
from test.helper import HAMILTONIAN, SITES, SX_A, SYSTEM, TEST_CASES_STATES

import h5py
import numpy as np
import pytest

from qalma.evolution import series_evolution
from qalma.evolution.simulation import Simulation
from qalma.io import load_operators, save_operators
from qalma.io.system import read_system, write_system
from qalma.operators import PauliSumOperator, ScalarOperator, SumOperator

PRODUCT_STATE = "ProductGibbs from One body, hermitian"
MIXTURE_COMPONENTS = (
    ("x semipolarized", 0.6),
    ("first full polarized", 0.3),
    ("gibbs_sz_bar", 0.1),
)

#: Seed of the random Pauli sum.
SEED = 20261202

#: Names of the operators that are stored with ``save_operators``.
ITEMS = (
    "scalar",
    "hamiltonian",
    "hamiltonian-squared",
    "pauli-1500",
    "blocks-3",
    "product-state",
    "mixture",
)

#: The simulation.
SIMULATION = "simulation-21-states"

#: Snapshots of the objects of the helper, taken before any test uses them.
_SNAPSHOTS = {}
if BENCHMARKS:
    _SNAPSHOTS["hamiltonian"] = copy.deepcopy(HAMILTONIAN)
    _SNAPSHOTS["observable"] = copy.deepcopy(SX_A)
    for _name in (PRODUCT_STATE,) + tuple(name for name, _ in MIXTURE_COMPONENTS):
        _SNAPSHOTS[_name] = copy.deepcopy(TEST_CASES_STATES[_name])


def _pauli_sum() -> PauliSumOperator:
    rng = np.random.default_rng(SEED)
    weight = min(4, len(SITES))
    codes = []
    for _ in range(1500):
        local = np.zeros(len(SITES), dtype=int)
        positions = rng.choice(len(SITES), weight, replace=False)
        local[positions] = rng.integers(1, 4, weight)
        codes.append(sum(int(c) << (2 * k) for k, c in enumerate(local)))
    coeffs = rng.normal(size=1500) + 1j * rng.normal(size=1500)
    return PauliSumOperator(codes, coeffs, SYSTEM)


def _blocks() -> SumOperator:
    blocks = []
    for start in range(len(SITES) - 2):
        operator = sum(
            SYSTEM.site_operator(label, SITES[start + k])
            * SYSTEM.site_operator(label, SITES[start + k + 1])
            for label in ("Sx", "Sy", "Sz")
            for k in range(2)
        )
        blocks.append(operator.to_qutip_operator())
    return SumOperator(tuple(blocks), SYSTEM)


@functools.lru_cache(maxsize=None)
def item(name: str):
    """The object ``name``. A template: tests must run on a copy."""
    if name == "scalar":
        return ScalarOperator(1.0, SYSTEM)
    if name == "hamiltonian":
        return _SNAPSHOTS["hamiltonian"]
    if name == "hamiltonian-squared":
        hamiltonian = _SNAPSHOTS["hamiltonian"]
        return (hamiltonian * hamiltonian).simplify()
    if name == "pauli-1500":
        return _pauli_sum()
    if name == "blocks-3":
        return _blocks()
    if name == "product-state":
        return _SNAPSHOTS[PRODUCT_STATE]
    if name == "mixture":
        first, *rest = MIXTURE_COMPONENTS
        result = first[1] * _SNAPSHOTS[first[0]]
        for component, weight in rest:
            result = result + weight * _SNAPSHOTS[component]
        return result
    raise KeyError(name)


@functools.lru_cache(maxsize=None)
def simulation() -> Simulation:
    """The simulation. A template."""
    k0 = (0.5 * _SNAPSHOTS["observable"]).simplify()
    return series_evolution(
        _SNAPSHOTS["hamiltonian"],
        k0,
        np.linspace(0.0, 0.4, 21),
        3,
        store_states=True,
    )


if BENCHMARKS:
    ITEM_CASES = [case(name) for name in ITEMS]
    SIMULATION_CASES = [case(SIMULATION)]
else:
    ITEM_CASES = []
    SIMULATION_CASES = []


@pytest.fixture(scope="module")
def stored_files(tmp_path_factory):
    """Function that returns the file with the object ``name``, written the
    first time that it is requested."""
    directory = tmp_path_factory.mktemp("io_benchmarks")
    files = {}

    def get(name):
        if name not in files:
            path = directory / f"{name}.h5"
            if name == SIMULATION:
                simulation().save_hdf5(path, "w")
            else:
                save_operators(path, {"op": item(name)}, "w")
            files[name] = path
        return files[name]

    return get


@pytest.mark.parametrize("name", ITEM_CASES)
def test_operators_roundtrip_keeps_the_type(stored_files, name):
    """What the benchmarks load is what they save."""
    loaded = load_operators(stored_files(name))["op"]
    assert type(loaded) is type(item(name))


@pytest.mark.benchmark(group="bench_io")
@pytest.mark.parametrize("name", ITEM_CASES)
def test_save_operators_benchmark(benchmark, tmp_path, name):
    filename = tmp_path / "target.h5"
    run_benchmark(
        benchmark,
        lambda operator: save_operators(filename, {"op": operator}, "w"),
        setup=cold(item(name)),
    )


@pytest.mark.benchmark(group="bench_io")
@pytest.mark.parametrize("name", ITEM_CASES)
def test_load_operators_benchmark(benchmark, stored_files, name):
    filename = stored_files(name)
    run_benchmark(benchmark, lambda: load_operators(filename))


@pytest.mark.benchmark(group="bench_io")
@pytest.mark.parametrize("name", SIMULATION_CASES)
def test_save_simulation_benchmark(benchmark, tmp_path, name):
    filename = tmp_path / "target.h5"
    run_benchmark(
        benchmark,
        lambda sim: sim.save_hdf5(filename, "w"),
        setup=cold(simulation()),
    )


@pytest.mark.benchmark(group="bench_io")
@pytest.mark.parametrize("name", SIMULATION_CASES)
def test_load_simulation_benchmark(benchmark, stored_files, name):
    filename = stored_files(name)
    run_benchmark(benchmark, lambda: Simulation.load(filename))


@pytest.mark.skipif(not BENCHMARKS, reason="the inputs are built only for benchmarks")
def test_system_roundtrip_keeps_the_sites():
    """The system that ``read_system`` builds has the sites that were written."""
    stored = {}
    path = "system.h5"
    with h5py.File(path, "w", driver="core", backing_store=False) as handle:
        write_system(handle.create_group("system"), SYSTEM)
        stored["sites"] = tuple(read_system(handle["system"]).sites)
    assert stored["sites"] == tuple(SYSTEM.sites)


@pytest.mark.benchmark(group="bench_io")
@pytest.mark.skipif(not BENCHMARKS, reason="the inputs are built only for benchmarks")
def test_write_system_benchmark(benchmark):
    def write():
        with h5py.File("system.h5", "w", driver="core", backing_store=False) as handle:
            write_system(handle.create_group("system"), SYSTEM)

    run_benchmark(benchmark, write)


@pytest.mark.benchmark(group="bench_io")
@pytest.mark.skipif(not BENCHMARKS, reason="the inputs are built only for benchmarks")
def test_read_system_benchmark(benchmark):
    """The floor of every ``load``: the system rebuilds its global operators."""
    with h5py.File("system.h5", "w", driver="core", backing_store=False) as handle:
        write_system(handle.create_group("system"), SYSTEM)
        run_benchmark(benchmark, lambda: read_system(handle["system"]))
